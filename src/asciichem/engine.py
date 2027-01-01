"""The AsciiChem parse engine: the PARG artifact engine, period
(TODO.v2/17 slice 9; the maintainer's PARG-only directive). The
hand-ported recursive-descent layer is deleted — the grammar is NOT
reimplemented in Python. This module consumes the compiled AsciiChem
PARG artifact (vendored at ``parg/asciichem.json``, sourced from the
asciichem-grammar contract; the same artifact asciichem-rs embeds and the
Ruby reference vendors), verifies its checksum through ``parsanol``
(the Python runtime for PARG artifacts, driving ``libparsanol`` — the
same portable engine every runtime ships), and adapts the shaped tree
into the model the rest of the package renders.

The adaptation mirrors the Ruby reference's PargEngine: TreeAdapter
unwraps the artifact's captured structural rules into flat shapes,
then the builder walks capture-for-capture into the model — the same
capture names TransformRules consumes on the Ruby side. Builder
helpers carried over from the removed rd layer (AtomBuilder charge/
oxidation disambiguation, the crystal/spectrum/calculation/mechanism
body parsers) operate on captured strings only; the grammar lives in
the artifact.

Parse rejections surface as ``ParseError``; a match that stops short
of the (trimmed) input is an error too — never a silently partial
parse. Deeply nested input can exceed a default thread stack (the
corpus fuzz cases), so oversized parses run on a dedicated worker
thread with a generous stack, mirroring the Rust core.
"""
from __future__ import annotations

import queue
import re
import threading
from pathlib import Path
from typing import cast

from parsanol import ParseFailed, PargArtifact

from .model import (Adduct, Atom, Bond, Calculation, CalculationProperty,
                    Cell, Crystal, Electron, ElectronConfiguration, EmbeddedMath,
                    Formula, Group, HalfCell,
                    Identifier, Mechanism, MechanismFlow, MechanismStep,
                    Molecule, Name, NucleicAcid, NucleicBase, ParseError,
                    Peptide, PeptideResidue, Polymer, PolymerBlock,
                    Reaction, ReactionCascade,
                    ReactionConditions, Spectrum, SpectrumPeak, Text, ZMatrix,
                    ZRow,
                    PHASES, ruby_inspect)
from .limits import check as check_limits

# The artifact entry holding the whole AsciiChem grammar.
ENTRY = "formula"

ARTIFACT_PATH = Path(__file__).parent / "parg" / "asciichem.json"

# Version the vendored artifact was built from; the load fails loudly
# on drift so the engine never runs a stale grammar.
PARG_GRAMMAR_VERSION = "0.14.0"

ARROW_TOKENS = {"<=>+": "donation", "<=>-": "removal", "<=>": "equilibrium", "<->": "resonance", "->": "forward", "<-": "reverse"}
STEREO = {"alpha": "alpha", "beta": "beta", "R": "R", "S": "S", "E": "E", "Z": "Z",
          "α": "alpha", "β": "beta", "a": "alpha", "b": "beta"}

# The molecule-level state mark (grammar v0.7.0): the authored glyph
# maps to the semantic word the model carries.
STATES = {"v": "precipitate", "^": "gas"}
IDENTIFIER_TYPES = {"inchi", "smiles", "cas", "iupac", "cid", "chebi"}
BOND_KINDS = {"direction_up": ("single", "up"), "direction_down": ("single", "down"),
              "quadruple": ("quadruple", None), "wedge": ("wedge", None),
              "hash": ("hash", None), "dative": ("dative", None),
              "wavy": ("wavy", None), "triple": ("triple", None),
              "double": ("double", None), "single": ("single", None)}
BRACKETS = {"(": "paren", "[": "square", "{": "brace"}

# Slice wire objects ({offset, length, line, column, value}) — the
# native engine's captured-text form.
_SLICE_KEYS = {"offset", "length", "line", "column", "value"}


def is_slice(node) -> bool:
    return isinstance(node, dict) and set(node) == _SLICE_KEYS


# -- artifact -----------------------------------------------------------

_ARTIFACT: PargArtifact | None = None


def _artifact() -> PargArtifact:
    global _ARTIFACT
    if _ARTIFACT is None:
        artifact = PargArtifact.from_path(ARTIFACT_PATH)
        version = artifact.envelope.get("version")
        if version != PARG_GRAMMAR_VERSION:
            raise ValueError(
                f"vendored PARG artifact version {version!r} does not match "
                f"the engine's pinned grammar {PARG_GRAMMAR_VERSION!r} — "
                "re-vendor from asciichem-grammar")
        _ARTIFACT = artifact
    return _ARTIFACT


# -- deep-stack worker ---------------------------------------------------
#
# Stack reserved for the recursive PEG engine. Deeply nested input (the
# corpus fuzz cases) exceeds a default thread stack, so oversized parses
# run on a dedicated thread with a generous stack — reserved virtually,
# committed only as used (mirrors the Rust core).

PARSE_STACK_BYTES = 64 * 1024 * 1024

# Inputs at or below this length parse on the CALLER's thread: PEG
# recursion depth is bounded by input length, so a short input cannot
# exhaust a default 8 MB stack — and skipping the worker hop is worth
# hundreds of µs per parse. Longer inputs go to the worker.
INLINE_PARSE_MAX = 16 * 1024

_WORKER: "_DeepStackWorker | None" = None
_WORKER_GUARD = threading.Lock()


def _worker() -> "_DeepStackWorker":
    global _WORKER
    if _WORKER is None:
        with _WORKER_GUARD:
            if _WORKER is None:
                worker = _DeepStackWorker()
                previous = threading.stack_size()
                try:
                    threading.stack_size(PARSE_STACK_BYTES)
                    worker.thread = threading.Thread(
                        target=worker._loop, daemon=True, name="asciichem-parse")
                    worker.thread.start()
                finally:
                    threading.stack_size(previous)
                _WORKER = worker
    return _WORKER


class _DeepStackWorker:
    """A persistent parse worker: one thread with the deep stack,
    spawned once, reused for every oversized parse."""

    def __init__(self):
        self.thread: threading.Thread | None = None
        self.jobs: queue.SimpleQueue = queue.SimpleQueue()

    @staticmethod
    def _loop(jobs: queue.SimpleQueue) -> None:
        while True:
            fn, result = jobs.get()
            try:
                result.put((True, fn()))
            except BaseException as error:  # delivered to the caller
                result.put((False, error))

    def run(self, fn):
        if self.thread is not None and threading.current_thread() is self.thread:
            return fn()  # never enqueue from the worker itself (self-deadlock)
        result: queue.SimpleQueue = queue.SimpleQueue()
        self.jobs.put((fn, result))
        ok, value = result.get()
        if not ok:
            raise value
        return value


# The native engine's parse context is process-wide; calls are
# serialised under this lock (the Rust core runs one worker thread for
# the same reason). Reentrant so body re-parses (crystal atoms) nest
# safely.
_NATIVE_LOCK = threading.RLock()

def _parse_native(artifact: PargArtifact, text: str):
    """One native parse call, serialised and stack-sited."""
    if len(text) <= INLINE_PARSE_MAX:
        with _NATIVE_LOCK:
            return artifact.parse(text, ENTRY)
    worker = _worker()
    return worker.run(lambda: _parse_native(artifact, text))


# -- tree adaptation ------------------------------------------------------
#
# Unwraps the artifact tree's captured structural rules into the flat
# shapes the builder matches on (port of the Ruby PargEngine::TreeAdapter).

# Sequence captures whose merged array form collapses to the single
# hash the builder carries.
ARRAY_MERGE_KEYS = ("cascade", "molecule", "annotated_molecule")

# Captured structural rules whose single-key hash collapses to the
# shape the builder matches on.
WRAPPERS = ("molecule", "reaction", "annotated_molecule", "segment",
            "plus_term", "annotation_item", "formula_tail", "condition",
            "embedded_math")


def consumed_length(node) -> int:
    """How much input the tree covers (offset+length over slices,
    summed across hash siblings, max across array items)."""
    if is_slice(node):
        return node["offset"] + node["length"]
    if isinstance(node, dict):
        return sum(consumed_length(value) for value in node.values())
    if isinstance(node, list):
        return max((consumed_length(member) for member in node), default=0)
    return 0


def adapt(node):
    if is_slice(node):
        return node["value"]
    if isinstance(node, dict):
        return normalise({key: adapt(value) for key, value in node.items()})
    if isinstance(node, list):
        return [adapt(member) for member in node]
    return node


def normalise(hash_in: dict):
    if len(hash_in) == 1:
        return unwrap_single_key(hash_in)
    out = dict(hash_in)
    for key in ARRAY_MERGE_KEYS:
        if key in out and isinstance(out[key], list):
            out[key] = merge_items(out[key])
    return out


def unwrap_single_key(hash_in: dict):
    (key, value), = hash_in.items()
    if key == "embedded_math":
        return {"math_source": math_source_of(value)}
    if key in WRAPPERS:
        return value
    if key == "group":
        return merge_multiplicity(merge_items(value))
    return hash_in


def capture_text(value, default: str = "") -> str:
    """A captured string. parslet's zero-match form (an empty array)
    normalises to `default` — the rd layer rendered empty captures as
    the empty string (e.g. `` empty math, `@name("")`)."""
    if value is None:
        return default
    if isinstance(value, list) and not value:
        return default
    return value


def math_source_of(inner):
    if isinstance(inner, dict):
        return capture_text(inner["math_source"])
    return capture_text(inner)


def merge_multiplicity(merged: dict):
    if not merged.get("multiplicity"):
        merged["multiplicity"] = None
    return merged


def merge_items(items):
    """Captured sequences with embedded repetitions yield arrays of
    per-child capture hashes; merge them into the single hash the
    builder carries (later duplicate keys append, matching parslet's
    repeated-capture behavior)."""
    if not isinstance(items, list):
        return items
    merged: dict = {}
    for item in items:
        for key, new in item.items():
            old = merged.get(key)
            merged[key] = old + (new if isinstance(new, list) else [new]) \
                if isinstance(old, list) else new
    return merged


# -- builders ----------------------------------------------------------
#
# Each builder turns captured strings into typed model fields. The
# AtomBuilder charge/oxidation disambiguation is carried over verbatim
# from the rd layer (sign-first charges canonicalise to
# number-then-sign).

def strip_marker(value, marker=None):
    if value is None:
        return None
    s = value
    if marker and s.startswith(marker):
        s = s[1:]
    if s[:1] in "^_":
        s = s[1:]
    return s or None


def detect_charge(s):
    if not s:
        return None
    m = re.fullmatch(r"(\d*)([+-])", s)
    if m:
        return (m.group(1) or "") + m.group(2) if m.group(1) else m.group(2)
    m = re.fullmatch(r"([+-])(\d*)", s)
    if m:
        # Sign-first canonicalises to number-then-sign ("+2" -> "2+").
        return (m.group(2) or "") + m.group(1) if m.group(2) else m.group(1)
    return None


def detect_oxidation(s):
    if not s:
        return None
    m = re.fullmatch(r"\(([IVXLCDM]+)\)", s)
    return m.group(1) if m else None


def _float_or_none(value):
    return float(value) if value is not None else None


def build_atom(attrs: dict) -> Atom:
    sup = strip_marker(attrs.get("superscript"))
    charge = detect_charge(sup)
    oxidation = detect_oxidation(sup)
    return Atom(
        element=attrs.get("element") or "",
        isotope=strip_marker(attrs.get("isotope")),
        atomic_number=strip_marker(attrs.get("atomic_number")),
        subscript=strip_marker(attrs.get("subscript"), "_"),
        superscript=None if (charge or oxidation) else sup,
        charge=charge,
        oxidation_state=oxidation,
        lone_pairs=len(attrs["lone_pairs"]) if attrs.get("lone_pairs") else None,
        radical_electrons=len(attrs["radical_electrons"]) if attrs.get("radical_electrons") else None,
        ring_closures=attrs.get("ring_closures") or None,
        x2=_float_or_none(attrs.get("x2")),
        y2=_float_or_none(attrs.get("y2")),
        z2=_float_or_none(attrs.get("z2")),
        atom_parity=attrs.get("atom_parity"),
        chirality=attrs.get("chirality"),
        spin_multiplicity=attrs.get("spin_multiplicity"),
        atom_title=attrs.get("atom_title"),
        x_fract=_float_or_none(attrs.get("x_fract")),
        y_fract=_float_or_none(attrs.get("y_fract")),
        z_fract=_float_or_none(attrs.get("z_fract")),
        atom_map=attrs.get("atom_map"),
    )


def build_unit(unit: dict):
    if "atom" in unit:
        return build_atom(unit["atom"])
    if "open_bracket" in unit:
        return build_group(unit)
    for key, (kind, direction) in BOND_KINDS.items():
        if key in unit:
            return Bond(kind, direction=direction)
    raise ParseError(f"unrecognised molecule unit shape: {sorted(unit)}")


def build_structure_reference(reference: dict):
    """The standalone structure reference (grammar v0.6.0,
    asciichem-rs#45): `@smiles("...")` standing alone is an ingest
    edge — the annotation carries the structure in, the model is the
    molecule this runtime's own SMILES reader produces. The attached
    form (`molecule @smiles(...)`) never reaches here: there the value
    rides apply_annotation as the identifier annotation."""
    source = capture_text(reference.get("ref_type"))
    if source != "smiles":
        raise ParseError(
            f"the structure reference carries no {source} source yet "
            "(v1 carries smiles)")
    value = capture_text(reference.get("ref_value"))
    from .smiles import parse_smiles
    nodes = parse_smiles(value).nodes
    if len(nodes) != 1:
        raise ParseError(
            "the structure reference carries one connected structure "
            "(write dot-disconnected components as separate references)")
    return nodes[0]


def build_adduct(data: dict) -> Adduct:
    """The middle-dot connective (grammar v0.9.0): the lead molecule
    rides under the `molecule` key; each component carries its own."""
    lead = build_molecule(data["molecule"])
    components = [lead]
    for component in data.get("components") or []:
        components.append(build_molecule(component["molecule"]))
    return Adduct(components=components)


def build_electron(data: dict) -> Electron:
    """The free electron (grammar v0.12.0): `e^-` / `e^+`, optionally
    coefficiented (`2e^-`)."""
    coefficient = data["coefficient"].get("value") if "coefficient" in data else None
    charge = data.get("charge") or "-"
    return Electron(coefficient=coefficient, charge=charge)


def build_half_cell(data: dict) -> HalfCell:
    lead = build_molecule(data["molecule"])
    species = [lead]
    for item in data.get("rest") or []:
        species.append(build_molecule(item["molecule"]))
    return HalfCell(species=species)


def build_cell(data: dict) -> Cell:
    left = data["left"]["half_cell"]
    right = data["right"]["half_cell"]
    return Cell(left=build_half_cell(left), right=build_half_cell(right))


def build_term(term):
    """A reaction term: a molecule or a free electron."""
    if isinstance(term, dict) and "electron" in term:
        return build_electron(term["electron"])
    return build_molecule(term)


def build_molecule(mol: dict) -> Molecule:
    stereo = STEREO.get(mol["stereo"]) if "stereo" in mol else None
    coefficient = mol["coefficient"].get("value") if "coefficient" in mol else None
    # The molecule-level state mark (grammar v0.7.0): the authored
    # glyph maps to the semantic word the model carries.
    state = STATES[mol["state"]] if "state" in mol else None
    phase = PHASES[mol["phase"]] if "phase" in mol else None
    units = [build_unit(unit) for unit in mol.get("units") or []]
    return Molecule(nodes=units, coefficient=coefficient, stereo=stereo, state=state, phase=phase)


def build_group(group: dict) -> Group:
    nodes = [build_node(node) for node in group.get("group_nodes") or []]
    multiplicity = group.get("multiplicity")
    if isinstance(multiplicity, str) and multiplicity.startswith("_"):
        multiplicity = multiplicity[1:]
    return Group(nodes=nodes, multiplicity=multiplicity,
                 bracket=BRACKETS.get(group.get("open_bracket") or "paren", "paren"))


def condition_text(node):
    """The bracket text of an arrow condition. An empty `[]` capture
    arrives as parslet's zero-match form (an empty array) — absent,
    never an empty string."""
    if node is None:
        return None
    text = node.get("text") if isinstance(node, dict) else node
    if text is None or (isinstance(text, list) and not text):
        return None
    return text


def as_terms(side):
    if isinstance(side, list):
        return side
    if side is None:
        return []
    return [side]


def _reaction_from(reactants: list, products: list, arrow: dict) -> Reaction:
    kind = ARROW_TOKENS.get(arrow.get("kind") or "", "forward")
    above = condition_text(arrow.get("above"))
    below = condition_text(arrow.get("below"))
    conditions = ReactionConditions(above, below) if (above or below) else None
    return Reaction(reactants, products, arrow=kind, conditions=conditions)


def build_reaction(reaction: dict) -> Reaction:
    reactants = [build_term(term) for term in as_terms(reaction.get("reactants"))]
    products = [build_term(term) for term in as_terms(reaction.get("products"))]
    return _reaction_from(reactants, products, reaction.get("arrow") or {})


def build_cascade(data) -> ReactionCascade:
    if isinstance(data, list):
        data = next((item for item in data
                     if isinstance(item, dict) and "first" in item), None)
    first = (data or {}).get("first")
    segments = (data or {}).get("segments")
    if segments is None:
        segments = []
    elif not isinstance(segments, list):
        segments = [segments]
    steps = [build_reaction(cast(dict, first))]
    for segment in segments:
        products = [build_term(term) for term in as_terms(segment.get("products"))]
        steps.append(_reaction_from(steps[-1].products, products,
                                    segment.get("arrow") or {}))
    return ReactionCascade(steps)


def strip_quotes(s: str) -> str:
    return s[1:-1] if s.startswith('"') and s.endswith('"') else s


def build_node(node: dict):
    """One formula/group node, dispatched on the adapted capture keys."""
    if "structure_reference" in node:
        return build_structure_reference(node["structure_reference"])
    if "mol" in node:
        molecule = build_molecule(node["mol"])
        for ann in node.get("annotations") or []:
            apply_annotation(molecule, annotation_tuple(ann))
        return molecule
    if "cascade" in node:
        return build_cascade(node["cascade"])
    if "reactants" in node or "products" in node or "arrow" in node:
        return build_reaction(node)
    if "electron_config" in node:
        pairs = [(pair["orbital"], pair["occupancy"])
                 for pair in node["electron_config"]]
        return ElectronConfiguration(pairs)
    if "crystal_node" in node:
        data = node["crystal_node"]
        if isinstance(data, dict):
            return build_crystal(data.get("crystal_name"),
                                 data.get("crystal_params"),
                                 data.get("crystal_body"))
        return build_crystal(None, None, None)  # bare "crystal"
    if "spectrum_node" in node:
        data = node["spectrum_node"]
        if isinstance(data, dict):
            return build_spectrum(data.get("spectrum_type"),
                                  data.get("spectrum_params"),
                                  data.get("spectrum_body"))
        return build_spectrum(None, None, None)  # bare "spectrum"
    if "calc_node" in node:
        data = node["calc_node"]
        if isinstance(data, dict):
            return build_calculation(data.get("calc_params"),
                                     data.get("calc_body"))
        return build_calculation(None, None)  # bare "calc"
    if "zmatrix_node" in node:
        data = node["zmatrix_node"]
        return build_zmatrix(data.get("zmatrix_body") if isinstance(data, dict)
                             else None)  # bare "zmatrix"
    if "mechanism_node" in node:
        data = node["mechanism_node"]
        return build_mechanism(data.get("mechanism_body") if isinstance(data, dict)
                               else None)  # bare "mechanism"
    if "polymer_node" in node:
        data = node["polymer_node"]
        if isinstance(data, dict):
            return build_polymer(data.get("polymer_name"),
                                 data.get("polymer_params"),
                                 data.get("polymer_body"))
        return build_polymer(None, None, None)  # bare "polymer"
    if "peptide_node" in node:
        data = node["peptide_node"]
        if isinstance(data, dict):
            return build_peptide(data.get("peptide_name"),
                                 data.get("peptide_params"),
                                 data.get("peptide_body"))
        return build_peptide(None, None, None)  # bare "peptide"
    if "nucleic_node" in node:
        data = node["nucleic_node"]
        if isinstance(data, dict):
            return build_nucleic(data.get("nucleic_name"),
                                 data.get("nucleic_params"),
                                 data.get("nucleic_body"))
        return build_nucleic(None, None, None)  # bare "nucleic"
    if "open_bracket" in node:
        return build_group(node)
    if "adduct" in node:
        return build_adduct(node["adduct"])
    if "electron" in node:
        return build_electron(node["electron"])
    if "cell" in node:
        return build_cell(node["cell"])
    if "units" in node or "stereo" in node or "coefficient" in node or "state" in node:
        return build_molecule(node)
    if "math_source" in node:
        return EmbeddedMath(node["math_source"])
    if "text_run" in node:
        return Text(strip_quotes(node["text_run"]))
    if "group_text_run" in node:
        return Text(strip_quotes(node["group_text_run"]))
    raise ParseError(f"unrecognised node shape: {sorted(node)}")


def annotation_tuple(ann: dict):
    if "meta_key" in ann:
        return ("meta", capture_text(ann["meta_key"]), capture_text(ann["meta_value"]))
    return ("ann", ann.get("ann_type"), capture_text(ann.get("ann_value")))


def apply_annotation(molecule: Molecule, ann):
    kind = ann[0]
    if kind == "meta":
        molecule.metadata.append({"name": ann[1], "content": ann[2]})
        return
    _, ann_type, value = ann
    if ann_type == "name":
        molecule.names.append(Name(value))
    elif ann_type == "title":
        molecule.title = value
    elif ann_type == "formula":
        molecule.formulas.append({"concise": value})
    elif ann_type == "label":
        molecule.labels.append({"value": value})
    elif ann_type in IDENTIFIER_TYPES:
        molecule.identifiers.append(Identifier(value, ann_type))
    else:
        molecule.properties.append({"title": ann_type, "value": value})


# -- body languages -----------------------------------------------------
#
# The artifact captures crystal/spectrum/calculation/zmatrix/mechanism
# bodies as raw strings; these builders parse the body text (carried
# over from the rd layer, semantics unchanged).

def parse_params(raw):
    """`a=1,b=2` pairs: trimmed, split at the FIRST `=` (a later `=`
    stays in the value), empty keys skipped. A pair without `=` keeps
    a None value; `k=` keeps the empty string."""
    params: dict[str, str | None] = {}
    if not raw:
        return params
    for pair in raw.split(","):
        key, sep, value = pair.partition("=")
        key = key.strip()
        if not key:
            continue
        params[key] = value.strip() if sep else None
    return params


def validate_colon_lines(body, what):
    for i, line in enumerate(body.split("\n")):
        stripped = line.strip()
        if stripped and ":" not in stripped:
            raise ParseError(
                f"{what} on line {i + 1} is missing ':' separator: {stripped!r}")


def split_mechanism_step(label: str, value: str):
    """A step value is its reaction, optionally followed by
    `| flow: SOURCE > TARGET` clauses (semicolon-separated). Unknown
    clause kinds are rejected, never dropped. Trailing empty clauses
    (`A |`) drop like Ruby's String#split; an interior empty clause is
    rejected as unknown."""
    raw = value.split("|")
    while raw and raw[-1] == "":
        raw.pop()
    parts = [part.strip() for part in raw]
    reaction = parts[0] if parts else ""
    clauses = parts[1:]
    flows = []
    for clause in clauses:
        kind, colon, payload = clause.partition(":")
        if not colon or kind.strip() != "flow":
            raise ParseError(
                f"mechanism step {label!r} has an unknown clause: {clause!r} "
                '(supported: "flow: SOURCE > TARGET")')
        for arrow in payload.split(";"):
            arrow = arrow.strip()
            if not arrow:
                continue
            source, gt, target = arrow.partition(">")
            source, target = source.strip(), target.strip()
            if not gt or not source or not target:
                raise ParseError(
                    f"mechanism step {label!r} has a malformed flow: {arrow!r} "
                    '(expected "SOURCE > TARGET")')
            source_text, source_map = parse_flow_endpoint(source)
            target_text, target_map = parse_flow_endpoint(target)
            flows.append(MechanismFlow(source_text, target_text,
                                       source_map, target_map))
    return reaction, flows


def parse_flow_endpoint(text: str):
    """`:N` is an atom-map reference (digit string); any other
    endpoint stays verbatim."""
    match = re.fullmatch(r":(\d+)", text)
    if match:
        return f":{match.group(1)}", match.group(1)
    return text, None


def build_crystal(name, params_raw, body) -> Crystal:
    params = parse_params(params_raw)
    atoms: list[Atom] = []
    name = (name or "").strip() or None
    body = (body or "").strip()
    if body:
        inner = parse_text(body)
        for node in inner.nodes:
            if isinstance(node, Molecule):
                atoms.extend(n for n in node.nodes if isinstance(n, Atom))

    # Cell parameters keep the authored strings (the authoritative
    # model's shape, rs#28); the wire form casts to numbers.
    def cell(key):
        return params.get(key)

    return Crystal(name=name, a=cell("a"), b=cell("b"), c=cell("c"),
                   alpha=cell("alpha"), beta=cell("beta"), gamma=cell("gamma"),
                   spacegroup=params.get("sg"), atoms=atoms)


def build_spectrum(technique, params_raw, body) -> Spectrum:
    peaks = []
    if body:
        validate_colon_lines(body, "spectrum peak")
        for line in body.split("\n"):
            line = line.strip()
            if not line:
                continue
            assignment = None
            m = re.search(r'"([^"]*)"', line)
            if m:
                assignment = m.group(1)
                line = re.sub(r'"[^"]*"', "", line).strip()
            position, _, rest = line.partition(":")
            tokens = rest.split()
            peaks.append(SpectrumPeak(position.strip() or None,
                                      tokens[0] if tokens else None,
                                      tokens[1] if len(tokens) > 1 else None,
                                      assignment))
    return Spectrum(technique=(technique or "").strip() or None,
                    params=parse_params(params_raw), peaks=peaks)


def build_calculation(params_raw, body) -> Calculation:
    method = basis = None
    params_raw = (params_raw or "").strip()
    if params_raw:
        # Split at the FIRST `/`: the basis keeps any further `/`, and
        # an empty side stays as "" (the reference's `calc(/)`).
        parts = params_raw.split("/", 1)
        method = parts[0].strip()
        basis = parts[1].strip() if len(parts) > 1 else None
    properties = []
    if body:
        validate_colon_lines(body, "calculation property")
        for line in body.split("\n"):
            line = line.strip()
            if not line:
                continue
            key, _, rest = line.partition(":")
            tokens = rest.split()
            properties.append(CalculationProperty(
                key.strip(), tokens[0] if tokens else "",
                tokens[1] if len(tokens) > 1 else None))
    return Calculation(method, basis, properties)


def build_zmatrix(body) -> ZMatrix:
    rows = []
    if body:
        for line in body.split("\n"):
            tokens = line.split()
            if not tokens:
                continue
            rows.append(ZRow(
                atom=tokens[0],
                ref1=tokens[1] if len(tokens) > 1 else None,
                distance=tokens[2] if len(tokens) > 2 else None,
                ref2=tokens[3] if len(tokens) > 3 else None,
                angle=tokens[4] if len(tokens) > 4 else None,
                ref3=tokens[5] if len(tokens) > 5 else None,
                dihedral=tokens[6] if len(tokens) > 6 else None))
    return ZMatrix(rows)


def build_mechanism(body) -> Mechanism:
    steps, spectators = [], []
    body = (body or "").strip()
    if body:
        validate_colon_lines(body, "mechanism entry")
        for line in body.split("\n"):
            line = line.strip()
            if not line:
                continue
            key, _, value = line.partition(":")
            if key.strip() == "spectator":
                spectators.extend(value.split())
            else:
                reaction, flows = split_mechanism_step(key.strip(),
                                                       value.strip())
                steps.append(MechanismStep(key.strip(), reaction, flows))
    return Mechanism(steps, spectators)


# -- polymers and biologics (grammar v0.14.0) ---------------------------
#
# The artifact captures polymer/peptide/nucleic bodies as raw strings;
# these builders parse the captured strings into typed model nodes
# (the reference's PolymerBuilder/PeptideBuilder/NucleicBuilder).

def strip_value(value):
    """Normalises parslet's zero-match capture (an empty list) and a
    missing capture to None so the builders treat both as absent."""
    if value is None:
        return None
    if isinstance(value, list) and not value:
        return None
    s = str(value).strip()
    return s or None


def parse_named_params(raw, kind: str, allowed) -> dict:
    """`key=value` params over a fixed key set (polymers and biologics,
    grammar v0.14.0): trimmed, authored order kept, every value
    required. An unknown key is a ParseError - never silently dropped."""
    params: dict[str, str] = {}
    if raw is None:
        return params
    for pair in raw.split(","):
        text = pair.strip()
        if not text:
            continue
        key, sep, value = text.partition("=")
        key = key.strip()
        if not key or not sep:
            raise ParseError(
                f"{kind} parameter {ruby_inspect(text)} must be written as key=value")
        if key not in allowed:
            raise ParseError(
                f"{kind} parameter {ruby_inspect(key)} is not supported "
                f"(allowed: {', '.join(allowed)})")
        value = value.strip()
        if not value:
            raise ParseError(
                f"{kind} parameter {ruby_inspect(key)} has an empty value")
        params[key] = value
    return params


# -- polymer -------------------------------------------------------------

POLYMER_PARAMS = ("n", "head", "tail", "dispersity", "tacticity", "type", "ratio")
POLYMER_BLOCK_PATTERN = re.compile(
    r"\Ablock(?:\[([^\]]*)\])?(?:\(([^)]*)\))?\{(.*)\}\Z", re.S)
POLYMER_BLOCK_SEPARATOR = " . "


def build_polymer(name_str, params_str, body_str) -> Polymer:
    """Builds a Polymer from grammar captures (grammar v0.14.0).
    Params are `key=value` pairs over the authorable parameter set;
    the body is either one repeat-unit fragment (parsed as AsciiChem)
    or a `block[Name](n=Count){...}` list joined by the ` . ` adduct
    connective at brace depth 0."""
    name = strip_value(name_str)
    params = parse_named_params(strip_value(params_str), "polymer", POLYMER_PARAMS)
    blocks = parse_polymer_blocks(strip_value(body_str))
    return Polymer(name=name, params=params, blocks=blocks)


def parse_polymer_blocks(str_):
    if str_ is None:
        raise ParseError(
            "polymer body is required: give a repeat unit or block[...] list")
    body = str_.strip()
    if body.startswith("block"):
        return [parse_polymer_block(part) for part in split_polymer_blocks(body)]
    return [PolymerBlock(name=None, count=None, nodes=repeat_unit_nodes(body))]


def repeat_unit_nodes(body):
    if not body:
        raise ParseError("polymer repeat unit is empty")
    return parse_text(body).nodes


def split_polymer_blocks(body):
    """Splits the block list on the ` . ` connective only at brace
    depth 0, so a repeat unit's own braces never split a block."""
    parts: list[str] = []
    depth = 0
    start = 0
    index = 0
    while index < len(body):
        char = body[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif depth == 0 and body[index:index + len(POLYMER_BLOCK_SEPARATOR)] == POLYMER_BLOCK_SEPARATOR:
            parts.append(body[start:index].strip())
            index += len(POLYMER_BLOCK_SEPARATOR)
            start = index
            continue
        index += 1
    parts.append(body[start:].strip())
    if any(not part for part in parts):
        raise ParseError("polymer block list has an empty block")
    return parts


def parse_polymer_block(part: str) -> PolymerBlock:
    match = POLYMER_BLOCK_PATTERN.match(part)
    if not match:
        raise ParseError(
            f"malformed polymer block {ruby_inspect(part)} "
            "(expected block[NAME](n=COUNT){REPEAT UNIT})")
    return PolymerBlock(
        name=strip_value(match.group(1)),
        count=parse_block_count(match.group(2)),
        nodes=repeat_unit_nodes(match.group(3).strip()),
    )


def parse_block_count(str_):
    """Block params: only `n=<count>` is supported (the linter
    validates the count value); any other key is rejected."""
    str_ = strip_value(str_)
    if str_ is None:
        return None
    count = None
    for key, value in parse_params(str_).items():
        if key != "n":
            raise ParseError(
                f"polymer block parameter {ruby_inspect(key)} is not supported (allowed: n)")
        if value is None or value == "":
            raise ParseError('polymer block parameter "n" has no value')
        count = value
    return count


# -- peptide -------------------------------------------------------------

PEPTIDE_PARAMS = ("direction", "N", "C")


def build_peptide(name_str, params_str, body_str) -> Peptide:
    """Builds a Peptide from grammar captures (grammar v0.14.0).
    Parameters: direction (N->C default, or C->N), N and C terminal
    caps. The body is a `-`-separated residue sequence; prefix
    modifiers (`D-Ala`, `Ac-Ala`) and suffix modifiers (`Ala-NH2`)
    become each residue's `modification`."""
    name = strip_value(name_str)
    params = parse_named_params(strip_value(params_str), "peptide", PEPTIDE_PARAMS)
    direction = params.get("direction") or Peptide.DEFAULT_DIRECTION
    if direction not in Peptide.DIRECTIONS:
        raise ParseError(
            f"peptide direction {ruby_inspect(direction)} is not supported "
            f"(allowed: {', '.join(Peptide.DIRECTIONS)})")
    return Peptide(
        name=name,
        direction=direction,
        n_cap=params.get("N"),
        c_cap=params.get("C"),
        residues=parse_residues(strip_value(body_str)),
    )


def parse_residues(str_):
    if str_ is None:
        raise ParseError("peptide body is required: give a residue sequence")
    tokens = []
    for index, raw in enumerate(str_.split("-")):
        token = raw.strip()
        if not token:
            raise ParseError(
                f"peptide sequence has an empty residue token (position {index + 1})")
        tokens.append(token)
    residues: list[PeptideResidue] = []
    pending_prefix = None
    for index, token in enumerate(tokens):
        next_token = tokens[index + 1] if index + 1 < len(tokens) else None
        pending_prefix = consume_residue_token(
            token, next_token, residues, pending_prefix)
    if pending_prefix:
        raise ParseError(
            f"peptide residue modifier {ruby_inspect(pending_prefix)} has no residue")
    if not residues:
        raise ParseError("peptide sequence is empty")
    return residues


# A one-letter residue token maps to its canonical three-letter code.
# `D` and `L` double as prefix modifiers, so they are resolved in
# consume_residue_token before reaching this lookup.
def residue_code(token):
    if token in Peptide.RESIDUE_CODES:
        return token
    return Peptide.ONE_LETTER_CODES.get(token)


def residue_token(token) -> bool:
    return token is not None and residue_code(token) is not None


def prefix_modifier_token(token, next_token) -> bool:
    """One-letter `D` and `L` are both amino-acid codes (Asp, Leu) and
    prefix modifiers. A modifier reading wins only when the next token
    is a three-letter residue token (`D-Ala`) or another prefix
    modifier (`D-Ac-Ala`), preserving the existing modifier syntax;
    before a one-letter residue token (or at the end) the token is the
    one-letter residue, so one-letter sequences may use D and L freely
    (`D-A-G` is Asp-Ala-Gly)."""
    if token not in Peptide.PREFIX_MODIFIERS:
        return False
    if token not in Peptide.ONE_LETTER_CODES:
        return True
    return (next_token in Peptide.RESIDUE_CODES
            or next_token in Peptide.PREFIX_MODIFIERS)


def consume_residue_token(token, next_token, residues, pending_prefix):
    if pending_prefix:
        code = residue_code(token)
        if code:
            residues.append(PeptideResidue(code=code,
                                           modification=pending_prefix))
            return None
        if token in Peptide.PREFIX_MODIFIERS:
            raise ParseError(
                f"peptide residue modifier {ruby_inspect(pending_prefix)} "
                f"has no residue before {ruby_inspect(token)}")
        if token in Peptide.SUFFIX_MODIFIERS:
            attach_suffix_modifier(residues, token)
            return pending_prefix
        raise_unknown_residue(token)
    if prefix_modifier_token(token, next_token):
        return token
    code = residue_code(token)
    if code:
        residues.append(PeptideResidue(code=code, modification=None))
        return None
    if token in Peptide.SUFFIX_MODIFIERS:
        attach_suffix_modifier(residues, token)
        return None
    raise_unknown_residue(token)


def raise_unknown_residue(token):
    modifiers = list(Peptide.PREFIX_MODIFIERS) + list(Peptide.SUFFIX_MODIFIERS)
    raise ParseError(
        f"unknown peptide residue {ruby_inspect(token)} "
        "(expected a three-letter IUPAC code such as Ala, Gly, Ser, "
        "a one-letter code such as A, G, S, "
        f"or a modifier {', '.join(modifiers)})")


def attach_suffix_modifier(residues, token) -> None:
    previous = residues[-1] if residues else None
    if previous is None:
        raise ParseError(
            f"peptide suffix modifier {ruby_inspect(token)} has no preceding residue")
    if previous.modification:
        raise ParseError(
            f"peptide residue {previous.code} already carries modification "
            f"{ruby_inspect(previous.modification)}; cannot also attach suffix "
            f"{ruby_inspect(token)}")
    previous.modification = token


# -- nucleic acid --------------------------------------------------------

NUCLEIC_PARAMS = ("direction", "N", "C")
NUCLEIC_BASE_PATTERN = re.compile(r"\A([ACGTU])(?:\(([^()]+)\))?\Z")


def build_nucleic(name_str, params_str, body_str) -> NucleicAcid:
    """Builds a NucleicAcid from grammar captures (grammar v0.14.0).
    Parameters: direction (5->3 default, or 3->5), N and C terminal
    caps. The body is a `-`-separated base sequence; `C(m6A)` carries
    a modified-nucleoside modifier. The alphabet kind (DNA or RNA)
    comes from the name when it declares one, else from the bases."""
    name = strip_value(name_str)
    params = parse_named_params(strip_value(params_str), "nucleic", NUCLEIC_PARAMS)
    direction = params.get("direction") or NucleicAcid.DEFAULT_DIRECTION
    if direction not in NucleicAcid.DIRECTIONS:
        raise ParseError(
            f"nucleic direction {ruby_inspect(direction)} is not supported "
            f"(allowed: {', '.join(NucleicAcid.DIRECTIONS)})")
    bases = parse_bases(strip_value(body_str))
    kind = NucleicAcid.infer_kind(name, [base.code for base in bases])
    validate_bases(bases, kind, name)
    return NucleicAcid(
        name=name,
        kind=kind,
        direction=direction,
        n_cap=params.get("N"),
        c_cap=params.get("C"),
        bases=bases,
    )


def parse_bases(str_):
    if str_ is None:
        raise ParseError("nucleic body is required: give a base sequence")
    bases = [parse_base(raw.strip(), index)
             for index, raw in enumerate(str_.split("-"))]
    if not bases:
        raise ParseError("nucleic acid sequence is empty")
    return bases


def parse_base(token: str, index: int) -> NucleicBase:
    if not token:
        raise ParseError(
            f"nucleic acid sequence has an empty base token (position {index + 1})")
    match = NUCLEIC_BASE_PATTERN.match(token)
    if not match:
        raise ParseError(
            f"invalid nucleic acid base token {ruby_inspect(token)} "
            "(expected A, C, G, T or U, optionally with a modification such as C(m6A))")
    modification = match.group(2).strip() if match.group(2) is not None else None
    if modification == "":
        modification = None
    return NucleicBase(code=match.group(1), modification=modification)


def validate_bases(bases, kind: str, name) -> None:
    for base in bases:
        if NucleicAcid.base_allowed(kind, base.code):
            continue
        allowed = ", ".join(NucleicAcid.BASES[kind])
        label = f"nucleic[{name}]" if name else "nucleic"
        if base.code == NucleicAcid.OTHER_BASE[kind]:
            raise ParseError(
                f"{label} does not accept base {base.code} "
                f"(mixed alphabets: {kind} accepts {allowed})")
        raise ParseError(
            f"{label} has invalid base {ruby_inspect(base.code)} (allowed: {allowed})")


# -- entry ---------------------------------------------------------------

def _parse_tree(source: str):
    """The strict shaped tree for the trimmed input, or ParseError."""
    text = source.strip()
    try:
        return _parse_native(_artifact(), text)
    except ParseFailed as failure:
        wire = failure.wire or {}
        offset = wire.get("offset")
        expected = wire.get("expected") or []
        what = ", ".join(str(item) for item in expected[:4]) if expected else "no further input"
        position = f"at char {offset + 1}" if isinstance(offset, int) else "of input"
        raise ParseError(f"Parse error {position}: expected {what}") from None


def parse_text(source: str) -> Formula:
    check_limits(source)
    raw = _parse_tree(source)
    text = source.strip()
    covered = consumed_length(raw)
    if covered < len(text):
        raise ParseError(
            f"input not fully captured: consumed {covered} of {len(text)} bytes")
    formula = adapt(raw).get("formula")
    if formula is None:
        nodes = []
    elif isinstance(formula, list):
        nodes = formula
    else:
        nodes = [formula]
    return Formula([build_node(node) for node in nodes])
