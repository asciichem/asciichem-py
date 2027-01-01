"""Semantic model - the Python mirror of AsciiChem::Model. Plain
dataclasses; the Text formatter and wire form are views over the same
tree (model-driven, one tree for every formatter)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Union

Node = Union["Atom", "Bond", "Group", "Molecule", "Reaction", "ReactionCascade",
             "ElectronConfiguration", "EmbeddedMath", "Text",
             "Crystal", "Spectrum", "Calculation", "ZMatrix", "Mechanism",
             "Polymer", "PolymerBlock", "Peptide", "NucleicAcid",
             "Adduct", "Electron", "HalfCell", "Cell", "Formula"]

BOND_ASCII = {"single": "-", "double": "=", "triple": "#", "quadruple": "##",
              "wedge": ">-", "hash": "-<", "dative": "~>", "wavy": "~~",
              "aromatic": ":"}
BOND_ENTITY = {"single": "-", "double": "=", "triple": "≡", "quadruple": "≣",
               "wedge": "↑", "hash": "↓", "dative": "→", "wavy": "∼",
               "aromatic": ":"}
ARROW_ASCII = {"forward": "->", "reverse": "<-", "equilibrium": "<=>", "resonance": "<->", "donation": "<=>+", "removal": "<=>-"}
ARROW_ENTITY = {"forward": "→", "reverse": "←", "equilibrium": "⇌", "resonance": "↔", "donation": "⇌⁺", "removal": "⇌⁻"}

# The molecule-level phase (grammar v0.11.0): the authored token maps
# to the semantic word; the renderers map back through PHASE_SPELLINGS
# so text round-trips to the authored form.
PHASES = {"aq": "aqueous", "l": "liquid", "s": "solid", "g": "gas"}
PHASE_SPELLINGS = {"aqueous": "(aq)", "liquid": "(l)", "solid": "(s)", "gas": "(g)"}
BRACKETS = {"paren": "()", "square": "[]", "brace": "{}"}
STEREO_LETTER = {"R": "R", "S": "S", "E": "E", "Z": "Z", "alpha": "alpha", "beta": "beta"}
# The authored glyph for a semantic state: the round-trip contract
# renders what the grammar reads, never the typeset arrow.
STATE_GLYPHS = {"precipitate": "v", "gas": "^"}


class AsciiChemError(Exception):
    pass


class ParseError(AsciiChemError):
    pass


class LimitError(ParseError):
    """The input exceeded a resource limit (size or nesting depth)
    before parsing (asciichem-rs#144). A ParseError subclass so every
    parse-error path reports it as usual, while callers that care can
    catch LimitError specifically."""


class FormatError(AsciiChemError):
    """A model construct the requested output format cannot render
    (an unknown convert format, or OMML output for a non-math node).
    The CLI maps it to exit 2 with the `Format error: ` prefix."""


class _Display:
    """Notebook rich-display mixin: Jupyter calls the duck-typed
    `_repr_*` methods on a returned object. The renderers live in
    display.py (imported lazily so the model stays dependency-free and
    no notebook machinery is imported at package load)."""

    def _repr_mimebundle_(self, include=None, exclude=None):
        from .display import mimebundle
        return mimebundle(self, include=include, exclude=exclude)

    def _repr_html_(self):
        from .display import mimebundle
        return mimebundle(self, include=["text/html"])["text/html"]

    def _repr_svg_(self):
        from .display import mimebundle
        return mimebundle(self, include=["image/svg+xml"])["image/svg+xml"]


@dataclass
class Atom(_Display):
    element: str
    isotope: Optional[str] = None
    atomic_number: Optional[str] = None
    subscript: Optional[str] = None
    superscript: Optional[str] = None
    charge: Optional[str] = None
    oxidation_state: Optional[str] = None
    lone_pairs: Optional[int] = None
    radical_electrons: Optional[int] = None
    ring_closures: Optional[str] = None
    aromatic: Optional[bool] = None
    hydrogens: Optional[int] = None
    x2: Optional[float] = None
    y2: Optional[float] = None
    z2: Optional[float] = None
    atom_parity: Optional[str] = None
    chirality: Optional[str] = None
    spin_multiplicity: Optional[str] = None
    atom_title: Optional[str] = None
    x_fract: Optional[float] = None
    y_fract: Optional[float] = None
    z_fract: Optional[float] = None
    # The reaction atom-map number (SMILES bracket `:n`, grammar
    # `@map(n)`) - an atom-map id, never a structure field.
    atom_map: Optional[str] = None
    # The atom's heavy ligands in the chirality marks' REFERENCE order
    # - the SMILES semantic order (previous atom, ring digits in
    # order, branches in order, continuation), as atom indices. Set
    # by the SMILES parser at marked centres only; every other path
    # leaves it None (the identity convention: the chirality speaks
    # the model's own creation order). The stereo writers fold the
    # reordering parity against the bond order from it. Parse-side
    # convention carrier, not wire state.
    ligand_order: Optional[list] = None

    def diagnostic_label(self) -> str:
        """Human-readable label for linter diagnostics ("Atom(C)")."""
        return f"Atom({self.element})"


@dataclass
class Bond(_Display):
    kind: str = "single"
    # SMILES directional single bond (/ up, \ down) flanking a
    # stereogenic double bond — orthogonal to the kind.
    direction: Optional[str] = None

    @property
    def ascii(self) -> str:
        return BOND_ASCII[self.kind]

    @property
    def entity(self) -> str:
        return BOND_ENTITY[self.kind]


@dataclass
class Group(_Display):
    nodes: list
    multiplicity: Optional[str] = None
    bracket: str = "paren"

    @property
    def open_char(self) -> str:
        return BRACKETS[self.bracket][0]

    @property
    def close_char(self) -> str:
        return BRACKETS[self.bracket][1]


@dataclass
class Identifier:
    value: str
    convention: str


@dataclass
class Name:
    content: str


@dataclass
class Molecule(_Display):
    nodes: list
    coefficient: Optional[str] = None
    stereo: Optional[str] = None
    # The molecule-level state mark (grammar v0.7.0): "precipitate"
    # (AgCl v, typeset as the down arrow) or "gas" (AgCl ^, up).
    state: Optional[str] = None
    # The molecule-level phase (grammar v0.11.0): "aqueous" (NaCl(aq)),
    # "liquid", "solid", "gas" — the tight parenthesised mhchem form.
    phase: Optional[str] = None
    names: list = field(default_factory=list)
    identifiers: list = field(default_factory=list)
    title: Optional[str] = None
    formulas: list = field(default_factory=list)
    properties: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    metadata: list = field(default_factory=list)

    def stoichiometric_coefficient(self) -> int:
        """The integer stoichiometric coefficient: the authored leading
        number, or 1 when absent or not positive. Single source for
        every consumer (reaction stoichiometry, the balance check,
        composition) - coefficients are model data, not per-caller
        parsing."""
        own = int(self.coefficient) if self.coefficient else None
        return own if own and own > 0 else 1

    def element_counts(self, with_coefficient: bool = True) -> dict[str, int]:
        """Element symbol => total atom count, recursing through groups
        and nested molecules with subscripts and multiplicities
        applied. Pass with_coefficient=False for the composition of a
        single molecule instance - identifiers describe the substance,
        not the stoichiometric multiplier."""
        multiplier = self.stoichiometric_coefficient() if with_coefficient else 1
        tally: dict[str, int] = {}
        for node in self.nodes:
            _tally_element(node, tally, multiplier)
        return tally

    def hill_formula(self) -> str:
        """Hill-system canonical formula: C first, then H, then others
        alphabetically. Single source of truth for "what is the
        canonical formula string of this molecule"
        (`H_2SO_4` -> "H2O4S" - no carbon, alpha sort)."""
        counts = self.element_counts()
        ordered: list[str] = []
        for priority in ("C", "H"):
            if priority in counts:
                ordered.append(priority)
        ordered.extend(e for e in sorted(counts) if e not in ("C", "H"))
        return "".join(f"{e}{counts[e]}" if counts[e] != 1 else e
                       for e in ordered)


def _leading_integer(raw: Optional[str]) -> int:
    """The leading integer of a digit string (Ruby's String#to_i
    semantics: leading digits, 0 when none)."""
    digits = ""
    for char in str(raw or ""):
        if char.isdigit():
            digits += char
        else:
            break
    return int(digits) if digits else 0


def _tally_element(node, tally: dict[str, int], multiplier: int) -> None:
    if isinstance(node, Atom):
        sub = _leading_integer(node.subscript) if node.subscript else 0
        count = (sub if sub > 0 else 1) * multiplier
        tally[node.element] = tally.get(node.element, 0) + count
    elif isinstance(node, Group):
        mult = _leading_integer(node.multiplicity) if node.multiplicity else 0
        for inner in node.nodes:
            _tally_element(inner, tally, multiplier * (mult if mult > 0 else 1))
    elif isinstance(node, Molecule):
        inner_coeff = node.stoichiometric_coefficient()
        for inner in node.nodes:
            _tally_element(inner, tally, multiplier * inner_coeff)


CONDITION_ROLE_PREFIXES = {
    "cat": "catalyst", "catalyst": "catalyst",
    "solv": "solvent", "solvent": "solvent",
    "reag": "reagent", "reagent": "reagent",
}



@dataclass
class Adduct(_Display):
    """The middle-dot connective between molecules at the formula
    level (grammar v0.9.0 - CuSO4 . 5H2O hydrates). N-ary: the
    components map one-to-one onto the InChI multi-component layers;
    each component's coefficient carries its multiplicity."""

    components: list = field(default_factory=list)
@dataclass
class Electron(_Display):
    """The free electron (grammar v0.12.0): a first-class species in
    half-reactions and electrode notation. `e^-` carries charge "-",
    `e^+` charge "+"; a leading coefficient counts electrons (`2e^-`).
    Electrons carry no atoms - they count in charge conservation only."""

    coefficient: Optional[str] = None
    charge: str = "-"

    def stoichiometric_coefficient(self) -> int:
        try:
            own = int(self.coefficient) if self.coefficient else 0
        except ValueError:
            own = 0
        return own if own > 0 else 1

    def charge_value(self) -> int:
        return 1 if self.charge == "+" else -1


@dataclass
class HalfCell(_Display):
    """One half of an electrochemical cell (grammar v0.12.0): the
    species on one side of the salt bridge, in author order, joined by
    the phase boundary `|`."""

    species: list = field(default_factory=list)


@dataclass
class Cell(_Display):
    """The electrochemical cell (grammar v0.12.0): two half-cells joined
    by the salt bridge `||` (`Zn(s) | Zn^2+(aq) || Cu^2+(aq) | Cu(s)`)."""

    left: HalfCell
    right: HalfCell


@dataclass
class ConditionEntry:
    role: Optional[str]
    value: str
    side: str


def _entries_for(side: str, text: Optional[str]) -> list[ConditionEntry]:
    if text is None or not text.strip():
        return []
    out: list[ConditionEntry] = []
    for chunk in text.split(";"):
        trimmed = chunk.strip()
        if not trimmed:
            continue
        prefix, colon, rest = trimmed.partition(":")
        role = CONDITION_ROLE_PREFIXES.get(prefix.strip().lower()) if colon else None
        out.append(ConditionEntry(role=role,
                                  value=rest.strip() if role else trimmed,
                                  side=side))
    return out


@dataclass
class ReactionConditions:
    above: Optional[str] = None
    below: Optional[str] = None

    @property
    def entries(self) -> list[ConditionEntry]:
        """Typed `role: value` entries derived from the bracket text
        (which stays verbatim - the round-trip source). Semicolons
        separate entries; unknown role prefixes are free text (role
        None), never an error."""
        return (_entries_for("above", self.above)
                + _entries_for("below", self.below))


@dataclass
class Reaction(_Display):
    reactants: list
    products: list
    arrow: str = "forward"
    conditions: Optional[ReactionConditions] = None

    def diagnostic_label(self) -> str:
        """Human-readable label for linter diagnostics (cascade steps
        are bare `Reaction`s, so they carry the label too)."""
        return "Reaction"

    @property
    def arrow_ascii(self) -> str:
        return ARROW_ASCII[self.arrow]

    @property
    def arrow_entity(self) -> str:
        return ARROW_ENTITY[self.arrow]


@dataclass
class ReactionCascade(_Display):
    steps: list


@dataclass
class ElectronConfiguration(_Display):
    orbitals: list  # list[(orbital, occupancy)]
    term_symbol: Optional[tuple] = None  # (multiplicity, letter, j)


@dataclass
class EmbeddedMath(_Display):
    source: str


@dataclass
class Text(_Display):
    content: str


@dataclass
class Crystal(_Display):
    """A crystallographic cell: unit-cell parameters, space group, and
    the asymmetric-unit atoms with fractional coordinates (rs#28's
    authoritative shape). The cell parameters carry the AUTHORED
    strings - the wire form casts them to numbers (the shared v1
    crystal schema's ``type: number``), and the routing casts back on
    ingestion."""
    name: Optional[str] = None
    a: Optional[str] = None
    b: Optional[str] = None
    c: Optional[str] = None
    alpha: Optional[str] = None
    beta: Optional[str] = None
    gamma: Optional[str] = None
    spacegroup: Optional[str] = None
    atoms: list = field(default_factory=list)

    # The six unit-cell parameters in canonical iteration order, split
    # lengths vs angles - the linter iterates these without
    # re-deriving subsets (the reference's LENGTH/ANGLE_FIELDS).
    CELL_PARAMS = ("a", "b", "c", "alpha", "beta", "gamma")
    LENGTH_FIELDS = ("a", "b", "c")
    ANGLE_FIELDS = ("alpha", "beta", "gamma")

    def cell_params(self) -> list[tuple[str, str]]:
        """The six cell parameters that are set, in canonical order,
        paired with their text labels - the single source of truth for
        "which cell fields are set and in what order" (the reference's
        ``each_cell_param``); formatters consult this instead of
        inlining their own field lists."""
        return [(label, value) for label in self.CELL_PARAMS
                if (value := getattr(self, label)) is not None]

    @staticmethod
    def greek_label(label: str, format: str) -> str:
        """Per-format label overrides for the angle names: MathML, HTML
        and LaTeX spell the Greek letters (the reference's
        CELL_LABELS); text spells them out."""
        if format == "latex":
            return {"alpha": r"\alpha", "beta": r"\beta",
                    "gamma": r"\gamma"}.get(label, label)
        if format in ("mathml", "html"):
            return {"alpha": "α", "beta": "β", "gamma": "γ"}.get(label, label)
        return label

    def diagnostic_label(self) -> str:
        return f"Crystal({self.name or 'unnamed'})"


@dataclass
class SpectrumPeak:
    position: Optional[str] = None
    intensity: Optional[str] = None
    multiplicity: Optional[str] = None
    assignment: Optional[str] = None


@dataclass
class Spectrum(_Display):
    technique: Optional[str] = None
    params: dict = field(default_factory=dict)
    peaks: list = field(default_factory=list)

    def diagnostic_label(self) -> str:
        return f"Spectrum({self.technique or 'unknown'})"


@dataclass
class CalculationProperty:
    title: str
    value: str
    units: Optional[str] = None


@dataclass
class Calculation(_Display):
    method: Optional[str] = None
    basis: Optional[str] = None
    properties: list = field(default_factory=list)

    def diagnostic_label(self) -> str:
        return f"Calculation({self.method}/{self.basis})"


@dataclass
class ZRow:
    atom: str
    ref1: Optional[str] = None
    distance: Optional[str] = None
    ref2: Optional[str] = None
    angle: Optional[str] = None
    ref3: Optional[str] = None
    dihedral: Optional[str] = None


@dataclass
class ZMatrix(_Display):
    rows: list = field(default_factory=list)

    def diagnostic_label(self) -> str:
        return f"ZMatrix({len(self.rows)} rows)"


@dataclass
class MechanismFlow:
    # `source` / `target` always carry the canonical endpoint text
    # (`:N` or the verbatim string); `source_map` / `target_map` carry
    # the atom-map digits when the endpoint is a map reference `:N`
    # (the #348 atom map annotation's number), binding the electron
    # flow to the mapped atom for reaction-centre validation (#351).
    source: str
    target: str
    source_map: Optional[str] = None
    target_map: Optional[str] = None


@dataclass
class MechanismStep:
    label: str
    reaction: str
    flows: list = field(default_factory=list)


@dataclass
class Mechanism(_Display):
    steps: list = field(default_factory=list)
    spectators: list = field(default_factory=list)

    def diagnostic_label(self) -> str:
        return f"Mechanism({len(self.steps)} steps)"


@dataclass
class PolymerBlock(_Display):
    """One repeat-unit block of a Polymer: an optional name, an optional
    block degree of polymerization (`count`), and the repeat-unit
    fragment nodes (`block[PS](n=100){CH_2-CH(C_6H_5)}`)."""

    name: Optional[str] = None
    count: Optional[str] = None
    nodes: list = field(default_factory=list)

    def children(self) -> list:
        """Repeat-unit boundaries are not traversed: linters skip inside
        repeat units (the reference's PolymerBlock#children)."""
        return []

    def diagnostic_label(self) -> str:
        return f"PolymerBlock({self.name if self.name is not None else 'unnamed'})"


@dataclass
class Polymer(_Display):
    """A polymer: one or more repeat-unit blocks with a degree of
    polymerization and optional metadata (asciichem-ruby#353).

    Syntax:
        polymer[PE](n=1000,head=H,tail=H){CH_2-CH_2}
        polymer[PS-b-PMMA](n=2){
          block[PS](n=100){CH_2-CH(C_6H_5)} . block[PMMA](n=200){...}
        }

    `params` keeps only the authored key/value pairs (string keys,
    authored order); the canonical Text output orders them through
    PARAM_ORDER. The repeat-unit fragment of each block is a normal
    AsciiChem node list."""

    name: Optional[str] = None
    params: dict = field(default_factory=dict)
    blocks: list = field(default_factory=list)

    # Canonical parameter order for the Text formatter and renderers.
    # Single source of truth for the outer parameter set.
    PARAM_ORDER = ("n", "head", "tail", "dispersity", "tacticity", "type", "ratio")

    def children(self) -> list:
        """Repeat-unit boundaries are not traversed: element/valence
        linters (and any other walker) skip inside repeat units."""
        return []

    def diagnostic_label(self) -> str:
        return f"Polymer({self.name if self.name is not None else 'unnamed'})"


@dataclass
class PeptideResidue:
    """One amino-acid residue of a Peptide: a three-letter IUPAC code
    plus an optional modification prefix/suffix (`D`, `Ac`, `NH2`)."""

    code: str
    modification: Optional[str] = None


@dataclass
class Peptide(_Display):
    """A peptide sequence in N to C direction (asciichem-ruby#353).

    Syntax:
        peptide[glucagon](direction=N->C){His-Ser-Gln}
        peptide[d-Ala-d-Ala](direction=N->C,N=H,C=OH){D-Ala-D-Ala}

    `residues` stays in authored order; `direction` says which way
    the written sequence reads (`C->N` reverses the chemical N->C
    order the renderers typeset)."""

    name: Optional[str] = None
    direction: str = "N->C"
    n_cap: Optional[str] = None
    c_cap: Optional[str] = None
    residues: list = field(default_factory=list)

    DIRECTIONS = ("N->C", "C->N")
    DEFAULT_DIRECTION = "N->C"
    # Three-letter IUPAC residue symbols: the 20 standard amino
    # acids plus selenocysteine (Sec) and pyrrolysine (Pyl).
    RESIDUE_CODES = (
        "Ala", "Arg", "Asn", "Asp", "Cys", "Gln", "Glu", "Gly", "His", "Ile",
        "Leu", "Lys", "Met", "Phe", "Pro", "Ser", "Thr", "Trp", "Tyr", "Val",
        "Sec", "Pyl",
    )
    # One-letter residue shorthand accepted by the parser (mapped to
    # the three-letter canonical code): the 20 standard amino acids
    # plus selenocysteine (U) and pyrrolysine (O).
    ONE_LETTER_CODES = {
        "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
        "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
        "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
        "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val",
        "U": "Sec", "O": "Pyl",
    }
    # Modifiers written after the residue (`Ala-NH2`); every other
    # modifier is a prefix (`D-Ala`, `Ac-Ala`, `Boc-Ala`, `Fmoc-Ala`).
    SUFFIX_MODIFIERS = ("NH2", "OH")
    PREFIX_MODIFIERS = ("D", "L", "Ac", "Boc", "Fmoc")

    def children(self) -> list:
        return []

    def diagnostic_label(self) -> str:
        return f"Peptide({self.name if self.name is not None else 'unnamed'})"

    def n_to_c_residues(self) -> list:
        """Residues in chemical N->C order: the authored list reads in
        the declared direction, so `C->N` reverses it."""
        return list(reversed(self.residues)) if self.direction == "C->N" else list(self.residues)

    def sequence_tokens(self) -> list:
        """Sequence typography tokens in N->C order: the N-terminal cap,
        the residue labels, and the C-terminal cap."""
        tokens: list = []
        if self.n_cap is not None:
            tokens.append(self.n_cap)
        for residue in self.n_to_c_residues():
            tokens.append(Peptide.residue_label(residue))
        if self.c_cap is not None:
            tokens.append(self.c_cap)
        return tokens

    @staticmethod
    def residue_label(residue) -> str:
        """Canonical label of one residue: prefix modifiers render as
        `mod-code` (`D-Ala`) and suffix modifiers as `code-mod`
        (`Ala-NH2`). Single source of truth for the canonical Text
        form and the renderers."""
        mod = residue.modification
        if mod is None or mod == "":
            return str(residue.code)
        if mod in Peptide.SUFFIX_MODIFIERS:
            return f"{residue.code}-{mod}"
        return f"{mod}-{residue.code}"


@dataclass
class NucleicBase:
    """One base of a NucleicAcid sequence: a one-letter code (A, C, G, T
    or U) plus an optional modified-nucleoside modifier (`m6A`, `5mC`)."""

    code: str
    modification: Optional[str] = None


@dataclass
class NucleicAcid(_Display):
    """A nucleic-acid sequence (asciichem-ruby#353): DNA (A C G T) or
    RNA (A C G U), in 5->3 or 3->5 direction, with optional terminal
    caps and per-base modifications.

    Syntax:
        nucleic[DNA](direction=5->3){A-G-C-T}
        nucleic[RNA](direction=5->3,N=OH,C=OH){A-U-G-C}
        nucleic[siRNA](direction=5->3){A-U-G-C(m6A)-A}

    `bases` stays in authored order; `direction` says which way the
    written sequence reads (`3->5` reverses the chemical 5'->3' order
    the renderers typeset). `kind` is the alphabet: explicit in the
    wire form, inferred from the name/bases by the grammar."""

    name: Optional[str] = None
    kind: str = "DNA"
    direction: str = "5->3"
    n_cap: Optional[str] = None
    c_cap: Optional[str] = None
    bases: list = field(default_factory=list)

    KINDS = ("DNA", "RNA")
    DIRECTIONS = ("5->3", "3->5")
    DEFAULT_DIRECTION = "5->3"
    BASES = {"DNA": ("A", "C", "G", "T"), "RNA": ("A", "C", "G", "U")}
    # The base that belongs to the other alphabet - the mixed-alphabet
    # rejection names it (`T` in RNA, `U` in DNA).
    OTHER_BASE = {"DNA": "U", "RNA": "T"}

    def children(self) -> list:
        return []

    def diagnostic_label(self) -> str:
        return f"NucleicAcid({self.name if self.name is not None else 'unnamed'})"

    def five_to_three_bases(self) -> list:
        """Bases in chemical 5'->3' order: the authored list reads in
        the declared direction, so `3->5` reverses it."""
        return list(reversed(self.bases)) if self.direction == "3->5" else list(self.bases)

    def sequence_tokens(self) -> list:
        """Sequence typography tokens in 5'->3' order: the 5'-terminal
        cap, the base labels, and the 3'-terminal cap."""
        tokens: list = []
        if self.n_cap is not None:
            tokens.append(self.n_cap)
        for base in self.five_to_three_bases():
            tokens.append(NucleicAcid.base_label(base))
        if self.c_cap is not None:
            tokens.append(self.c_cap)
        return tokens

    @staticmethod
    def base_label(base) -> str:
        """Canonical label of one base: `A` or `C(m6A)`."""
        mod = base.modification
        if mod is None or mod == "":
            return str(base.code)
        return f"{base.code}({mod})"

    @classmethod
    def base_allowed(cls, kind: str, code: str) -> bool:
        return code in cls.BASES.get(kind, ())

    @staticmethod
    def infer_kind(name, codes) -> str:
        """Infers the alphabet kind from the node name, then the bases:
        a name containing `RNA` is RNA, one containing `DNA` is DNA;
        otherwise `T` alone means DNA, `U` alone means RNA, and an
        ambiguous sequence defaults to DNA."""
        upcase_name = str(name or "").upper()
        if "RNA" in upcase_name:
            return "RNA"
        if "DNA" in upcase_name:
            return "DNA"

        has_t = "T" in codes
        has_u = "U" in codes
        if has_t and not has_u:
            return "DNA"
        if has_u and not has_t:
            return "RNA"
        return "DNA"


def ruby_inspect(value) -> str:
    """Ruby String#inspect shape for the parser's error messages: the
    value in double quotes with backslash, quote, and common control
    characters escaped (the reference's `#{text.inspect}`)."""
    if value is None:
        return "nil"
    text = str(value)
    out = []
    for char in text:
        if char == "\\":
            out.append("\\\\")
        elif char == '"':
            out.append('\\"')
        elif char == "\n":
            out.append("\\n")
        elif char == "\t":
            out.append("\\t")
        elif char == "\r":
            out.append("\\r")
        else:
            out.append(char)
    return '"' + "".join(out) + '"'


@dataclass
class Formula(_Display):
    nodes: list


def diagnostic_label(node) -> str:
    """Human-readable label for linter diagnostics — the Python mirror
    of `Model::Node#diagnostic_label`. Nodes with identifying fields
    override (`Atom` identifies itself by element, `Crystal` by name,
    `Reaction` stays bare); the default derives from the class name
    (snake-case words, capitalised: `ReactionCascade` ->
    "Reaction Cascade"). Keeping the override on the model keeps the
    linter OCP-clean - adding a new model class means overriding the
    method on that class, not editing a linter case statement."""
    override = getattr(node, "diagnostic_label", None)
    if callable(override):
        return override()
    return " ".join(re.findall(r"[A-Z][a-z]*", type(node).__name__))
