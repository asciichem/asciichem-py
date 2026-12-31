"""Canonical AsciiChem text formatter - the round-trip contract:
parse(s).to_text() == s for canonical s. Port of the reference
Formatter::Text."""
from __future__ import annotations

from typing import Any, Callable

from .kekule import bond_kinds as kekule_bond_kinds
from .model import (Adduct, Atom, Bond, Calculation, Cell, Crystal, Electron,
                    ElectronConfiguration, EmbeddedMath, Formula, Group,
                    HalfCell, Mechanism, Molecule, Node, NucleicAcid,
                    Peptide, Polymer, PolymerBlock,
                    Reaction, ReactionCascade, Spectrum, Text, ZMatrix,
                    Adduct,
                    ReactionConditions, STATE_GLYPHS, STEREO_LETTER,
                    PHASE_SPELLINGS)

_FORMATTERS: dict[type, Callable[[Any], str]] = {}


def _formats(cls):
    def register(fn):
        _FORMATTERS[cls] = fn
        return fn
    return register


def render(node: Node) -> str:
    return _FORMATTERS[type(node)](node)


@_formats(Formula)
def _formula(f: Formula) -> str:
    return " ".join(render(n) for n in f.nodes)


@_formats(Adduct)
def _adduct(a: Adduct) -> str:
    return " . ".join(render(c) for c in a.components)


@_formats(Electron)
def _electron(e: Electron) -> str:
    return f"{e.coefficient or ''}e^{e.charge}"


@_formats(HalfCell)
def _half_cell(h: HalfCell) -> str:
    return " | ".join(render(s) for s in h.species)


@_formats(Cell)
def _cell(c: Cell) -> str:
    return f"{render(c.left)} || {render(c.right)}"


@_formats(Molecule)
def _molecule(m: Molecule) -> str:
    prefix = m.coefficient if m.coefficient else ""
    stereo = f"({STEREO_LETTER[m.stereo]})-" if m.stereo else ""
    # Aromatic bonds render as their Kekule projection when the ring
    # admits one (kekule.py); odd rings keep the aromatic glyph (the
    # spec'd text loss, #188).
    kinds = kekule_bond_kinds(m)
    body = _molecule_body(m.nodes, kinds)
    return stereo + prefix + body + _phase_mark(m) + _state_mark(m) + _annotations(m)


def _phase_mark(m: Molecule) -> str:
    # The authored phase, tight to the units (the grammar's mhchem
    # form); the round-trip contract renders the spelling.
    return PHASE_SPELLINGS[m.phase] if m.phase else ""


def _state_mark(m: Molecule) -> str:
    """The authored phase mark, whitespace-separated: `AgCl v` /
    `AgCl ^`. The round-trip contract renders the glyph the grammar
    reads, never the typeset arrow."""
    return f" {STATE_GLYPHS[m.state]}" if m.state else ""


def _molecule_body(nodes, kinds) -> str:
    """Every Bond node renders in place — a leading or trailing bond
    (a Molecule holding a lone bond, e.g. `A - C` or `A -`) included.
    The Kekule projection applies to the chain bond between the atoms
    on either side (keyed by their positional pair)."""
    out: list[str] = []
    count = 0

    def walk(nodes):
        nonlocal count
        for node in nodes:
            if isinstance(node, Atom):
                out.append(_atom(node))
                count += 1
            elif isinstance(node, Bond):
                if node.direction == "up":
                    out.append("/")
                elif node.direction == "down":
                    out.append("\\")
                else:
                    key = (count - 1, count)
                    if count > 0 and key in kinds:
                        out.append("=" if kinds[key] == "double" else "-")
                    else:
                        out.append(node.ascii)
            elif isinstance(node, Group):
                out.append(node.open_char)
                walk(node.nodes)
                out.append(node.close_char)
                if node.multiplicity is not None:
                    out.append(f"_{node.multiplicity}")
            elif isinstance(node, Molecule):
                out.append(render(node))

    walk(nodes)
    return "".join(out)


def _annotations(m: Molecule) -> str:
    parts = []
    for n in m.names:
        parts.append(f'@name("{n.content}")')
    for i in m.identifiers:
        parts.append(f'@{i.convention}("{i.value}")')
    if m.title is not None:
        parts.append(f'@title("{m.title}")')
    for f in m.formulas:
        if f.get("concise"):
            parts.append(f'@formula("{f["concise"]}")')
    for l in m.labels:
        if l.get("value"):
            parts.append(f'@label("{l["value"]}")')
    for p in m.properties:
        if p.get("title") and p.get("value"):
            parts.append(f'@{p["title"]}("{p["value"]}")')
    for meta in m.metadata:
        parts.append(f'@meta("{meta["name"]}","{meta["content"]}")')
    return " " + " ".join(parts) if parts else ""


@_formats(Atom)
def _atom(a: Atom) -> str:
    parts = []
    if a.lone_pairs is not None:
        parts.append(":" * a.lone_pairs)
    if a.isotope is not None:
        parts.append("^" + a.isotope)
    if a.atomic_number is not None:
        parts.append("_" + a.atomic_number)
    parts.append(a.element)
    if a.subscript is not None:
        parts.append("_" + a.subscript)
    if a.superscript is not None:
        parts.append("^" + a.superscript)
    if a.charge is not None:
        parts.append("^" + a.charge)
    if a.oxidation_state is not None:
        parts.append(f"^({a.oxidation_state})")
    if a.radical_electrons is not None:
        parts.append("." * a.radical_electrons)
    if a.ring_closures is not None:
        parts.append(a.ring_closures)
    parts.append(_atom_annotation(a))
    return "".join(parts)


def _coord(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else str(v)


def _atom_annotation(a: Atom) -> str:
    parts = []
    if a.x2 is not None and a.y2 is not None:
        coord = f"@({_coord(a.x2)},{_coord(a.y2)}"
        if a.z2 is not None:
            coord += f",{_coord(a.z2)}"
        parts.append(coord + ")")
    if a.atom_parity is not None:
        parts.append("@" + a.atom_parity)
    if a.chirality is not None:
        parts.append("@" + a.chirality)
    if a.spin_multiplicity is not None:
        parts.append(f"@m({a.spin_multiplicity})")
    if a.atom_title is not None:
        parts.append(f'@t("{a.atom_title}")')
    if a.x_fract is not None and a.y_fract is not None and a.z_fract is not None:
        parts.append(f"@f({_coord(a.x_fract)},{_coord(a.y_fract)},{_coord(a.z_fract)})")
    if a.atom_map is not None:
        parts.append(f"@map({a.atom_map})")
    return "".join(parts)


@_formats(Group)
def _group(g: Group) -> str:
    body = "".join(render(n) for n in g.nodes)
    suffix = f"_{g.multiplicity}" if g.multiplicity is not None else ""
    return f"{g.open_char}{body}{g.close_char}{suffix}"


@_formats(Bond)
def _bond(b: Bond) -> str:
    # Directional single bonds spell the direction instead of the
    # plain dash (text re-parses to the same model).
    if b.direction == "up":
        return "/"
    if b.direction == "down":
        return "\\"
    return b.ascii


@_formats(Reaction)
def _reaction(r: Reaction) -> str:
    left = " + ".join(render(n) for n in r.reactants)
    right = " + ".join(render(n) for n in r.products)
    return f"{left} {_arrow_with_conditions(r)} {right}"


def _arrow_with_conditions(r: Reaction) -> str:
    arrow = r.arrow_ascii
    if r.conditions is not None:
        if r.conditions.above is not None:
            arrow += f"[{r.conditions.above}]"
        elif r.conditions.below is not None:
            # Below-only keeps the empty above bracket: a single
            # [below] bracket parses as the above condition (#116).
            arrow += "[]"
        if r.conditions.below is not None:
            arrow += f"[{r.conditions.below}]"
    return arrow


@_formats(ReactionCascade)
def _cascade(c: ReactionCascade) -> str:
    if not c.steps:
        return ""
    head = c.steps[0]
    out = f"{' + '.join(render(n) for n in head.reactants)} {_arrow_with_conditions(head)} {' + '.join(render(n) for n in head.products)}"
    for step in c.steps[1:]:
        out += f" {_arrow_with_conditions(step)} {' + '.join(render(n) for n in step.products)}"
    return out


@_formats(ElectronConfiguration)
def _ec(ec: ElectronConfiguration) -> str:
    parts = [f"{orb}^{occ}" for orb, occ in ec.orbitals]
    if ec.term_symbol:
        m, letter, j = ec.term_symbol
        parts.append(f"{m or ''}{letter or ''}" + (f"_{j}" if j else ""))
    return " ".join(parts)


@_formats(EmbeddedMath)
def _math(m: EmbeddedMath) -> str:
    return f"`{m.source}`"


@_formats(Text)
def _text(t: Text) -> str:
    return f'"{t.content}"'


@_formats(Crystal)
def _crystal(c: Crystal) -> str:
    parts = ["crystal"]
    if c.name is not None:
        parts.append(f"[{c.name}]")
    params = [f"{label}={value}" for label, value in c.cell_params()]
    if c.spacegroup is not None:
        params.append(f"sg={c.spacegroup}")
    if params:
        parts.append("(" + ",".join(params) + ")")
    if c.atoms:
        parts.append("{" + " ".join(render(a) for a in c.atoms) + "}")
    return "".join(parts)


@_formats(Spectrum)
def _spectrum(s: Spectrum) -> str:
    parts = ["spectrum"]
    if s.technique is not None:
        parts.append(f"[{s.technique}]")
    if s.params:
        # A parameter without a value (None) renders as `k=`, the
        # reference's nil-to-empty text.
        parts.append("(" + ",".join(f"{k}={'' if v is None else v}"
                                    for k, v in s.params.items()) + ")")
    if s.peaks:
        lines = []
        for p in s.peaks:
            line = f"{'' if p.position is None else p.position}: " \
                   f"{'' if p.intensity is None else p.intensity}"
            if p.multiplicity is not None:
                line += f" {p.multiplicity}"
            if p.assignment is not None:
                line += f' "{p.assignment}"'
            lines.append(line)
        parts.append("{\n  " + "\n  ".join(lines) + "\n}")
    return "".join(parts)


@_formats(Calculation)
def _calculation(c: Calculation) -> str:
    parts = ["calc"]
    params = [p for p in (c.method, c.basis) if p is not None]
    if params:
        parts.append("(" + "/".join(params) + ")")
    if c.properties:
        lines = []
        for p in c.properties:
            line = f"{p.title}: {p.value}"
            if p.units is not None:
                line += f" {p.units}"
            lines.append(line)
        parts.append("{\n  " + "\n  ".join(lines) + "\n}")
    return "".join(parts)


@_formats(ZMatrix)
def _zmatrix(z: ZMatrix) -> str:
    parts = ["zmatrix"]
    if z.rows:
        lines = []
        for r in z.rows:
            tokens = [r.atom]
            if r.ref1 is not None:
                tokens += [r.ref1, r.distance]
            if r.ref2 is not None:
                tokens += [r.ref2, r.angle]
            if r.ref3 is not None:
                tokens += [r.ref3, r.dihedral]
            lines.append("  ".join(t for t in tokens if t is not None))
        parts.append("{\n  " + "\n  ".join(lines) + "\n}")
    return "".join(parts)


def _mechanism_step_text(step) -> str:
    if not step.flows:
        return step.reaction
    arrows = "; ".join(f"{f.source} > {f.target}" for f in step.flows)
    return f"{step.reaction} | flow: {arrows}"


@_formats(Polymer)
def _polymer(polymer: Polymer) -> str:
    parts = ["polymer"]
    if polymer.name is not None:
        parts.append(f"[{polymer.name}]")
    params = [f"{key}={value}" for key, value in _polymer_param_pairs(polymer)]
    if params:
        parts.append("(" + ",".join(params) + ")")
    parts.append("{" + _polymer_body_text(polymer) + "}")
    return "".join(parts)


def _polymer_param_pairs(polymer: Polymer):
    """Canonical parameter order: authored keys ordered through
    Polymer.PARAM_ORDER, then any extra authored keys (defensive:
    never silently drop)."""
    params = polymer.params or {}
    known = [(key, params[key]) for key in Polymer.PARAM_ORDER if key in params]
    extra = [(key, value) for key, value in params.items()
             if key not in Polymer.PARAM_ORDER]
    return known + extra


def _polymer_body_text(polymer: Polymer) -> str:
    """A single plain block (no name, no count) is the repeat unit
    itself; every other polymer joins its blocks with ` . `."""
    blocks = polymer.blocks or []
    if len(blocks) == 1 and blocks[0].name is None and blocks[0].count is None:
        return _render_block_nodes(blocks[0])
    return " . ".join(render(block) for block in blocks)


def _render_block_nodes(block: PolymerBlock) -> str:
    return _formula(Formula(nodes=block.nodes))


@_formats(PolymerBlock)
def _polymer_block(block: PolymerBlock) -> str:
    """A block renders its own `block[NAME](n=COUNT){BODY}` form when
    named or counted; a polymer whose single block is plain emits the
    repeat unit directly (see _polymer_body_text)."""
    parts = ["block"]
    if block.name is not None:
        parts.append(f"[{block.name}]")
    if block.count is not None:
        parts.append(f"(n={block.count})")
    parts.append("{" + _render_block_nodes(block) + "}")
    return "".join(parts)


@_formats(Peptide)
def _peptide(peptide: Peptide) -> str:
    params = [f"direction={peptide.direction}"]
    if peptide.n_cap is not None:
        params.append(f"N={peptide.n_cap}")
    if peptide.c_cap is not None:
        params.append(f"C={peptide.c_cap}")
    residues = [Peptide.residue_label(residue) for residue in peptide.residues]
    return f"{_named_prefix('peptide', peptide.name)}({','.join(params)}){{{'-'.join(residues)}}}"


@_formats(NucleicAcid)
def _nucleic_acid(node: NucleicAcid) -> str:
    params = [f"direction={node.direction}"]
    if node.n_cap is not None:
        params.append(f"N={node.n_cap}")
    if node.c_cap is not None:
        params.append(f"C={node.c_cap}")
    bases = [NucleicAcid.base_label(base) for base in node.bases]
    return f"{_named_prefix('nucleic', node.name)}({','.join(params)}){{{'-'.join(bases)}}}"


def _named_prefix(keyword: str, name) -> str:
    return f"{keyword}[{name}]" if name is not None else keyword


@_formats(Mechanism)
def _mechanism(m: Mechanism) -> str:
    parts = ["mechanism"]
    if m.steps or m.spectators:
        lines = [f"{s.label}: {_mechanism_step_text(s)}" for s in m.steps]
        lines += [f"spectator: {sp}" for sp in m.spectators]
        parts.append("{\n  " + "\n  ".join(lines) + "\n}")
    return "".join(parts)
