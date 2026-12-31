"""Presentation MathML formatter - byte-identical port of the
reference AsciiChem::Formatter::Mathml (single-contract rule: the
shared mathml corpus goldens are exact string comparisons).

Emission mirrors Nokogiri's default pretty-printing: elements with
element children are multi-line with 2-space indent; text-only
elements are single-line; empty elements self-close."""
from __future__ import annotations

import re
from typing import Any, Callable, cast

from leptris import fromstring

from .model import (Adduct,Atom, Bond, Calculation, Cell, Crystal, Electron, ElectronConfiguration,
                    EmbeddedMath, Formula, Group, HalfCell, Mechanism, Molecule, Node,
                    NucleicAcid, Peptide, Polymer, PolymerBlock,
                    Reaction, ReactionCascade, Spectrum, Text, ZMatrix,
                    STEREO_LETTER, AsciiChemError,
                    PHASE_SPELLINGS)
from .engine import parse_text
from .math_plurimath import mathml_for_source

MATHML_NS = "http://www.w3.org/1998/Math/MathML"

_FORMATTERS: dict[type, Callable[[Any], _El]] = {}


def _formats(cls):
    def register(fn):
        _FORMATTERS[cls] = fn
        return fn
    return register


class _El:
    """Immutable-ish XML element: either text-bearing or child-bearing."""

    __slots__ = ("name", "attrs", "text", "children")

    def __init__(self, name, attrs=None, text=None, children=None):
        self.name = name
        self.attrs = attrs
        self.text = text
        self.children = children or []


def _escape_text(value: str) -> str:
    return (value.replace("&", "&amp;")
                 .replace("<", "&lt;")
                 .replace(">", "&gt;"))


def _escape_attr(value: str) -> str:
    return _escape_text(value).replace('"', "&quot;")


def _serialize(el: _El, depth: int = 0) -> str:
    pad = " " * (depth * 2)
    attrs = ""
    if el.attrs:
        attrs = "".join(f' {k}="{_escape_attr(v)}"' for k, v in el.attrs.items())
    if el.text is not None:
        if el.text == "":
            return f"{pad}<{el.name}{attrs}/>"
        return f"{pad}<{el.name}{attrs}>{_escape_text(el.text)}</{el.name}>"
    if not el.children:
        return f"{pad}<{el.name}{attrs}/>"
    inner = "\n".join(_serialize(c, depth + 1) for c in el.children)
    return f"{pad}<{el.name}{attrs}>\n{inner}\n{pad}</{el.name}>"


def _el(name, attrs=None, children=None):
    return _El(name, attrs=attrs, children=children)


def _mi(content) -> _El:
    return _El("mi", attrs={"mathvariant": "normal"}, text=str(content))


def _mn(content) -> _El:
    return _El("mn", text=str(content))


def _mo(content) -> _El:
    return _El("mo", text=str(content))


def _mtext(content) -> _El:
    return _El("mtext", text=str(content))


def render(node: Node) -> _El:
    return _FORMATTERS[type(node)](node)


def render_mathml(formula) -> str:
    xml = _serialize(render(formula))
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{xml}\n'


def render_fragment(node: Node) -> str:
    """One node's MathML without the document wrapper (declaration and
    trailing newline) - the embeddable face the html formatter inlines
    for embedded math."""
    return _serialize(render(node))


@_formats(Formula)
def _formula(f: Formula) -> _El:
    return _el("math", {"xmlns": MATHML_NS}, [_el("mrow", None, [render(n) for n in f.nodes])])


@_formats(Molecule)
def _molecule(m: Molecule) -> _El:
    children = []
    if m.stereo:
        children.append(_mtext(f"({STEREO_LETTER[m.stereo]})-"))
    if m.coefficient is not None:
        children.append(_mn(m.coefficient))
    children.extend(render(n) for n in m.nodes)
    # mhchem typesets the phase as upright text.
    if m.phase is not None:
        children.append(_mtext(PHASE_SPELLINGS[m.phase]))
    if m.state is not None:
        children.append(_mo("↓" if m.state == "precipitate" else "↑"))
    return _el("mrow", None, children)


@_formats(Adduct)
def _adduct(a: Adduct) -> _El:
    children: list = []
    for index, component in enumerate(a.components):
        if index > 0:
            children.append(_mo("·"))
        children.append(render(component))
    return _el("mrow", None, children)


@_formats(Electron)
def _electron(electron: Electron) -> _El:
    children = []
    if electron.coefficient is not None:
        children.append(_mn(electron.coefficient))
    super_node = _charge_row(electron.charge) or _mo(electron.charge)
    children.append(_el("msup", None, [_mi("e"), super_node]))
    return _el("mrow", None, children)


@_formats(HalfCell)
def _half_cell(half_cell: HalfCell) -> _El:
    children = []
    for index, species in enumerate(half_cell.species):
        if index > 0:
            children.append(_mo("|"))
        children.append(render(species))
    return _el("mrow", None, children)


@_formats(Cell)
def _cell(cell: Cell) -> _El:
    return _el("mrow", None, [render(cell.left), _mo("||"), render(cell.right)])


@_formats(Atom)
def _atom(atom: Atom) -> _El:
    base = _mi(atom.element)
    if atom.isotope is not None:
        # The prescript pair is (left-subscript, left-superscript):
        # the atomic number sits under the mass number - none when
        # absent.
        base = _el("mmultiscripts", None,
                   [base, _el("none"), _el("none"), _el("mprescripts"),
                    _mn(atom.atomic_number) if atom.atomic_number is not None
                    else _el("none"),
                    _mn(atom.isotope)])
    if atom.lone_pairs is not None:
        base = _el("mrow", None, [_mtext(":" * atom.lone_pairs), base])
    base = _wrap_sub_and_super(base, atom)
    if atom.radical_electrons is not None:
        base = _el("mrow", None, [base, _mtext("." * atom.radical_electrons)])
    if atom.ring_closures is not None:
        base = _el("mrow", None, [base, _mn(atom.ring_closures)])
    return base


def _wrap_sub_and_super(base: _El, atom: Atom) -> _El:
    has_sub = atom.subscript not in (None, "")
    super_node = _super_element(atom)
    if not has_sub and super_node is None:
        return base
    if has_sub and super_node is None:
        return _el("msub", None, [base, _mn(atom.subscript)])
    if not has_sub and super_node is not None:
        return _el("msup", None, [base, super_node])
    return _el("msubsup", None, [base, _mn(atom.subscript), super_node])


def _super_element(atom: Atom):
    # charge > oxidation state > raw superscript (reference priority).
    if atom.charge is not None:
        row = _charge_row(atom.charge)
        if row is not None:
            return row
    if atom.oxidation_state is not None:
        return _el("mrow", None, [_mi(atom.oxidation_state)])
    if atom.superscript is not None:
        return _mn(atom.superscript)
    return None


def _charge_row(charge: str):
    digits_sign = re.match(r"^(\d*)([+-])$", charge)
    sign_digits = re.match(r"^([+-])(\d*)$", charge) if digits_sign is None else None
    if digits_sign is not None:
        digits, sign = digits_sign.group(1), digits_sign.group(2)
    elif sign_digits is not None:
        digits, sign = sign_digits.group(2), sign_digits.group(1)
    else:
        return None
    children = []
    if digits != "":
        children.append(_mn(digits))
    children.append(_mo(sign))
    return _el("mrow", None, children)


@_formats(Bond)
def _bond(b: Bond) -> _El:
    return _mo(b.entity)


@_formats(Group)
def _group(g: Group) -> _El:
    children = [_mo(g.open_char)]
    children.extend(render(n) for n in g.nodes)
    children.append(_mo(g.close_char))
    row = _el("mrow", None, children)
    if g.multiplicity is None:
        return row
    return _el("msub", None, [row, _mn(g.multiplicity)])


def _add_terms(children: list, terms) -> None:
    for index, term in enumerate(terms):
        if index > 0:
            children.append(_mo("+"))
        children.append(render(term))


def _render_arrow(reaction: Reaction) -> _El:
    op = _mo(reaction.arrow_entity)
    if reaction.conditions is None:
        return op
    above = reaction.conditions.above
    below = reaction.conditions.below
    if above is None and below is None:
        return op
    if above is not None and below is not None:
        name = "munderover"
    elif above is not None:
        name = "mover"
    else:
        name = "munder"
    children = [op]
    if above is not None:
        children.append(_render_condition(above))
    if below is not None:
        children.append(_render_condition(below))
    return _el(name, None, children)


def _render_condition(text):
    if not text:
        return _mtext("")
    try:
        formula = parse_text(text)
        return _el("mrow", None, [render(n) for n in formula.nodes])
    except AsciiChemError:
        return _mtext(text)


@_formats(Reaction)
def _reaction(r: Reaction) -> _El:
    children: list[_El] = []
    _add_terms(children, r.reactants)
    children.append(_render_arrow(r))
    _add_terms(children, r.products)
    return _el("mrow", None, children)


@_formats(ReactionCascade)
def _cascade(c: ReactionCascade) -> _El:
    if not c.steps:
        return _el("mrow")
    children: list[_El] = []
    _add_terms(children, c.steps[0].reactants)
    for step in c.steps:
        children.append(_render_arrow(step))
        _add_terms(children, step.products)
    return _el("mrow", None, children)


@_formats(ElectronConfiguration)
def _electron_configuration(ec: ElectronConfiguration) -> _El:
    children = []
    for index, (orbital, occupancy) in enumerate(ec.orbitals):
        if index > 0:
            children.append(_mo(" "))
        children.append(_el("msup", None, [_mi(orbital), _mn(occupancy)]))
    return _el("mrow", None, children)


def _local_name(tag: str) -> str:
    if tag.startswith("{"):
        return tag.split("}", 1)[1]
    return tag


def _graft_mathml(engine_mml: str) -> _El:
    """The engine's MathML grafts the way the reference does: each
    top-level child of the engine's <math> re-serializes into the
    formula's mrow with the namespace re-declared on it. The parse
    rides leptris (the mandated XML layer); conversion is strict -
    a mixed-content element raises rather than rendering wrong bytes."""
    root = fromstring(engine_mml)
    children = [_convert_element(child, True) for child in cast(Any, root)]
    return _el("mrow", None, children)


def _convert_element(node, top_level: bool) -> _El:
    attrs = {}
    if top_level:
        attrs["xmlns"] = node.namespace or MATHML_NS
    for name, value in node.attribute_pairs():
        if name == "xmlns":
            continue
        attrs[name] = value
    elements = list(node)
    texts = []
    if node.text is not None and node.text.strip() != "":
        texts.append(node.text)
    for child in elements:
        if child.tail is not None and child.tail.strip() != "":
            texts.append(child.tail)
    name = _local_name(node.tag)
    if not elements:
        return _El(name, attrs=attrs or None, text="".join(texts))
    if texts:
        raise AsciiChemError(
            f"mixed-content MathML element <{name}> cannot be grafted")
    return _El(name, attrs=attrs or None,
               children=[_convert_element(child, False) for child in elements])


@_formats(EmbeddedMath)
def _embedded_math(em: EmbeddedMath) -> _El:
    # The reference embeds Plurimath-rendered MathML (parsed into the
    # mml gem and re-serialized: each top-level child grafted into
    # the mrow with the namespace re-declared). With the plurimath
    # math extra installed the same graft runs here (the engine's
    # MathML parses through leptris - every byte of XML parsing
    # rides the leptris engine); without it the source degrades to
    # <mtext>, spec'd (tests/test_math_plurimath.py).
    mml = mathml_for_source(em.source)
    if mml is None:
        return _mtext(em.source)
    return _graft_mathml(mml)


@_formats(Text)
def _text(t: Text) -> _El:
    return _mtext(t.content)


def _named_bracket(content) -> _El:
    return _el("mrow", None, [_mo("["), _mtext(content), _mo("]")])


def _simple_table(rows) -> _El:
    return _el("mtable", None, [
        _el("mtr", None, [_el("mtd", None, [cell]) for cell in row])
        for row in rows
    ])


@_formats(Crystal)
def _crystal(crystal: Crystal) -> _El:
    children = [_mi("crystal")]
    if crystal.name is not None:
        children.append(_named_bracket(crystal.name))
    params = [[_mi(Crystal.greek_label(label, "mathml")), _mn(value)]
              for label, value in crystal.cell_params()]
    if params:
        children.append(_simple_table(params))
    if crystal.atoms:
        rows = [[_mn(i + 1), render(atom)] for i, atom in enumerate(crystal.atoms)]
        children.append(_simple_table(rows))
    return _el("mrow", None, children)


@_formats(Spectrum)
def _spectrum(spectrum: Spectrum) -> _El:
    children = [_mi("spectrum")]
    if spectrum.technique is not None:
        children.append(_named_bracket(spectrum.technique))
    if spectrum.params:
        rows = [[_mi(key), _mtext(value)] for key, value in spectrum.params.items()]
        children.append(_simple_table(rows))
    if spectrum.peaks:
        rows = []
        for peak in spectrum.peaks:
            row = [_mn(peak.position or ""), _mn(peak.intensity or "")]
            if peak.multiplicity is not None:
                row.append(_mi(peak.multiplicity))
            if peak.assignment is not None:
                row.append(_mtext(peak.assignment))
            rows.append(row)
        children.append(_simple_table(rows))
    return _el("mrow", None, children)


@_formats(Calculation)
def _calculation(calc: Calculation) -> _El:
    children = [_mi("calc")]
    if calc.method is not None or calc.basis is not None:
        children.append(_named_bracket("/".join(p for p in (calc.method, calc.basis) if p)))
    if calc.properties:
        rows = []
        for prop in calc.properties:
            row = [_mi(prop.title), _mn(prop.value)]
            if prop.units is not None:
                row.append(_mi(prop.units))
            rows.append(row)
        children.append(_simple_table(rows))
    return _el("mrow", None, children)


@_formats(ZMatrix)
def _zmatrix(zm: ZMatrix) -> _El:
    children = [_mi("zmatrix")]
    if zm.rows:
        rows = []
        for row in zm.rows:
            cells = [_mi(row.atom)]
            if row.ref1 is not None:
                cells.extend([_mi(row.ref1), _mn(row.distance or "")])
            if row.ref2 is not None:
                cells.extend([_mi(row.ref2), _mn(row.angle or "")])
            if row.ref3 is not None:
                cells.extend([_mi(row.ref3), _mn(row.dihedral or "")])
            rows.append(cells)
        children.append(_simple_table(rows))
    return _el("mrow", None, children)


# -- Polymers and biologics (asciichem-ruby#353) ---------------------
#
# Polymer repeat units typeset in bracket notation with the degree of
# polymerization as a subscript (`[ ... ]_n`); block copolymers join
# their blocks with the adduct `·` connective. Peptides and nucleic
# acids typeset as a sequence row in chemical order (N->C / 5'->3',
# so a `C->N`/`3->5` spelling is reversed) with terminal caps as end
# tokens.

@_formats(Polymer)
def _polymer(polymer: Polymer) -> _El:
    mrow = _el("mrow")
    mrow.children.append(_mi("polymer"))
    if polymer.name is not None:
        mrow.children.append(_named_bracket(polymer.name))
    fallback = (polymer.params or {}).get("n")
    for index, block in enumerate(polymer.blocks):
        if index > 0:
            mrow.children.append(_mo("·"))
        mrow.children.append(_polymer_block_element(block, fallback))
    return mrow


@_formats(PolymerBlock)
def _polymer_block(block: PolymerBlock) -> _El:
    return _polymer_block_element(block, None)


def _polymer_block_element(block: PolymerBlock, fallback_subscript) -> _El:
    """The repeat-unit bracket `[ ... ]` with the subscript (the block
    count, else the polymer's n); `unknown` typesets as an identifier,
    digits as a number."""
    bracket = _el("mrow")
    bracket.children.append(_mo("["))
    for node in block.nodes:
        bracket.children.append(render(node))
    bracket.children.append(_mo("]"))
    subscript = block.count if block.count is not None else fallback_subscript
    if subscript is None:
        return bracket
    msub = _el("msub")
    msub.children.append(bracket)
    msub.children.append(_subscript_element(subscript))
    return msub


def _subscript_element(value) -> _El:
    text = str(value)
    return _mn(text) if re.fullmatch(r"\d+", text) else _mi(text)


@_formats(Peptide)
def _peptide(peptide: Peptide) -> _El:
    return _sequence_construct("peptide", peptide.name, peptide.sequence_tokens())


@_formats(NucleicAcid)
def _nucleic_acid(node: NucleicAcid) -> _El:
    return _sequence_construct("nucleic", node.name, node.sequence_tokens())


def _sequence_construct(keyword: str, name, tokens) -> _El:
    """`<mrow><mi>kind</mi>[name]<mrow>token-token-...</mrow></mrow>`."""
    mrow = _el("mrow")
    mrow.children.append(_mi(keyword))
    if name is not None:
        mrow.children.append(_named_bracket(name))
    mrow.children.append(_sequence_row(tokens))
    return mrow


def _sequence_row(tokens) -> _El:
    mrow = _el("mrow")
    for index, token in enumerate(tokens):
        if index > 0:
            mrow.children.append(_mo("-"))
        mrow.children.append(_mtext(token))
    return mrow


@_formats(Mechanism)
def _mechanism(mech: Mechanism) -> _El:
    children = [_mi("mechanism")]
    if mech.steps or getattr(mech, "spectators", []):
        rows = [[_mi(s.label), _mtext(s.reaction)] for s in mech.steps]
        for spectator in getattr(mech, "spectators", []):
            rows.append([_mi("spectator"), _mtext(spectator)])
        children.append(_simple_table(rows))
    return _el("mrow", None, children)
