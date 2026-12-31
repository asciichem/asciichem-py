"""Electrons, half-reactions, and electrochemical cells (grammar v0.12.0,
asciichem-grammar#20): the Python mirror of the Ruby reference specs."""
import json

import pytest

import asciichem as a
from asciichem import linter
from asciichem.model import (Cell, Electron, HalfCell, Molecule, ParseError,
                             Reaction)


def test_electron_round_trips():
    formula = a.parse("e^-")
    node = formula.nodes[0]
    assert isinstance(node, Electron)
    assert node.charge == "-"
    assert node.coefficient is None
    assert a.render(formula) == "e^-"


def test_positive_electron():
    node = a.parse("e^+").nodes[0]
    assert node.charge == "+"
    assert node.charge_value() == 1
    assert a.render(a.parse("e^+")) == "e^+"


def test_electron_coefficient():
    node = a.parse("2e^-").nodes[0]
    assert node.coefficient == "2"
    assert node.stoichiometric_coefficient() == 2
    assert a.render(a.parse("2e^-")) == "2e^-"


def test_bare_e_rejects():
    with pytest.raises(ParseError):
        a.parse("e")


def test_systematic_element_name_not_split():
    with pytest.raises(ParseError):
        a.parse("Uue")


def test_non_unit_electron_charge_rejects():
    with pytest.raises(ParseError):
        a.parse("e^2-")


def test_electron_formatters():
    formula = a.parse("e^-")
    assert a.render_html(formula) == '<span class="asciichem">e<sup>-</sup></span>'
    assert a.render_latex(formula) == "\\ce{e^{-}}"
    mathml = a.render_mathml(formula)
    assert "<msup>" in mathml
    assert '<mi mathvariant="normal">e</mi>' in mathml
    assert "<mo>-</mo>" in mathml
    assert "<svg" in a.render_svg(formula)


def test_electron_wire_round_trip():
    formula = a.parse("2e^-")
    wire = json.loads(a.to_model_json(formula))
    node = wire["nodes"][0]
    assert node == {"type": "electron", "coefficient": "2", "charge": "-"}
    assert a.render(a.from_model_json(wire)) == "2e^-"


def test_electron_cml_round_trip():
    formula = a.parse("2e^-")
    back = a.parse_cml(a.to_cml(formula))
    assert isinstance(back.nodes[0], Electron)
    assert a.render(back) == "2e^-"


def test_half_reaction_parses():
    reaction = a.parse("Fe^3+ + e^- -> Fe^2+").nodes[0]
    assert isinstance(reaction, Reaction)
    assert isinstance(reaction.reactants[0], Molecule)
    assert isinstance(reaction.reactants[1], Electron)
    assert isinstance(reaction.products[0], Molecule)
    assert a.render(a.parse("Fe^3+ + e^- -> Fe^2+")) == "Fe^3+ + e^- -> Fe^2+"


def test_half_reaction_coefficient_electron():
    formula = a.parse("Cu^2+ + 2e^- -> Cu(s)")
    reaction = formula.nodes[0]
    assert isinstance(reaction.reactants[1], Electron)
    assert reaction.reactants[1].coefficient == "2"
    assert a.render(formula) == "Cu^2+ + 2e^- -> Cu(s)"


def test_half_reactions_lint_clean():
    assert linter.run(a.parse("Fe^3+ + e^- -> Fe^2+")) == []
    assert linter.run(a.parse("Cu^2+ + 2e^- -> Cu(s)")) == []


def test_unbalanced_half_reaction_charge_flagged():
    messages = [d.message for d in linter.run(a.parse("Cu^2+ + e^- -> Cu(s)"))]
    assert any("charge is not balanced" in m for m in messages)


def test_half_reaction_wire_and_cml_round_trip():
    formula = a.parse("Fe^3+ + e^- -> Fe^2+")
    wire = json.loads(a.to_model_json(formula))
    assert a.render(a.from_model_json(wire)) == "Fe^3+ + e^- -> Fe^2+"
    assert a.render(a.parse_cml(a.to_cml(formula))) == "Fe^3+ + e^- -> Fe^2+"


CELL_TEXT = "Zn(s) | Zn^2+(aq) || Cu^2+(aq) | Cu(s)"


def test_cell_parses():
    cell = a.parse(CELL_TEXT).nodes[0]
    assert isinstance(cell, Cell)
    assert isinstance(cell.left, HalfCell)
    assert [a.render(m) for m in cell.left.species] == ["Zn(s)", "Zn^2+(aq)"]
    assert [a.render(m) for m in cell.right.species] == ["Cu^2+(aq)", "Cu(s)"]
    assert a.render(a.parse(CELL_TEXT)) == CELL_TEXT


def test_cell_canonicalises_whitespace():
    compact = "Zn(s)|Zn^2+(aq)||Cu^2+(aq)|Cu(s)"
    assert a.render(a.parse(compact)) == CELL_TEXT


def test_half_cell_three_species():
    source = "A | B | C || D | E"
    cell = a.parse(source).nodes[0]
    assert len(cell.left.species) == 3
    assert len(cell.right.species) == 2
    assert a.render(a.parse(source)) == source


def test_cell_requires_salt_bridge():
    with pytest.raises(ParseError):
        a.parse("Zn(s) | Zn^2+(aq)")


def test_cell_rejects_bare_and_dangling_bridge():
    with pytest.raises(ParseError):
        a.parse("||")
    with pytest.raises(ParseError):
        a.parse("Zn(s) || Cu(s) ||")


def test_cell_formatters():
    formula = a.parse(CELL_TEXT)
    assert "Zn(s) | Zn<sup>2+</sup>(aq) || Cu<sup>2+</sup>(aq) | Cu(s)" in a.render_html(formula)
    latex = a.render_latex(formula)
    assert "|" in latex and "||" in latex
    mathml = a.render_mathml(formula)
    assert "<mo>|</mo>" in mathml
    assert "<mo>||</mo>" in mathml
    assert "<svg" in a.render_svg(formula)


def test_cell_wire_and_cml_round_trip():
    formula = a.parse(CELL_TEXT)
    wire = json.loads(a.to_model_json(formula))
    assert wire["nodes"][0]["type"] == "cell"
    assert a.render(a.from_model_json(wire)) == CELL_TEXT
    back = a.parse_cml(a.to_cml(formula))
    assert isinstance(back.nodes[0], Cell)
    assert a.render(back) == CELL_TEXT
