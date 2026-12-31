"""mhchem import (asciichem.mhchem): the Python mirror of the Ruby
reference specs for \\ce{...} / \\pu{...} translation, round-trip, and
positioned rejections, plus the CLI contract shapes."""
import io

import pytest

from asciichem import parse_mhchem, translate_mhchem
from asciichem import cli
from asciichem.latex import render as render_latex
from asciichem.model import EmbeddedMath, ParseError
from asciichem.text import render


def invoke(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


# -- formulas ------------------------------------------------------------

FORMULA_CASES = {
    "\\ce{H2O}": "H_2O",
    "\\ce{Ca^{2+}}": "Ca^2+",
    "\\ce{SO4^2-}": "SO_4^2-",
    "\\ce{^{14}C}": "^14C",
    "\\ce{^14C}": "^14C",
    "\\ce{^{14}_{6}C}": "^14_6C",
    "\\ce{2 H2O}": "2H_2O",
    "\\ce{H2O(l)}": "H_2O(l)",
    "\\ce{NaCl(aq)}": "NaCl(aq)",
    "\\ce{AgCl(s)}": "AgCl(s)",
    "\\ce{CO2(g)}": "CO_2(g)",
    "\\ce{H2O (l)}": "H_2O(l)",
    "\\ce{H2O\\text{(l)}}": "H_2O(l)",
    "\\ce{Ca(OH)2}": "Ca(OH)_2",
    "\\ce{(NH4)2SO4}": "(NH_4)_2SO_4",
    "\\ce{Na+}": "Na^+",
    "\\ce{Cl-}": "Cl^-",
    "\\ce{Fe3+}": "Fe^3+",
    "\\ce{Na+(aq)}": "Na^+(aq)",
    "\\ce{SO4^2-(aq)}": "SO_4^2-(aq)",
    "\\ce{CuSO4.5H2O}": "CuSO_4 . 5H_2O",
    "\\ce{CuSO4 . 5H2O}": "CuSO_4 . 5H_2O",
    "\\ce{CuSO4\\cdot 5H2O}": "CuSO_4 . 5H_2O",
    "\\ce{A-B}": "A-B",
    "\\ce{A=B}": "A=B",
    "\\ce{A#B}": "A#B",
    "\\ce{A\\bond{-}B}": "A-B",
    "\\ce{A\\bond{=}B}": "A=B",
    "\\ce{A\\bond{#}B}": "A#B",
    "\\ce{A\\bond{->}B}": "A~>B",
    "\\ce{A\\bond{>}B}": "A>-B",
    "\\ce{A\\bond{<}B}": "A-<B",
    "\\ce{A\\bond{~}B}": "A~~B",
    "\\ce{[Fe(CN)6]}": "[Fe(CN)_6]",
}


@pytest.mark.parametrize("source,expected",
                         sorted(FORMULA_CASES.items()))
def test_imports_mhchem_formulas(source, expected):
    assert render(parse_mhchem(source)) == expected


REACTION_CASES = {
    "\\ce{2H2 + O2 -> 2H2O}": "2H_2 + O_2 -> 2H_2O",
    "\\ce{A <- B}": "A <- B",
    "\\ce{A <=> B}": "A <=> B",
    "\\ce{A <-> B}": "A <-> B",
    "\\ce{A <=>> B}": "A <=> B",
    "\\ce{A <<=> B}": "A <=> B",
    "\\ce{A ->[heat] B}": "A ->[heat] B",
    "\\ce{A ->[][water] B}": "A ->[][water] B",
    "\\ce{A ->[cat: Pd][water] B}": "A ->[cat: Pd][water] B",
    "\\ce{A ->[][] B}": "A -> B",
    "\\ce{A -> B -> C}": "A -> B -> C",
    "\\ce{MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O}":
        "MnO_4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H_2O",
    "\\ce{Fe^{3+} + 3OH^- -> Fe(OH)3(s)}":
        "Fe^3+ + 3OH^- -> Fe(OH)_3(s)",
}


@pytest.mark.parametrize("source,expected",
                         sorted(REACTION_CASES.items()))
def test_imports_mhchem_reactions(source, expected):
    assert render(parse_mhchem(source)) == expected


# -- \pu and math --------------------------------------------------------

def test_imports_pu_as_embedded_math_with_content_verbatim():
    formula = parse_mhchem("\\pu{123 kJ mol-1}")
    assert isinstance(formula.nodes[0], EmbeddedMath)
    assert formula.nodes[0].source == "123 kJ mol-1"
    assert render(formula) == "`123 kJ mol-1`"


def test_imports_dollar_math_inside_ce_the_same_way():
    assert render(parse_mhchem("\\ce{$123 kJ mol-1$}")) == "`123 kJ mol-1`"


def test_imports_a_sequence_of_macros_into_one_formula():
    assert render(parse_mhchem("\\ce{H2O} \\pu{18 g mol-1}")) \
        == "H_2O `18 g mol-1`"


# -- LaTeX round trip ----------------------------------------------------

ROUND_TRIP = [
    "\\ce{H2O}",
    "\\ce{Ca^{2+}}",
    "\\ce{SO4^2-}",
    "\\ce{^{14}C}",
    "\\ce{2 H2O}",
    "\\ce{H2O(l)}",
    "\\ce{Ca(OH)2}",
    "\\ce{CuSO4.5H2O}",
    "\\ce{A-B}",
    "\\ce{A~>B}",
    "\\ce{A>-B}",
    "\\ce{A-<B}",
    "\\ce{A~~B}",
    "\\ce{A\\equiv{}B}",
    "\\ce{2H2 + O2 -> 2H2O}",
    "\\ce{A ->[cat: Pd][water] B}",
    "\\ce{Fe^{3+} + 3OH^- -> Fe(OH)3(s)}",
]


@pytest.mark.parametrize("source", ROUND_TRIP)
def test_round_trips_through_latex_and_reimport(source):
    model = parse_mhchem(source)
    latex = render_latex(model)
    assert latex.startswith("\\ce{")
    reimported = parse_mhchem(latex)
    assert render(reimported) == render(model)


# -- rejections ----------------------------------------------------------

REJECTIONS = [
    ("", "mhchem: input is empty at character 1"),
    ("H2O", "expected \\ce{...} or \\pu{...} at character 1"),
    ("\\bond{-}", "expected \\ce{...} or \\pu{...} at character 1"),
    ("\\ce{H2O", "unterminated macro group at character 1"),
    ("\\ce{}", "expected a chemical formula at character 5"),
    ("\\ce{\\frac{A}{B}}", "unsupported command \\frac at character 5"),
    ("\\ce{H2O2%}", 'unsupported construct "%" at character 9'),
    ("\\ce{[Fe(CN)6]^4-}", "charge on a group is unsupported at character 14"),
    ("\\ce{A ->}", "missing product after arrow at character 9"),
    ("\\ce{A ->[unterminated B}",
     "unterminated arrow conditions at character 9"),
    ("\\ce{A ->[\\frac{x}{y}] B}",
     "command in arrow conditions is unsupported at character 10"),
    ("\\ce{\\bond{xyz}}", "unsupported \\bond{xyz} at character 5"),
    ("\\ce{H_{x}}", 'unsupported subscript "x" at character 6'),
    ("\\ce{A^2}", 'unsupported superscript "2" at character 6'),
    ("\\ce{^14}", "isotope prefix without a following element at character 5"),
    ("\\ce{H2O} extra",
     "expected \\ce{...} or \\pu{...} at character 10"),
    ("\\pu{}", "empty \\pu{} at character 1"),
]


@pytest.mark.parametrize("source,fragment", REJECTIONS)
def test_rejects_with_positioned_error(source, fragment):
    with pytest.raises(ParseError) as info:
        parse_mhchem(source)
    assert fragment in str(info.value)


# -- CLI -----------------------------------------------------------------

def test_cli_converts_mhchem_to_asciichem_text_with_from_mhchem():
    code, out, err = invoke("convert", "-i", "\\ce{2H2 + O2 -> 2H2O}",
                            "--from", "mhchem", "-t", "text")
    assert code == 0, err
    assert out.strip() == "2H_2 + O_2 -> 2H_2O"


def test_cli_renders_mhchem_to_latex_with_t_latex():
    code, out, err = invoke("convert", "-i", "\\ce{Ca^{2+}}",
                            "--from", "mhchem", "-t", "latex")
    assert code == 0, err
    assert out.strip() == "\\ce{Ca^{2+}}"


def test_cli_exits_1_with_positioned_mhchem_error():
    code, _, err = invoke("convert", "-i", "\\ce{\\frac{A}{B}}",
                          "--from", "mhchem")
    assert code == 1
    assert err.startswith("Parse error: mhchem: ")


def test_translate_mhchem_returns_canonical_text():
    assert translate_mhchem("\\ce{H2O}") == "H_2O"
