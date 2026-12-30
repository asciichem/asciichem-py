"""Typographic Unicode text (`to_unicode`) and notebook rich display
(`_repr_mimebundle_` / `_repr_html_` / `_repr_svg_` / `asciichem.display`)."""
import pytest

from asciichem import ParseError, display, parse_text, to_unicode
from asciichem.display import render_for_display

TO_UNICODE_CASES = [
    ("H_2O", "H₂O"),
    ("H_2SO_4", "H₂SO₄"),
    ("Ca^2+", "Ca²⁺"),
    ("SO_4^2-", "SO₄²⁻"),
    ("^14C", "¹⁴C"),
    ("2H_2 + O_2 -> 2H_2O", "2H₂ + O₂ → 2H₂O"),
    ("^14C_6H_12O_6 + 6O_2 -> 6CO_2 + 6H_2O",
     "¹⁴C₆H₁₂O₆ + 6O₂ → 6CO₂ + 6H₂O"),
    ("N_2 + 3H_2 <=>[Fe][400C] 2NH_3", "N₂ + 3H₂ ⇌[Fe][400C] 2NH₃"),
    ("A <- B", "A ← B"),
    ("A <-> B", "A ↔ B"),
    ("A <=>+ B", "A ⇌⁺ B"),
    ("A <=>- B", "A ⇌⁻ B"),
    ("A ->[t] B", "A →[t] B"),
    ("A -> B -> C", "A → B → C"),
    ("H-O-H", "H−O−H"),
    ("H_2C=CH_2", "H₂C=CH₂"),
    ("HC#CH", "HC≡CH"),
    ("(R)-CH_3", "(R)-CH₃"),
    ("Ca(OH)_2", "Ca(OH)₂"),
    ("AgCl v", "AgCl ↓"),
    ("AgCl ^", "AgCl ↑"),
    ("NaCl(aq)", "NaCl(aq)"),
    ("1s^2 2s^2 2p^6", "1s² 2s² 2p⁶"),
    ("Fe^(III)", "Fe(III)"),
    (":O", ":O"),
    ("Cl.", "Cl·"),
    ("CuSO4 . 5H2O", "CuSO4 · 5H₂O"),
]


@pytest.mark.parametrize("source,expected", TO_UNICODE_CASES)
def test_to_unicode_translates_constructs(source, expected):
    assert to_unicode(source) == expected


def test_to_unicode_accepts_a_model_node():
    formula = parse_text("H_2O")
    assert to_unicode(formula) == "H₂O"
    assert to_unicode(formula.nodes[0]) == "H₂O"


def test_to_unicode_propagates_parse_errors():
    with pytest.raises(ParseError):
        to_unicode("Ca(OH_2")


def test_to_unicode_is_a_view_not_the_round_trip_contract():
    # Canonical text and the Unicode view are distinct surfaces.
    formula = parse_text("H_2O")
    assert formula.nodes[0].nodes[0].subscript == "2"
    assert to_unicode(formula) == "H₂O"


def test_formula_rich_display_mimebundle():
    formula = parse_text("H_2O")
    bundle = formula._repr_mimebundle_()
    assert set(bundle) >= {"text/plain", "text/html", "image/svg+xml"}
    assert bundle["text/plain"] == "H_2O"
    assert isinstance(bundle["text/html"], str)
    assert bundle["text/html"].startswith('<span class="asciichem">')
    assert "<svg" in bundle["image/svg+xml"]


def test_rich_display_respects_include_and_exclude():
    formula = parse_text("H_2O")
    only = formula._repr_mimebundle_(include=["text/plain"])
    assert list(only) == ["text/plain"]
    without_svg = formula._repr_mimebundle_(exclude=["image/svg+xml"])
    assert "image/svg+xml" not in without_svg
    assert "text/html" in without_svg


def test_repr_html_and_repr_svg():
    formula = parse_text("H_2O")
    assert formula._repr_html_().startswith('<span class="asciichem">')
    assert formula._repr_svg_().startswith("<svg")


def test_model_nodes_carry_the_display_methods():
    molecule = parse_text("CH_3-CH_2-OH").nodes[0]
    bundle = molecule._repr_mimebundle_()
    assert bundle["text/plain"] == "CH_3-CH_2-OH"
    assert "<sub>3</sub>" in bundle["text/html"]
    assert "<svg" in bundle["image/svg+xml"]


@pytest.mark.parametrize(
    "format,needle",
    [
        ("svg", "<svg"),
        ("structural-svg", "<svg"),
        ("mathml", "<math"),
        ("html", "<sub>2</sub>"),
        ("text", "H_2O"),
    ],
)
def test_display_formats(format, needle):
    handle = display("H_2O", format=format)
    assert needle in handle._repr_html_()
    assert repr(handle) == "H_2O"


def test_display_text_uses_pre():
    handle = display("H_2O", format="text")
    assert handle._repr_html_() == "<pre>H_2O</pre>"


def test_display_mimebundle():
    handle = display("H_2O")
    bundle = handle._repr_mimebundle_()
    assert bundle["text/plain"] == "H_2O"
    assert "<svg" in bundle["text/html"]
    assert "<svg" in bundle["image/svg+xml"]
    assert handle._repr_svg_().startswith("<svg")
    # non-svg formats have no _repr_svg_
    assert display("H_2O", format="mathml")._repr_svg_() is None


def test_display_accepts_a_model_node():
    formula = parse_text("H_2O")
    assert display(formula)._repr_html_() == display("H_2O")._repr_html_()


def test_display_rejects_unknown_format():
    with pytest.raises(ValueError):
        display("H_2O", format="nope")


def test_render_for_display_unknown_format():
    with pytest.raises(ValueError):
        render_for_display("H_2O", "nope")
