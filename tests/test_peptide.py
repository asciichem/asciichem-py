"""Peptides (grammar v0.14.0, asciichem-ruby#353): parsing, residue
and modification validation, canonical Text round-trip, wire contract,
renderers, CML round-trip, linter, and identity posture - the Python
mirror of the reference gem's peptide_spec."""
import json
import xml.etree.ElementTree as ET

import pytest

from asciichem import ParseError, parse_text
from asciichem import cml, html, latex, linter, mathml, svg
from asciichem.inchi import identity_for
from asciichem.model import (AsciiChemError, Formula, Peptide,
                             PeptideResidue)
from asciichem.text import render
from asciichem.wire import from_model_json, to_model_json


def peptide(source):
    return parse_text(source).nodes[0]


# -- parsing ---------------------------------------------------------------

def test_parses_a_peptide_sequence_with_name_direction_and_caps():
    node = peptide("peptide[glucagon](direction=N->C,N=H,C=OH){His-Ser-Gln-Gly}")
    assert isinstance(node, Peptide)
    assert node.name == "glucagon"
    assert node.direction == "N->C"
    assert node.n_cap == "H"
    assert node.c_cap == "OH"
    assert [residue.code for residue in node.residues] == ["His", "Ser", "Gln", "Gly"]
    assert [residue.modification for residue in node.residues] == [None] * 4


def test_defaults_direction_to_n_to_c():
    node = peptide("peptide{His-Ser}")
    assert node.direction == "N->C"
    assert node.name is None
    assert node.n_cap is None
    assert node.c_cap is None


def test_accepts_direction_c_to_n_and_keeps_residue_order_authored():
    node = peptide("peptide(direction=C->N){Ala-Gly}")
    assert node.direction == "C->N"
    assert [residue.code for residue in node.residues] == ["Ala", "Gly"]
    assert [residue.code for residue in node.n_to_c_residues()] == ["Gly", "Ala"]


def test_parses_d_residues_as_prefix_modifications():
    node = peptide("peptide[d-Ala-d-Ala](direction=N->C){D-Ala-D-Ala}")
    assert [residue.code for residue in node.residues] == ["Ala", "Ala"]
    assert [residue.modification for residue in node.residues] == ["D", "D"]
    assert node.residues[0] == PeptideResidue(code="Ala", modification="D")


def test_parses_n_terminal_acetylation_and_c_terminal_amidation():
    node = peptide("peptide(direction=N->C){Ac-Ala-Gly-Ala-NH2}")
    assert [residue.code for residue in node.residues] == ["Ala", "Gly", "Ala"]
    assert [residue.modification for residue in node.residues] == ["Ac", None, "NH2"]


def test_parses_every_supported_prefix_and_suffix_modification():
    src = ("peptide(direction=N->C){D-Ala-L-Ala-Ac-Ala-Boc-Ala-Fmoc-Ala-"
           "Ala-OH-Ala-NH2}")
    node = peptide(src)
    assert [residue.modification for residue in node.residues] == [
        "D", "L", "Ac", "Boc", "Fmoc", "OH", "NH2"]
    assert all(residue.code == "Ala" for residue in node.residues)


def test_accepts_the_20_standard_residues_plus_sec_and_pyl():
    codes = ["Ala", "Arg", "Asn", "Asp", "Cys", "Gln", "Glu", "Gly", "His",
             "Ile", "Leu", "Lys", "Met", "Phe", "Pro", "Ser", "Thr", "Trp",
             "Tyr", "Val", "Sec", "Pyl"]
    node = peptide("peptide(direction=N->C){" + "-".join(codes) + "}")
    assert [residue.code for residue in node.residues] == codes


def test_normalises_whitespace_around_separators():
    node = peptide("peptide(direction=N->C){ His - Ser - Gln }")
    assert [residue.code for residue in node.residues] == ["His", "Ser", "Gln"]


def test_accepts_one_letter_residue_codes_and_maps_them_to_three_letter_codes():
    node = peptide("peptide(direction=N->C){H-S-Q-G}")
    assert [residue.code for residue in node.residues] == \
        ["His", "Ser", "Gln", "Gly"]
    assert [residue.modification for residue in node.residues] == \
        [None, None, None, None]


def test_maps_all_22_one_letter_codes_including_sec_and_pyl():
    source = "peptide{A-R-N-D-C-Q-E-G-H-I-L-K-M-F-P-S-T-W-Y-V-U-O}"
    expected = ["Ala", "Arg", "Asn", "Asp", "Cys", "Gln", "Glu", "Gly",
                "His", "Ile", "Leu", "Lys", "Met", "Phe", "Pro", "Ser",
                "Thr", "Trp", "Tyr", "Val", "Sec", "Pyl"]
    node = peptide(source)
    assert [residue.code for residue in node.residues] == expected


def test_supports_prefix_and_suffix_modifiers_on_one_letter_residues():
    node = peptide("peptide(direction=N->C){D-Ala-Ac-G-S-NH2-A-U}")
    assert [residue.code for residue in node.residues] == \
        ["Ala", "Gly", "Ser", "Ala", "Sec"]
    assert [residue.modification for residue in node.residues] == \
        ["D", "Ac", "NH2", None, None]


def test_resolves_d_and_l_as_residues_before_one_letter_tokens():
    node = peptide("peptide(direction=N->C){D-Ala-G}")
    assert [(residue.code, residue.modification)
            for residue in node.residues] == [("Ala", "D"), ("Gly", None)]

    node = peptide("peptide(direction=N->C){D-A-G}")
    assert [residue.code for residue in node.residues] == ["Asp", "Ala", "Gly"]

    node = peptide("peptide(direction=N->C){A-D}")
    assert [residue.code for residue in node.residues] == ["Ala", "Asp"]

    node = peptide("peptide(direction=N->C){L}")
    assert [residue.code for residue in node.residues] == ["Leu"]


def test_canonicalises_one_letter_residue_input_to_three_letter_text():
    assert render(parse_text("peptide{A-G}")) == "peptide(direction=N->C){Ala-Gly}"


# -- validation -------------------------------------------------------------

def test_rejects_an_unknown_residue_token_naming_the_token():
    with pytest.raises(ParseError, match='unknown peptide residue "Xyz"'):
        parse_text("peptide(direction=N->C){His-Xyz-Gln}")
    with pytest.raises(ParseError,
                       match=r'unknown peptide residue "B".*one-letter code'):
        parse_text("peptide(direction=N->C){A-B-G}")


def test_rejects_lowercase_residue_codes():
    with pytest.raises(ParseError, match='unknown peptide residue "his"'):
        parse_text("peptide(direction=N->C){his}")


def test_rejects_an_unknown_direction():
    with pytest.raises(ParseError, match='peptide direction "5->3" is not supported'):
        parse_text("peptide(direction=5->3){Ala}")


def test_rejects_an_unknown_parameter_key():
    with pytest.raises(ParseError, match='peptide parameter "foo" is not supported'):
        parse_text("peptide(direction=N->C,foo=bar){Ala}")


def test_rejects_a_missing_body():
    with pytest.raises(ParseError, match="peptide body is required"):
        parse_text("peptide(direction=N->C)")


def test_rejects_an_empty_body():
    with pytest.raises(ParseError, match="peptide body is required"):
        parse_text("peptide(direction=N->C){}")


def test_rejects_empty_residue_tokens():
    with pytest.raises(ParseError, match="empty residue token"):
        parse_text("peptide(direction=N->C){Ala--Gly}")
    with pytest.raises(ParseError, match="empty residue token"):
        parse_text("peptide(direction=N->C){Ala-}")


def test_rejects_a_suffix_modifier_with_no_preceding_residue():
    with pytest.raises(ParseError,
                       match='suffix modifier "NH2" has no preceding residue'):
        parse_text("peptide(direction=N->C){NH2-Ala}")


def test_rejects_a_prefix_modifier_with_no_residue():
    with pytest.raises(ParseError, match='modifier "Ac" has no residue'):
        parse_text("peptide(direction=N->C){Ala-Ac}")


def test_rejects_stacking_two_prefix_modifiers_on_one_residue():
    with pytest.raises(ParseError,
                       match='modifier "D" has no residue before "Ac"'):
        parse_text("peptide(direction=N->C){D-Ac-Ala}")


def test_rejects_combining_a_prefix_and_a_suffix_on_one_residue():
    with pytest.raises(ParseError,
                       match='already carries modification "D".*"NH2"'):
        parse_text("peptide(direction=N->C){D-Ala-NH2}")


# -- canonical Text round-trip -----------------------------------------------

@pytest.mark.parametrize("source", [
    "peptide[glucagon](direction=N->C){His-Ser-Gln-Gly}",
    "peptide[d-Ala-d-Ala](direction=N->C,N=H,C=OH){D-Ala-D-Ala}",
    "peptide(direction=N->C){Ac-Ala-Gly-Ala-NH2}",
    "peptide(direction=C->N){Ala-Gly}",
    "peptide[P](direction=N->C,N=Ac,C=NH2){L-Ala-Boc-Gly-Ala-OH}",
])
def test_round_trips_canonical_source(source):
    assert render(parse_text(source)) == source


def test_normalises_authored_parameter_order_to_direction_n_c():
    assert render(parse_text("peptide(C=OH,N=H,direction=N->C){Ala}")) \
        == "peptide(direction=N->C,N=H,C=OH){Ala}"


def test_normalises_whitespace_in_the_sequence():
    assert render(parse_text("peptide(direction=N->C){ His - Ser }")) \
        == "peptide(direction=N->C){His-Ser}"


# -- model and wire contract -------------------------------------------------

def test_exposes_children_as_empty_and_labels_diagnostics_by_name():
    node = peptide("peptide[glucagon](direction=N->C){His-Ser}")
    assert node.children() == []
    assert node.diagnostic_label() == "Peptide(glucagon)"
    assert peptide("peptide{Ala}").diagnostic_label() == "Peptide(unnamed)"


def test_emits_the_v1_peptide_wire_shape():
    node = json.loads(to_model_json(parse_text(
        "peptide[glucagon](direction=N->C,N=H,C=OH){D-Ala-Gly-NH2}")))["nodes"][0]
    assert node["type"] == "peptide"
    assert node["name"] == "glucagon"
    assert node["direction"] == "N->C"
    assert node["N"] == "H"
    assert node["C"] == "OH"
    assert node["residues"] == [
        {"code": "Ala", "modification": "D"},
        {"code": "Gly", "modification": "NH2"},
    ]


def test_omits_absent_optional_fields():
    node = json.loads(to_model_json(parse_text("peptide{His-Ser}")))["nodes"][0]
    assert set(node.keys()) == {"type", "direction", "residues"}
    assert node["residues"] == [{"code": "His"}, {"code": "Ser"}]


@pytest.mark.parametrize("source", [
    "peptide[glucagon](direction=N->C){His-Ser-Gln-Gly}",
    "peptide[d-Ala-d-Ala](direction=N->C,N=H,C=OH){D-Ala-D-Ala}",
    "peptide(direction=C->N){Ac-Ala-Gly-NH2}",
])
def test_round_trips_losslessly_through_model_json(source):
    restored = from_model_json(to_model_json(parse_text(source)))
    assert render(restored) == source
    assert restored == parse_text(source)


def test_residue_label_renders_prefix_and_suffix_modifiers():
    assert Peptide.residue_label(PeptideResidue("Ala")) == "Ala"
    assert Peptide.residue_label(PeptideResidue("Ala", "D")) == "D-Ala"
    assert Peptide.residue_label(PeptideResidue("Ala", "NH2")) == "Ala-NH2"
    assert Peptide.residue_label(PeptideResidue("Ala", "OH")) == "Ala-OH"


# -- renderers ---------------------------------------------------------------

SOURCE = "peptide[glucagon](direction=N->C,N=H,C=OH){D-Ala-Gly-NH2}"


def test_renders_mathml_sequence_typography_with_caps_and_modifications():
    out = mathml.render_mathml(parse_text(SOURCE))
    ET.fromstring(out)
    assert '<mi mathvariant="normal">peptide</mi>' in out
    assert "<mtext>glucagon</mtext>" in out
    assert "<mtext>H</mtext>" in out
    assert "<mtext>D-Ala</mtext>" in out
    assert "<mtext>Gly-NH2</mtext>" in out
    assert "<mtext>OH</mtext>" in out


def test_typesets_residues_in_n_to_c_order_even_when_spelled_c_to_n():
    out = mathml.render_mathml(parse_text("peptide(direction=C->N){Ala-Gly}"))
    assert out.index("Gly") < out.index("Ala")


def test_renders_html_sequence_typography_with_caps():
    out = html.render_html(parse_text(SOURCE))
    assert 'class="asciichem-peptide"' in out
    assert "H-D-Ala-Gly-NH2-OH" in out


def test_renders_latex_sequence_typography_with_caps():
    out = latex.render_latex(parse_text(SOURCE))
    assert "\\text{peptide}" in out
    assert "[glucagon]" in out
    assert "H-D-Ala-Gly-NH2-OH" in out


def test_renders_linear_svg_sequence_letter_rows():
    out = svg.render_svg(parse_text(SOURCE))
    assert "<svg" in out
    assert "H-D-Ala-Gly-NH2-OH" in out


def test_renders_structural_svg_via_the_linear_fallback():
    out = svg.render_structural_svg(parse_text(SOURCE))
    assert "<svg" in out
    assert "H-D-Ala-Gly-NH2-OH" in out


def test_renders_jats_without_raising():
    from asciichem import render_jats
    ET.fromstring(render_jats(parse_text(SOURCE)))


# -- CML round-trip -----------------------------------------------------------

@pytest.mark.parametrize("source", [
    "peptide[glucagon](direction=N->C){His-Ser-Gln-Gly}",
    "peptide[d-Ala-d-Ala](direction=N->C,N=H,C=OH){D-Ala-D-Ala}",
    "peptide(direction=C->N){Ac-Ala-Gly-NH2}",
])
def test_round_trips_via_the_aci_extension_channel(source):
    assert render(cml.parse_cml(cml.to_cml(parse_text(source)))) == source


def test_rides_the_aci_peptide_channel():
    xml = cml.to_cml(parse_text("peptide(direction=N->C){Ala}"))
    assert "<aci:peptide" in xml


# -- linter -------------------------------------------------------------------

def test_passes_a_well_formed_peptide():
    diagnostics = linter.run(parse_text("peptide(direction=N->C){D-Ala-Gly-NH2}"))
    assert [d for d in diagnostics if d.severity == "error"] == []


def test_reports_an_unknown_residue_code_on_a_directly_constructed_model():
    node = Peptide(name="bad", direction="N->C",
                   residues=[PeptideResidue(code="Xyz")])
    diagnostics = linter.run(Formula(nodes=[node]))
    assert any(d.severity == "error" and
               'peptide bad has unknown residue code "Xyz"' in d.message
               and d.label == "Peptide(bad)"
               for d in diagnostics)


def test_does_not_crash_other_checks_on_a_peptide_node():
    linter.run(parse_text("peptide(direction=N->C){Ala-Gly}"))


# -- identity posture ----------------------------------------------------------

def test_returns_a_sequence_level_identity_with_the_canonical_helm():
    node = peptide("peptide(direction=N->C){Ala-Gly}")
    identity = identity_for(node)
    assert identity.sequence_sha256 == \
        "52fd2646260d209599bc94ac74603595599a3ce08b3a925f7a3efc190a3ea7ed"
    assert identity.helm == "PEPTIDE1{A.G}$$$$V2.0"
    assert identity.inchi is None
    assert identity.inchikey is None


def test_engine_identity_still_rejects_a_biologic_node_by_name():
    from asciichem.inchi import RdkitEngine

    node = peptide("peptide(direction=N->C){Ala-Gly}")
    with pytest.raises(AsciiChemError, match="not InChI-able: peptide"):
        RdkitEngine().identity(node)
