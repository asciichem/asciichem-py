"""Nucleic acids (grammar v0.14.0, asciichem-ruby#353): parsing, kind
inference, alphabet validation, canonical Text round-trip, wire
contract, renderers, CML round-trip, linter, and identity posture -
the Python mirror of the reference gem's nucleic_acid_spec."""
import json
import xml.etree.ElementTree as ET

import pytest

from asciichem import ParseError, parse_text
from asciichem import cml, html, latex, linter, mathml, svg
from asciichem.inchi import identity_for
from asciichem.model import (AsciiChemError, Formula, NucleicAcid,
                             NucleicBase)
from asciichem.text import render
from asciichem.wire import from_model_json, to_model_json


def nucleic(source):
    return parse_text(source).nodes[0]


# -- parsing ---------------------------------------------------------------

def test_parses_a_dna_sequence_with_name_direction_and_caps():
    node = nucleic("nucleic[DNA](direction=5->3){A-G-C-T}")
    assert isinstance(node, NucleicAcid)
    assert node.name == "DNA"
    assert node.kind == "DNA"
    assert node.direction == "5->3"
    assert [base.code for base in node.bases] == ["A", "G", "C", "T"]
    assert [base.modification for base in node.bases] == [None] * 4


def test_defaults_direction_to_5_to_3():
    node = nucleic("nucleic{A-G-C-T}")
    assert node.direction == "5->3"
    assert node.name is None
    assert node.n_cap is None
    assert node.c_cap is None
    assert node.kind == "DNA"


def test_parses_an_rna_sequence_with_caps():
    node = nucleic("nucleic[RNA](direction=5->3,N=OH,C=OH){A-U-G-C}")
    assert node.kind == "RNA"
    assert node.n_cap == "OH"
    assert node.c_cap == "OH"


def test_parses_base_modifications_and_keeps_the_authored_modifier():
    node = nucleic("nucleic[siRNA](direction=5->3){A-U-G-C(m6A)-A}")
    assert node.kind == "RNA"
    assert [base.code for base in node.bases] == ["A", "U", "G", "C", "A"]
    assert node.bases[3].modification == "m6A"
    assert node.bases[3] == NucleicBase(code="C", modification="m6A")


def test_trims_whitespace_inside_a_modification():
    node = nucleic("nucleic(direction=5->3){A-C( m6A )-G}")
    assert node.bases[1].modification == "m6A"


def test_accepts_direction_3_to_5_and_keeps_base_order_authored():
    node = nucleic("nucleic(direction=3->5){A-U-G}")
    assert node.direction == "3->5"
    assert [base.code for base in node.bases] == ["A", "U", "G"]
    assert [base.code for base in node.five_to_three_bases()] == ["G", "U", "A"]


def test_normalises_whitespace_around_separators():
    node = nucleic("nucleic(direction=5->3){ A - G - C - T }")
    assert [base.code for base in node.bases] == ["A", "G", "C", "T"]


# -- kind inference ----------------------------------------------------------

def test_infers_rna_from_a_name_containing_rna_case_insensitively():
    assert nucleic("nucleic[siRNA](direction=5->3){A-U-G}").kind == "RNA"
    assert nucleic("nucleic[mRNA]{A-G-C}").kind == "RNA"
    assert nucleic("nucleic[rna]{A-G-C}").kind == "RNA"


def test_infers_dna_from_a_name_containing_dna_case_insensitively():
    assert nucleic("nucleic[DNA](direction=5->3){A-G-C}").kind == "DNA"
    assert nucleic("nucleic[antisense-DNA]{A-G-C}").kind == "DNA"
    assert nucleic("nucleic[dna]{A-G-C}").kind == "DNA"


def test_infers_dna_from_a_t_base_and_rna_from_a_u_base():
    assert nucleic("nucleic{A-G-C-T}").kind == "DNA"
    assert nucleic("nucleic{A-G-C-U}").kind == "RNA"


def test_defaults_to_dna_when_bases_are_ambiguous():
    assert nucleic("nucleic{A-G-C}").kind == "DNA"


def test_lets_the_name_override_base_inference():
    assert nucleic("nucleic[RNA]{A-G-C}").kind == "RNA"
    assert nucleic("nucleic[DNA]{A-G-C}").kind == "DNA"


# -- validation ---------------------------------------------------------------

def test_rejects_t_in_an_rna_sequence_as_a_mixed_alphabet():
    with pytest.raises(ParseError,
                       match="mixed alphabets.*RNA accepts A, C, G, U"):
        parse_text("nucleic[RNA](direction=5->3){A-U-G-T}")


def test_rejects_u_in_a_dna_sequence_as_a_mixed_alphabet():
    with pytest.raises(ParseError,
                       match="mixed alphabets.*DNA accepts A, C, G, T"):
        parse_text("nucleic[DNA](direction=5->3){A-G-C-U}")


def test_rejects_mixed_t_and_u_in_an_unnamed_sequence():
    with pytest.raises(ParseError, match="mixed alphabets"):
        parse_text("nucleic{A-G-C-T-U}")


def test_rejects_an_unknown_base_token():
    with pytest.raises(ParseError,
                       match='invalid nucleic acid base token "X"'):
        parse_text("nucleic(direction=5->3){A-X-G}")


def test_rejects_lowercase_bases():
    with pytest.raises(ParseError,
                       match='invalid nucleic acid base token "a"'):
        parse_text("nucleic(direction=5->3){a-g-c-t}")


def test_rejects_an_empty_modification():
    with pytest.raises(ParseError,
                       match=r'invalid nucleic acid base token "C\(\)"'):
        parse_text("nucleic(direction=5->3){A-C()-G}")


def test_rejects_an_unknown_direction():
    with pytest.raises(ParseError,
                       match='nucleic direction "N->C" is not supported'):
        parse_text("nucleic(direction=N->C){A-G-C-T}")


def test_rejects_an_unknown_parameter_key():
    with pytest.raises(ParseError,
                       match='nucleic parameter "foo" is not supported'):
        parse_text("nucleic(direction=5->3,foo=bar){A-G-C-T}")


def test_rejects_a_missing_body():
    with pytest.raises(ParseError, match="nucleic body is required"):
        parse_text("nucleic[DNA](direction=5->3)")


def test_rejects_an_empty_body():
    with pytest.raises(ParseError, match="nucleic body is required"):
        parse_text("nucleic[DNA](direction=5->3){}")


def test_rejects_empty_base_tokens():
    with pytest.raises(ParseError, match="empty base token"):
        parse_text("nucleic(direction=5->3){A--G}")
    with pytest.raises(ParseError, match="empty base token"):
        parse_text("nucleic(direction=5->3){A-G-}")


# -- canonical Text round-trip -----------------------------------------------

@pytest.mark.parametrize("source", [
    "nucleic[DNA](direction=5->3){A-G-C-T}",
    "nucleic[RNA](direction=5->3,N=OH,C=OH){A-U-G-C}",
    "nucleic[siRNA](direction=5->3){A-U-G-C(m6A)-A}",
    "nucleic(direction=3->5){A-U-G}",
])
def test_round_trips_canonical_source(source):
    assert render(parse_text(source)) == source


def test_always_emits_the_direction_parameter():
    assert render(parse_text("nucleic{A-G-C-T}")) \
        == "nucleic(direction=5->3){A-G-C-T}"


def test_normalises_authored_parameter_order_to_direction_n_c():
    assert render(parse_text("nucleic(C=OH,N=OH,direction=5->3){A-U}")) \
        == "nucleic(direction=5->3,N=OH,C=OH){A-U}"


def test_normalises_whitespace_in_the_sequence_and_modification():
    assert render(parse_text("nucleic(direction=5->3){ A - C( m6A ) }")) \
        == "nucleic(direction=5->3){A-C(m6A)}"


# -- model and wire contract -------------------------------------------------

def test_exposes_children_as_empty_and_labels_diagnostics_by_name():
    node = nucleic("nucleic[DNA](direction=5->3){A-G-C-T}")
    assert node.children() == []
    assert node.diagnostic_label() == "NucleicAcid(DNA)"
    assert nucleic("nucleic{A-G}").diagnostic_label() == "NucleicAcid(unnamed)"


def test_emits_the_v1_nucleic_acid_wire_shape():
    node = json.loads(to_model_json(parse_text(
        "nucleic[siRNA](direction=3->5,N=OH,C=OH){A-U-G-C(m6A)}")))["nodes"][0]
    assert node["type"] == "nucleic-acid"
    assert node["name"] == "siRNA"
    assert node["kind"] == "RNA"
    assert node["direction"] == "3->5"
    assert node["N"] == "OH"
    assert node["C"] == "OH"
    assert node["bases"] == [
        {"code": "A"}, {"code": "U"}, {"code": "G"},
        {"code": "C", "modification": "m6A"},
    ]


def test_omits_absent_optional_fields():
    node = json.loads(to_model_json(parse_text("nucleic{A-G-C-T}")))["nodes"][0]
    assert set(node.keys()) == {"type", "kind", "direction", "bases"}
    assert node["kind"] == "DNA"


@pytest.mark.parametrize("source", [
    "nucleic[DNA](direction=5->3){A-G-C-T}",
    "nucleic[RNA](direction=5->3,N=OH,C=OH){A-U-G-C}",
    "nucleic[siRNA](direction=3->5){A-U-G-C(m6A)-A}",
])
def test_round_trips_losslessly_through_model_json(source):
    restored = from_model_json(to_model_json(parse_text(source)))
    assert render(restored) == source
    assert restored == parse_text(source)


def test_base_label_renders_the_authored_modifier():
    assert NucleicAcid.base_label(NucleicBase("A")) == "A"
    assert NucleicAcid.base_label(NucleicBase("C", "m6A")) == "C(m6A)"


def test_infer_kind_rules():
    assert NucleicAcid.infer_kind("siRNA", ["A", "G"]) == "RNA"
    assert NucleicAcid.infer_kind("antisense-DNA", ["A", "G"]) == "DNA"
    assert NucleicAcid.infer_kind(None, ["A", "T"]) == "DNA"
    assert NucleicAcid.infer_kind(None, ["A", "U"]) == "RNA"
    assert NucleicAcid.infer_kind(None, ["A", "G"]) == "DNA"


# -- renderers ---------------------------------------------------------------

SOURCE = "nucleic[siRNA](direction=5->3,N=OH,C=OH){A-U-G-C(m6A)}"


def test_renders_mathml_sequence_typography_with_caps_and_modifications():
    out = mathml.render_mathml(parse_text(SOURCE))
    ET.fromstring(out)
    assert '<mi mathvariant="normal">nucleic</mi>' in out
    assert "<mtext>siRNA</mtext>" in out
    assert "<mtext>OH</mtext>" in out
    assert "<mtext>A</mtext>" in out
    assert "<mtext>C(m6A)</mtext>" in out


def test_typesets_bases_in_5_to_3_order_even_when_spelled_3_to_5():
    out = mathml.render_mathml(parse_text("nucleic(direction=3->5){A-U-G}"))
    assert out.index("G") < out.index("A")


def test_renders_html_sequence_typography_with_caps():
    out = html.render_html(parse_text(SOURCE))
    assert 'class="asciichem-nucleic-acid"' in out
    assert "OH-A-U-G-C(m6A)-OH" in out


def test_renders_latex_sequence_typography_with_caps():
    out = latex.render_latex(parse_text(SOURCE))
    assert "\\text{nucleic}" in out
    assert "[siRNA]" in out
    assert "OH-A-U-G-\\text{C(m6A)}-OH" in out


def test_renders_linear_svg_sequence_letter_rows():
    out = svg.render_svg(parse_text(SOURCE))
    assert "<svg" in out
    assert "OH-A-U-G-C(m6A)-OH" in out


def test_renders_structural_svg_via_the_linear_fallback():
    out = svg.render_structural_svg(parse_text(SOURCE))
    assert "<svg" in out
    assert "OH-A-U-G-C(m6A)-OH" in out


def test_renders_jats_without_raising():
    from asciichem import render_jats
    ET.fromstring(render_jats(parse_text(SOURCE)))


# -- CML round-trip -----------------------------------------------------------

@pytest.mark.parametrize("source", [
    "nucleic[DNA](direction=5->3){A-G-C-T}",
    "nucleic[RNA](direction=5->3,N=OH,C=OH){A-U-G-C}",
    "nucleic[siRNA](direction=3->5){A-U-G-C(m6A)-A}",
])
def test_round_trips_via_the_aci_extension_channel(source):
    assert render(cml.parse_cml(cml.to_cml(parse_text(source)))) == source


def test_rides_the_aci_nucleic_acid_channel():
    xml = cml.to_cml(parse_text("nucleic[DNA](direction=5->3){A-G-C-T}"))
    assert "<aci:nucleic-acid" in xml


# -- linter -------------------------------------------------------------------

def test_passes_a_well_formed_nucleic_acid():
    diagnostics = linter.run(parse_text("nucleic[DNA](direction=5->3){A-G-C-T}"))
    assert [d for d in diagnostics if d.severity == "error"] == []


def test_reports_a_base_not_allowed_by_the_kind_on_a_direct_model():
    node = NucleicAcid(name="bad", kind="RNA", direction="5->3",
                       bases=[NucleicBase(code="T")])
    diagnostics = linter.run(Formula(nodes=[node]))
    assert any(d.severity == "error" and
               "nucleic-acid bad does not accept base T "
               "(mixed alphabets: RNA accepts A, C, G, U)" == d.message
               for d in diagnostics)


def test_reports_an_unknown_kind_and_invalid_base_on_a_direct_model():
    node = NucleicAcid(name="odd", kind="PNA", direction="5->3",
                       bases=[NucleicBase(code="A")])
    diagnostics = linter.run(Formula(nodes=[node]))
    assert any(d.severity == "error" and
               'nucleic-acid odd has unknown kind "PNA"' in d.message
               for d in diagnostics)


def test_reports_an_invalid_base_on_a_direct_model():
    node = NucleicAcid(name="odd", kind="DNA", direction="5->3",
                       bases=[NucleicBase(code="X")])
    diagnostics = linter.run(Formula(nodes=[node]))
    assert any(d.severity == "error" and
               'nucleic-acid odd has invalid base "X" '
               "(allowed: A, C, G, T)" == d.message
               for d in diagnostics)


def test_does_not_crash_other_checks_on_a_nucleic_acid_node():
    linter.run(parse_text("nucleic[DNA](direction=5->3){A-G-C-T}"))


# -- identity posture ----------------------------------------------------------

def test_returns_a_sequence_level_identity_with_the_canonical_helm():
    node = nucleic("nucleic[DNA](direction=5->3){A-G-C-T}")
    identity = identity_for(node)
    assert identity.sequence_sha256 == \
        "8a92727d75b48ddb09eafc7a7e8e0834f7c175367c80a5cf9ac5a95d7ef43c08"
    assert identity.helm == "DNA1{d(A)P.d(G)P.d(C)P.d(T)P}$$$$V2.0"
    assert identity.inchi is None


def test_engine_identity_still_rejects_a_biologic_node_by_name():
    from asciichem.inchi import RdkitEngine

    node = nucleic("nucleic[DNA](direction=5->3){A-G-C-T}")
    with pytest.raises(AsciiChemError, match="not InChI-able: nucleic-acid"):
        RdkitEngine().identity(node)
