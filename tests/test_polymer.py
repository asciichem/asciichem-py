"""Polymers (grammar v0.14.0, asciichem-ruby#353): parsing, parameter
and block validation, canonical Text round-trip, wire contract,
renderers, CML round-trip, linter, and identity posture - the Python
mirror of the reference gem's polymer_spec."""
import json
import xml.etree.ElementTree as ET

import pytest

from asciichem import ParseError, parse_text
from asciichem import cml, html, latex, linter, mathml, svg
from asciichem.inchi import get_engine, identity_for, set_engine
from asciichem.model import AsciiChemError, Polymer, PolymerBlock
from asciichem.text import render
from asciichem.wire import from_model_json, to_model_json, to_wire


def polymer(source):
    return parse_text(source).nodes[0]


# -- parsing ---------------------------------------------------------------

def test_parses_a_single_repeat_unit_polymer_with_params():
    node = polymer("polymer[PE](n=1000,head=H,tail=H){CH_2-CH_2}")
    assert isinstance(node, Polymer)
    assert node.name == "PE"
    assert node.params == {"n": "1000", "head": "H", "tail": "H"}
    assert list(node.params.keys()) == ["n", "head", "tail"]
    assert len(node.blocks) == 1
    block = node.blocks[0]
    assert block.name is None
    assert block.count is None
    assert block.nodes == parse_text("CH_2-CH_2").nodes


def test_parses_a_polymer_without_a_name_or_params():
    node = polymer("polymer{CH_2-CH_2}")
    assert node.name is None
    assert node.params == {}
    assert len(node.blocks) == 1


def test_keeps_authored_params_order_and_does_not_synthesize_defaults():
    node = polymer("polymer[PEG](tail=OH,n=45){CH_2-CH_2-O}")
    assert list(node.params.keys()) == ["tail", "n"]
    assert node.params == {"tail": "OH", "n": "45"}


def test_accepts_every_authorable_parameter_key():
    src = ("polymer[P](n=10,head=H,tail=OH,dispersity=1.1,tacticity=atactic,"
           "type=block,ratio=1:1){CH_2-CH_2}")
    assert polymer(src).params == {
        "n": "10", "head": "H", "tail": "OH", "dispersity": "1.1",
        "tacticity": "atactic", "type": "block", "ratio": "1:1",
    }


def test_parses_block_copolymers_split_on_the_adduct_connective_at_depth_zero():
    src = ("polymer[PS-b-PMMA](n=2){block[PS](n=100){CH_2-CH(C_6H_5)} . "
           "block[PMMA](n=200){CH_2-C(CH_3)(CO_2CH_3)}}")
    node = polymer(src)
    assert len(node.blocks) == 2
    assert [block.name for block in node.blocks] == ["PS", "PMMA"]
    assert [block.count for block in node.blocks] == ["100", "200"]
    assert node.blocks[0].nodes == parse_text("CH_2-CH(C_6H_5)").nodes


def test_parses_a_multiline_block_copolymer_body():
    src = ("polymer[PS-b-PMMA](n=2){\n  block[PS](n=100){CH_2-CH_2} . "
           "block[PMMA](n=200){CH_2-CH_3}\n}")
    node = polymer(src)
    assert [block.name for block in node.blocks] == ["PS", "PMMA"]


def test_parses_a_block_list_inside_nested_repeat_unit_braces():
    src = ("polymer[A](n=2){block[A1](n=5){(CH_2)_2} . "
           "block[A2](n=6){CH(Cl)}}")
    node = polymer(src)
    assert [block.name for block in node.blocks] == ["A1", "A2"]
    assert node.blocks[0].nodes == parse_text("(CH_2)_2").nodes


def test_parses_a_single_named_block_without_splitting():
    node = polymer("polymer[PE](n=3){block[PS](n=100){CH_2-CH_2}}")
    assert len(node.blocks) == 1
    assert node.blocks[0].name == "PS"
    assert node.blocks[0].count == "100"


def test_keeps_an_authored_block_count_for_the_linter_to_judge():
    node = polymer("polymer[PE](n=3){block[PS](n=x){CH_2-CH_2}}")
    assert node.blocks[0].count == "x"


# -- parameter and body validation ------------------------------------------

def test_rejects_an_unknown_outer_parameter_key():
    with pytest.raises(ParseError, match='polymer parameter "foo" is not supported'):
        parse_text("polymer[PE](n=10,foo=bar){CH_2-CH_2}")


def test_rejects_a_malformed_parameter_missing_equals():
    with pytest.raises(ParseError, match='polymer parameter "n" must be written as key=value'):
        parse_text("polymer[PE](n){CH_2-CH_2}")


def test_rejects_an_empty_parameter_value():
    with pytest.raises(ParseError, match='polymer parameter "head" has an empty value'):
        parse_text("polymer[PE](head=){CH_2-CH_2}")


def test_rejects_a_missing_body():
    with pytest.raises(ParseError, match="polymer body is required"):
        parse_text("polymer[PE](n=10)")


def test_rejects_an_empty_body():
    with pytest.raises(ParseError, match="polymer body is required"):
        parse_text("polymer[PE](n=10){}")


def test_rejects_an_invalid_repeat_unit_fragment():
    with pytest.raises(ParseError):
        parse_text("polymer[PE](n=10){H_(}")


def test_rejects_a_malformed_block():
    with pytest.raises(ParseError, match="malformed polymer block"):
        parse_text("polymer[PE](n=2){blockX{CH_2}}")


def test_rejects_an_unknown_block_parameter_key():
    with pytest.raises(ParseError, match='polymer block parameter "m" is not supported'):
        parse_text("polymer[PE](n=2){block[PS](m=1){CH_2}}")


def test_rejects_an_empty_block_in_the_block_list():
    with pytest.raises(ParseError, match="empty block"):
        parse_text("polymer[PE](n=2){block[PS](n=1){CH_2} .  . block[PT](n=1){CH_3}}")


def test_rejects_a_malformed_block_body():
    with pytest.raises(ParseError):
        parse_text("polymer[PE](n=2){block[PS](n=1){H_(}}")


# -- canonical Text round-trip -----------------------------------------------

@pytest.mark.parametrize("source", [
    "polymer[PE](n=1000,head=H,tail=H){CH_2-CH_2}",
    "polymer[PEG](n=45,head=CH_3,tail=OH){CH_2-CH_2-O}",
    "polymer[PVC](n=800){CH_2-CH(Cl)}",
    "polymer[PS-b-PMMA](n=2){block[PS](n=100){CH_2-CH(C_6H_5)} . "
    "block[PMMA](n=200){CH_2-C(CH_3)(CO_2CH_3)}}",
    "polymer[PE](n=3){block[PS](n=100){CH_2-CH_2}}",
    "polymer[PE]{CH_2-CH_2}",
])
def test_round_trips_canonical_source(source):
    assert render(parse_text(source)) == source


def test_emits_params_in_canonical_order_regardless_of_authored_order():
    assert render(parse_text("polymer[PEG](tail=OH,n=45,head=CH_3){CH_2-CH_2-O}")) \
        == "polymer[PEG](n=45,head=CH_3,tail=OH){CH_2-CH_2-O}"


def test_omits_name_and_params_when_absent():
    assert render(parse_text("polymer[PE]{CH_2-CH_2}")) == "polymer[PE]{CH_2-CH_2}"
    assert render(parse_text("polymer(n=5){CH_2-CH_2}")) == "polymer(n=5){CH_2-CH_2}"
    assert render(parse_text("polymer{CH_2-CH_2}")) == "polymer{CH_2-CH_2}"


def test_normalises_body_whitespace():
    assert render(parse_text("polymer[PE](n=10){ CH_2-CH_2 }")) \
        == "polymer[PE](n=10){CH_2-CH_2}"


def test_a_standalone_block_node_renders_its_block_form():
    block = polymer("polymer[PS-b-PMMA](n=2){block[PS](n=100){CH_2-CH_2} . "
                    "block[PMMA](n=200){CH_2-CH_3}}").blocks[0]
    assert render(block) == "block[PS](n=100){CH_2-CH_2}"
    bare = PolymerBlock(nodes=parse_text("CH_2").nodes)
    assert render(bare) == "block{CH_2}"


# -- model and wire contract -------------------------------------------------

def test_exposes_children_as_empty_so_linters_skip_repeat_units():
    node = polymer("polymer[PE](n=10){CH_2-CH_2}")
    assert node.children() == []
    assert node.blocks[0].children() == []


def test_labels_diagnostics_with_the_polymer_name():
    assert polymer("polymer[PE](n=10){CH_2-CH_2}").diagnostic_label() == "Polymer(PE)"
    assert polymer("polymer(n=10){CH_2-CH_2}").diagnostic_label() == "Polymer(unnamed)"
    block = polymer("polymer[PE](n=10){block[PS]{CH_2}}").blocks[0]
    assert block.diagnostic_label() == "PolymerBlock(PS)"


def test_emits_the_v1_polymer_wire_shape():
    json_node = json.loads(to_model_json(
        parse_text("polymer[PE](n=1000,head=H,tail=H){CH_2-CH_2}"))
    )["nodes"][0]
    assert json_node["type"] == "polymer"
    assert json_node["name"] == "PE"
    assert json_node["params"] == {"n": "1000", "head": "H", "tail": "H"}
    assert len(json_node["blocks"]) == 1
    assert "name" not in json_node["blocks"][0]
    assert "count" not in json_node["blocks"][0]
    assert json_node["blocks"][0]["nodes"][0]["type"] == "molecule"


def test_omits_params_when_none_are_authored():
    node = json.loads(to_model_json(parse_text("polymer{CH_2-CH_2}")))["nodes"][0]
    assert "params" not in node
    assert "name" not in node


def test_emits_block_names_and_counts():
    node = json.loads(to_model_json(parse_text(
        "polymer[PS-b-PMMA](n=2){block[PS](n=100){CH_2-CH_2} . "
        "block[PMMA](n=200){CH_2-CH_3}}")))["nodes"][0]
    blocks = node["blocks"]
    assert [(block["name"], block["count"]) for block in blocks] == [
        ("PS", "100"), ("PMMA", "200")]


@pytest.mark.parametrize("source", [
    "polymer[PE](n=1000,head=H,tail=H){CH_2-CH_2}",
    "polymer[PS-b-PMMA](n=2){block[PS](n=100){CH_2-CH(C_6H_5)} . "
    "block[PMMA](n=200){CH_2-C(CH_3)(CO_2CH_3)}}",
    "polymer[PE]{CH_2-CH_2}",
])
def test_round_trips_losslessly_through_model_json(source):
    restored = from_model_json(to_model_json(parse_text(source)))
    assert render(restored) == source
    assert restored == parse_text(source)


def test_wire_ingestion_casts_value_strings_and_defaults_direction():
    wire = {
        "type": "formula",
        "nodes": [{
            "type": "polymer", "name": "PE",
            "params": {"n": 10, "head": None},
            "blocks": [{"name": "PS", "count": "5", "nodes": [
                {"type": "molecule", "nodes": [
                    {"type": "atom", "element": "C"}]}]}],
        }],
    }
    restored = from_model_json(wire)
    node = restored.nodes[0]
    assert node.params == {"n": "10", "head": ""}
    assert node.blocks[0].name == "PS"
    assert node.blocks[0].count == "5"


# -- renderers ---------------------------------------------------------------

SOURCE = "polymer[PE](n=1000,head=H,tail=H){CH_2-CH_2}"


def test_renders_mathml_repeat_unit_bracket_notation_with_a_subscript():
    out = mathml.render_mathml(parse_text(SOURCE))
    ET.fromstring(out)
    assert '<mi mathvariant="normal">polymer</mi>' in out
    assert "<mtext>PE</mtext>" in out
    assert "<msub>" in out
    assert "<mn>1000</mn>" in out


def test_renders_mathml_blocks_joined_by_the_adduct_connective():
    out = mathml.render_mathml(parse_text(
        "polymer[PS-b-PMMA](n=2){block[PS](n=100){CH_2-CH_2} . "
        "block[PMMA](n=200){CH_2-CH_3}}"))
    assert "·" in out
    assert "<mn>100</mn>" in out and "<mn>200</mn>" in out


def test_typesets_unknown_n_as_an_identifier_subscript():
    out = mathml.render_mathml(parse_text("polymer[PE](n=unknown){CH_2-CH_2}"))
    assert "<msub>" in out
    assert '<mi mathvariant="normal">unknown</mi>' in out


def test_renders_html_bracket_notation_with_a_subscript():
    out = html.render_html(parse_text(SOURCE))
    assert 'class="asciichem-polymer"' in out
    assert "[CH<sub>2</sub>-CH<sub>2</sub>]<sub>1000</sub>" in out


def test_renders_html_blocks_joined_by_the_middot_connective():
    out = html.render_html(parse_text(
        "polymer[P](n=2){block[A](n=10){CH_2} . block[B](n=20){CH_3}}"))
    assert "&middot;" in out
    assert "<sub>10</sub>" in out
    assert "<sub>20</sub>" in out


def test_renders_latex_bracket_notation_with_a_subscript():
    out = latex.render_latex(parse_text(SOURCE))
    assert "\\text{polymer}" in out
    assert "[PE]" in out
    assert "[CH2-CH2]_{1000}" in out


def test_renders_latex_blocks_with_the_cdot_connective():
    out = latex.render_latex(parse_text(
        "polymer[P](n=2){block[A](n=10){CH_2} . block[B](n=20){CH_3}}"))
    assert "\\cdot " in out
    assert "_{10}" in out
    assert "_{20}" in out


def test_renders_linear_svg_repeat_unit_glyph_text():
    out = svg.render_svg(parse_text(SOURCE))
    assert "<svg" in out
    assert "[CH_2-CH_2]_1000" in out


def test_renders_structural_svg_via_the_linear_fallback():
    out = svg.render_structural_svg(parse_text(SOURCE))
    assert "<svg" in out
    assert "[CH_2-CH_2]_1000" in out


def test_renders_jats_without_raising():
    from asciichem import render_jats
    out = render_jats(parse_text(SOURCE))
    ET.fromstring(out)


def test_produces_deterministic_output_across_runs():
    src = ("polymer[PS-b-PMMA](n=2){block[PS](n=100){CH_2-CH_2} . "
           "block[PMMA](n=200){CH_2-CH_3}}")
    formula = parse_text(src)
    assert mathml.render_mathml(formula) == mathml.render_mathml(formula)
    assert html.render_html(formula) == html.render_html(formula)
    assert latex.render_latex(formula) == latex.render_latex(formula)
    assert svg.render_svg(formula) == svg.render_svg(formula)
    assert cml.to_cml(formula) == cml.to_cml(formula)
    assert to_model_json(formula) == to_model_json(formula)


# -- CML round-trip -----------------------------------------------------------

@pytest.mark.parametrize("source", [
    "polymer[PE](n=1000,head=H,tail=H){CH_2-CH_2}",
    "polymer[PVC](n=800){CH_2-CH(Cl)}",
    "polymer[PS-b-PMMA](n=2){block[PS](n=100){CH_2-CH(C_6H_5)} . "
    "block[PMMA](n=200){CH_2-C(CH_3)(CO_2CH_3)}}",
    "polymer[PE]{CH_2-CH_2}",
])
def test_round_trips_via_the_aci_extension_channel(source):
    assert render(cml.parse_cml(cml.to_cml(parse_text(source)))) == source


def test_rides_the_aci_polymer_channel():
    xml = cml.to_cml(parse_text("polymer[PE](n=10){CH_2-CH_2}"))
    assert "<aci:polymer" in xml
    assert 'xmlns:aci="https://asciichem.org/cml-ext"' in xml


# -- linter -------------------------------------------------------------------

def errors(source):
    return [d for d in linter.run(parse_text(source)) if d.severity == "error"]


def test_passes_a_polymer_with_a_positive_integer_n():
    assert errors("polymer[PE](n=1000){CH_2-CH_2}") == []


def test_passes_n_unknown():
    assert errors("polymer[PE](n=unknown){CH_2-CH_2}") == []


def test_reports_a_missing_n():
    diagnostics = errors("polymer[PE]{CH_2-CH_2}")
    assert any(d.message == "polymer PE needs a degree of polymerization "
                            "(n=positive integer or unknown)"
               for d in diagnostics)


def test_reports_zero_as_an_invalid_degree_of_polymerization():
    diagnostics = errors("polymer[PE](n=0){CH_2-CH_2}")
    assert any('polymer PE has invalid degree of polymerization "0"'
               in d.message for d in diagnostics)


def test_reports_a_leading_zero_degree_of_polymerization():
    diagnostics = errors("polymer[PE](n=007){CH_2-CH_2}")
    assert any('invalid degree of polymerization "007"' in d.message
               for d in diagnostics)


def test_reports_a_non_numeric_degree_of_polymerization():
    diagnostics = errors("polymer[PE](n=many){CH_2-CH_2}")
    assert any('invalid degree of polymerization "many"' in d.message
               for d in diagnostics)


def test_reports_an_invalid_block_count():
    diagnostics = errors("polymer[PE](n=2){block[PS](n=x){CH_2-CH_2}}")
    assert any(d.message == 'polymer PE has invalid block count "x" '
                            "(positive integer or unknown)"
               for d in diagnostics)


def test_accepts_unknown_and_plain_uncounted_block_counts():
    assert errors("polymer[PE](n=2){block[PS](n=unknown){CH_2-CH_2}}") == []
    assert errors("polymer[PE](n=2){block[PS]{CH_2-CH_2}}") == []


def test_names_an_unnamed_polymer_in_the_diagnostic():
    diagnostics = errors("polymer{CH_2-CH_2}")
    assert diagnostics[0].label == "Polymer(unnamed)"


def test_does_not_run_element_or_valence_checks_inside_repeat_units():
    # `Xx` inside a repeat unit is not walked: children are empty.
    assert linter.run(parse_text("polymer[PE](n=10){Xx-Xx}")) == []


# -- identity posture ----------------------------------------------------------

def test_returns_a_sequence_level_identity_without_helm_for_a_polymer():
    node = polymer("polymer[PE](n=10){CH_2-CH_2}")
    identity = identity_for(node)
    assert identity.sequence_sha256 == \
        "61d136f2323796a6ce9e88803f48b2a42ad792f8e429feac91a7027300f885c6"
    assert identity.helm is None
    assert identity.inchi is None


def test_sequence_identity_works_without_a_configured_engine():
    previous = get_engine()
    set_engine(None)
    try:
        identity = identity_for(polymer("polymer[PE](n=unknown){CH_2-CH_2}"))
        assert len(identity.sequence_sha256) == 64
        assert identity.helm is None
    finally:
        set_engine(previous)


def test_engine_identity_still_rejects_a_biologic_node_by_name():
    from asciichem.inchi import RdkitEngine

    node = polymer("polymer[PE](n=10){CH_2-CH_2}")
    with pytest.raises(AsciiChemError, match="not InChI-able: polymer"):
        RdkitEngine().identity(node)
