"""Atom-mapped mechanism flows (#351): a flow endpoint `:N` binds the
electron-flow arrow to a reaction atom map (`@map(n)`), validated by
the `mechanism_flow` linter check against the step reaction's
reaction centre."""
import json

from asciichem import cml, linter, parse_text
from asciichem.model import Mechanism
from asciichem.text import render
from asciichem.wire import from_model_json, to_model_json

CLEAN_INPUT = ("mechanism{\n  s1: C@map(1)-Br@map(2) + O@map(3) -> "
               "C@map(1)-O@map(3) + Br@map(2) | flow: :2 > :3\n}")


def step_of(text):
    node = parse_text(text).nodes[0]
    assert isinstance(node, Mechanism)
    return node.steps[0]


def messages(text):
    return [(d.severity, d.message) for d in linter.run(parse_text(text))]


# -- parsing and canonical text ------------------------------------------

def test_binds_map_endpoints_to_atom_map_ids_and_round_trips():
    formula = parse_text(CLEAN_INPUT)
    flow = formula.nodes[0].steps[0].flows[0]
    assert flow.source == ":2"
    assert flow.target == ":3"
    assert flow.source_map == "2"
    assert flow.target_map == "3"
    assert render(formula) == CLEAN_INPUT


def test_allows_a_plain_endpoint_beside_a_mapped_endpoint():
    text = ("mechanism{\n  s1: C@map(1)-Br@map(2) -> C@map(1) + Br@map(2) "
            "| flow: C-Br > :1\n}")
    flow = step_of(text).flows[0]
    assert flow.source == "C-Br"
    assert flow.source_map is None
    assert flow.target == ":1"
    assert flow.target_map == "1"
    assert render(parse_text(text)) == text


def test_keeps_plain_text_flows_unchanged():
    text = "mechanism{\n  s1: A-B -> A + B | flow: A-B > A; B > B-C\n}"
    flows = step_of(text).flows
    assert [(f.source, f.target) for f in flows] == [("A-B", "A"), ("B", "B-C")]
    assert [f.source_map for f in flows] == [None, None]
    assert [f.target_map for f in flows] == [None, None]
    assert render(parse_text(text)) == text


def test_only_a_bare_colon_digit_endpoint_is_a_map_reference():
    text = ("mechanism{\n  s1: A-B -> A + B "
            "| flow: :1a > x:1; :9 > :12\n}")
    flows = step_of(text).flows
    assert (flows[0].source, flows[0].source_map) == (":1a", None)
    assert (flows[0].target, flows[0].target_map) == ("x:1", None)
    assert (flows[1].source, flows[1].source_map) == (":9", "9")
    assert (flows[1].target, flows[1].target_map) == (":12", "12")


# -- wire form -----------------------------------------------------------

def test_emits_atom_map_fields_on_the_wire_and_restores_them():
    json_text = to_model_json(parse_text(CLEAN_INPUT))
    flow = json.loads(json_text)["nodes"][0]["steps"][0]["flows"][0]
    assert flow == {"source": ":2", "target": ":3",
                    "sourceAtomMap": "2", "targetAtomMap": "3"}
    restored = from_model_json(json_text)
    assert render(restored) == CLEAN_INPUT


def test_omits_atom_map_fields_for_plain_flows():
    text = "mechanism{\n  s1: A-B -> A + B | flow: A-B > A\n}"
    flow = (json.loads(to_model_json(parse_text(text)))["nodes"][0]
            ["steps"][0]["flows"][0])
    assert flow == {"source": "A-B", "target": "A"}


def test_mixed_flow_wire_carries_only_the_mapped_endpoint_field():
    text = ("mechanism{\n  s1: C@map(1)-Br@map(2) -> C@map(1) + "
            "Br@map(2) | flow: C-Br > :1\n}")
    flow = (json.loads(to_model_json(parse_text(text)))["nodes"][0]
            ["steps"][0]["flows"][0])
    assert flow == {"source": "C-Br", "target": ":1", "targetAtomMap": "1"}


# -- CML round-trip ------------------------------------------------------

def test_cml_round_trips_a_mapped_mechanism():
    xml = cml.to_cml(parse_text(CLEAN_INPUT))
    assert render(cml.parse_cml(xml)) == CLEAN_INPUT


# -- reaction-centre validation ------------------------------------------

def test_leaves_a_clean_mapped_mechanism_clean():
    assert linter.run(parse_text(CLEAN_INPUT)) == []


def test_flags_a_source_atom_that_keeps_its_bonds():
    text = CLEAN_INPUT.replace("flow: :2 > :3", "flow: :1 > :3")
    assert messages(text) == [
        ("error",
         'flow-source-not-broken: step "s1" atom map :1 keeps its bonds '
         "(bond order 1 -> 1)")]


def test_flags_a_target_atom_that_gains_no_bond():
    text = CLEAN_INPUT.replace("flow: :2 > :3", "flow: :2 > :1")
    assert messages(text) == [
        ("error",
         'flow-target-not-formed: step "s1" atom map :1 gains no bond '
         "(bond order 1 -> 1)")]


def test_flags_a_source_map_absent_from_the_reactants():
    text = CLEAN_INPUT.replace("flow: :2 > :3", "flow: :9 > :3")
    assert messages(text) == [
        ("error",
         'unmapped-flow: step "s1" flow source :9 is not in the reactants')]


def test_flags_a_target_map_absent_from_the_products():
    text = CLEAN_INPUT.replace("flow: :2 > :3", "flow: :2 > :9")
    assert messages(text) == [
        ("error",
         'unmapped-flow: step "s1" flow target :9 is not in the products')]


def test_warns_on_a_plain_text_flow_without_atom_maps():
    text = "mechanism{\n  s1: C-Br -> C + Br | flow: C-Br > C\n}"
    assert messages(text) == [
        ("warning",
         'unmapped-flow: step "s1" flow C-Br > C has no atom map on '
         'source "C-Br" and target "C"')]


def test_warns_for_plain_endpoint_and_errors_for_mapped_failure_together():
    text = CLEAN_INPUT.replace("flow: :2 > :3", "flow: C-Br > :1")
    assert messages(text) == [
        ("error",
         'flow-target-not-formed: step "s1" atom map :1 gains no bond '
         "(bond order 1 -> 1)"),
        ("warning",
         'unmapped-flow: step "s1" flow C-Br > :1 has no atom map on '
         'source "C-Br"')]


def test_compares_bond_order_sums_across_double_bonds():
    text = ("mechanism{\n  s1: C@map(1)=O@map(2) -> C@map(1)-O@map(2) "
            "| flow: :1 > :2\n}")
    assert messages(text) == [
        ("error",
         'flow-target-not-formed: step "s1" atom map :2 gains no bond '
         "(bond order 2 -> 1)")]


def test_a_plain_flow_never_parses_the_step_reaction():
    # The reaction is prose, not a reaction: with no mapped endpoint
    # the check never parses it and only warns about the missing maps.
    text = "mechanism{\n  s1: proton transfer | flow: A > B\n}"
    assert messages(text) == [
        ("warning",
         'unmapped-flow: step "s1" flow A > B has no atom map on '
         'source "A" and target "B"')]


def test_unparseable_step_reaction_with_mapped_flow_reports_missing_maps():
    # A mapped flow on a step whose reaction does not parse: both
    # sides are empty, so each mapped endpoint is absent.
    text = "mechanism{\n  s1: proton transfer | flow: :1 > :2\n}"
    assert messages(text) == [
        ("error",
         'unmapped-flow: step "s1" flow source :1 is not in the reactants'),
        ("error",
         'unmapped-flow: step "s1" flow target :2 is not in the products')]
