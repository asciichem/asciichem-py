import json

import pytest
from asciichem import ParseError, parse_text
from asciichem.model import Atom
from asciichem.latex import render_latex
from asciichem.text import render


@pytest.mark.parametrize("source", [
    "H_2O", "^14C", "Ca^2+", "Cl^-", "Ca^(II)", "(OH)_2", "[OH]_2", "H-O-H",
    "HC#CH", "2H_2 + O_2 -> 2H_2O", "C1-C-C-C-C-C1", '"water"', "`x^2 + 1`",
    "1s^2 2s^2 2p^6", "A ->[heat] B", "A <=> B", "A -> B -> C -> D",
    "H_2O @name(\"water\") @cas(\"7732-18-5\")", "(R)-CH_3CH(OH)COOH",
    "N_2 + 3H_2 <=>[Fe][500C] 2NH_3",
    "A <=>[][only-below] B",
    "A - C", "A -", "A = B", "A(-C)B",
])
def test_round_trips(source):
    assert render(parse_text(source)) == source


def test_standalone_bond_nodes_render_in_place():
    # #119: the text formatter renders every Bond node where it stands,
    # including a leading or trailing bond: a Molecule holding a lone
    # bond (`A -` parses as Molecule[A], Molecule[Bond], Molecule[C]).
    for source in ("A -", "A =", "A -> B =", "A - C", "A - - B", "A(-)B", "A(-C)B", "(-)A"):
        model = parse_text(source)
        assert render(model) == source
        assert render(parse_text(render(model))) == source


def test_below_only_conditions_keep_the_empty_above_bracket():
    # #116: a single [below] bracket parses as the above condition.
    source = "A <=>[][only-below] B"
    reaction = parse_text(source).nodes[0]
    assert reaction.conditions.above is None
    assert reaction.conditions.below == "only-below"
    assert render(parse_text(source)) == source


def test_prefix_isotope_binds_to_atom():
    atom = parse_text("^14C").nodes[0].nodes[0]
    assert (atom.element, atom.isotope) == ("C", "14")


def test_rejects_bare_isotope_prefix():
    with pytest.raises(ParseError):
        parse_text("^14")


@pytest.mark.parametrize("source", ["", "12", "@name(", "A ->", "crystal[", "spectrum{"])
def test_rejects_malformed(source):
    with pytest.raises(ParseError):
        parse_text(source)


def test_hydrogen_bare_subscript_canonicalises():
    assert render(parse_text("H2O")) == "H_2O"


def test_sign_first_charge_canonicalises():
    assert render(parse_text("Ca^+2")) == "Ca^2+"


def test_two_letter_elements_stay_whole():
    assert parse_text("He").nodes[0].nodes[0].element == "He"


def test_wire_form_water():
    from asciichem.wire import to_wire
    assert to_wire(parse_text("H_2O")) == {
        "type": "formula",
        "nodes": [{"type": "molecule", "nodes": [
            {"type": "atom", "element": "H", "subscript": "2"},
            {"type": "atom", "element": "O"}]}]}


def test_wire_drops_fuzz_junk():
    from asciichem.text import render as r
    from asciichem.wire import to_model_json
    import json
    assert r(parse_text("H_{2a}O")) == "H_{2a}O"
    assert "2a" not in to_model_json(parse_text("H_{2a}O"))


def test_wire_ingestion_round_trip():
    from asciichem.wire import from_model_json, to_model_json
    for source in ["H_2O", "C1-C-C-C-C-C1", "2H_2 + O_2 -> 2H_2O", '"plain text"',
                   "(R)-C_2H_5OH", "(alpha)-C_6H_12O_6"]:
        assert render(from_model_json(to_model_json(parse_text(source)))) == source


def test_structure_reference_ingests_the_molecule():
    formula = parse_text('@smiles("c1cc[nH]c1")')
    assert len(formula.nodes) == 1
    molecule = formula.nodes[0]
    assert [a.element for a in molecule.nodes if isinstance(a, Atom)] == ["C", "C", "C", "N", "C"]


def test_structure_reference_canonical_text_is_the_expanded_form():
    assert render(parse_text('@smiles("CCO")')) == "C-C-O"


def test_structure_reference_keeps_the_attached_form_an_identifier():
    from asciichem.model import Identifier
    molecule = parse_text('H_2O @smiles("CCO")').nodes[0]
    assert any(isinstance(n, Identifier) and n.convention == "smiles"
               for n in molecule.identifiers)


def test_structure_reference_rejects_other_sources():
    with pytest.raises(ParseError):
        parse_text('@molfile("CCO")')


def test_structure_reference_rejects_dot_components():
    with pytest.raises(ParseError, match="one connected structure"):
        parse_text('@smiles("CC.O")')


def test_donation_arrows_round_trip_verbatim():
    # mhchem's <=>+ / <=>-: the equilibrium carrying an electron-pair
    # donation/removal marker (asciichem-ruby#214). The minus form used
    # to re-tokenize as an equilibrium arrow plus a separate fragment.
    for source in ("A <=>+ B", "A <=>- B", "A <=>+[Fe] B"):
        assert render(parse_text(source)) == source


def test_every_arrow_kind_reads_back_from_its_ascii():
    from asciichem.model import ARROW_ASCII, ARROW_ENTITY

    assert set(ARROW_ASCII) == set(ARROW_ENTITY)
    for kind, ascii in ARROW_ASCII.items():
        source = f"A {ascii} B"
        assert render(parse_text(source)) == source


def test_phase_states_round_trip_verbatim():
    # mhchem's tight parenthesised phases (grammar v0.11.0); the
    # phase precedes the state mark and collision-frees by case —
    # Fe(s) solid iron, Fe(S) a sulfur group (asciichem-ruby#214).
    from asciichem.model import PHASES

    cases = [("NaCl(aq)", "aqueous"), ("H_2O(l)", "liquid"),
             ("Fe(s)", "solid"), ("CO_2(g)", "gas"),
             ("Ca(OH)_2(aq)", "aqueous"), ("AgCl(s) v", "solid")]
    for source, phase in cases:
        assert render(parse_text(source)) == source, source
        assert parse_text(source).nodes[0].phase == phase, source
    assert parse_text("Fe(S)").nodes[0].phase is None
    with pytest.raises(ParseError):
        parse_text("AgCl (aq)")


def test_phase_latex_typesets_as_upright_text():
    # The deep-audit pass-2 catch: the bare spelling vs mhchem's
    # \text{} form (the ruby/ts/rs reference emits \text{(aq)}).
    assert r"\text{(aq)}" in render_latex(parse_text("NaCl(aq)"))
    assert r"\downarrow" in render_latex(parse_text("AgCl(s) v"))


def test_phase_carries_through_the_wire_form():
    # The deep-audit catch: the wire layer was the one py surface the
    # phase port missed (the corpus wire rows had no phase probe).
    import asciichem

    wire = json.loads(asciichem.to_model_json(parse_text("NaCl(aq)")))
    assert wire["nodes"][0]["phase"] == "aqueous"
    back = asciichem.from_model_json(wire)
    assert back.nodes[0].phase == "aqueous"
    assert render(back) == "NaCl(aq)"


def test_phase_carries_through_html_and_svg():
    # The render-golden wave's catch: the html renderer was the last
    # py surface missing the phase (the svg carried it; the latex
    # needed the upright form).
    from asciichem.html import render_html
    from asciichem.svg import render_svg

    f = parse_text("NaCl(aq)")
    assert "(aq)" in render_html(f)
    assert "(aq)" in render_svg(f)
