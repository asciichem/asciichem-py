"""Quantitative tools (asciichem.quantities): the Python mirror of the
Ruby reference specs for balancing, mass, and oxidation states, plus
the CLI contract shapes."""
import io
import json

import pytest

from asciichem import (QuantitiesError, balance, format_mass,
                       format_oxidation, mass, oxidation)
from asciichem import cli
from asciichem.text import render


def invoke(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


# -- balance -------------------------------------------------------------

def test_balances_propane_combustion():
    assert render(balance("C_3H_8 + O_2 -> CO_2 + H_2O")) \
        == "C_3H_8 + 5O_2 -> 3CO_2 + 4H_2O"


def test_balances_a_redox_reaction_with_charges():
    assert render(balance(
        "MnO_4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H_2O")) \
        == "MnO_4^- + 5Fe^2+ + 8H^+ -> Mn^2+ + 5Fe^3+ + 4H_2O"


def test_reduces_the_coefficients_to_the_smallest_integers():
    assert render(balance("H_2 + O_2 -> H_2O")) == "2H_2 + O_2 -> 2H_2O"


def test_keeps_an_already_balanced_reaction_unchanged():
    assert render(balance("2H_2 + O_2 -> 2H_2O")) == "2H_2 + O_2 -> 2H_2O"


def test_balances_a_reaction_with_group_multiplicities():
    assert render(balance("Ca(OH)_2 + HCl -> CaCl_2 + H_2O")) \
        == "Ca(OH)_2 + 2HCl -> CaCl_2 + 2H_2O"


def test_raises_without_a_reaction():
    with pytest.raises(QuantitiesError, match="not a reaction"):
        balance("H_2O")


def test_raises_when_no_conservation_solution_exists():
    with pytest.raises(QuantitiesError, match="no combination"):
        balance("H_2 -> O_2")


def test_raises_for_an_underdetermined_reaction():
    with pytest.raises(QuantitiesError, match="underdetermined"):
        balance("H_2 + O_2 -> H_2O + H_2O_2")


def test_raises_for_a_variable_subscript():
    with pytest.raises(QuantitiesError, match="variable-subscript"):
        balance("H_{x} -> H_2")


# -- mass ----------------------------------------------------------------

def test_computes_molar_and_exact_mass_of_water():
    result = mass("H_2O")
    assert result.formula == "H_2O"
    assert result.molar_mass == 18.015
    assert result.exact_mass == 18.010565
    assert [(row.element, row.count, row.mass_fraction)
            for row in result.composition] == [
        ("H", 2, 0.111907),
        ("O", 1, 0.888093),
    ]


def test_uses_the_nuclide_mass_for_a_labelled_isotope():
    result = mass("^14CH_4")
    assert result.exact_mass == 18.034542
    assert result.molar_mass == 16.043


def test_includes_hydrate_adduct_components_with_their_coefficients():
    result = mass("CuSO_4 . 5H_2O")
    assert result.molar_mass == 249.677
    assert result.exact_mass == 248.934151
    assert [(row.element, row.count) for row in result.composition] == [
        ("Cu", 1), ("H", 10), ("O", 9), ("S", 1),
    ]


def test_returns_none_masses_for_an_element_without_data():
    result = mass("Xx_2")
    assert result.molar_mass is None
    assert result.exact_mass is None
    assert [(row.element, row.count, row.mass_fraction)
            for row in result.composition] == [("Xx", 2, None)]


def test_mass_raises_for_a_reaction():
    with pytest.raises(QuantitiesError, match="not a reaction"):
        mass("H_2 + O_2 -> H_2O")


def test_formats_the_human_mass_line():
    assert format_mass(mass("H_2O")) == "H_2O: 18.015 g/mol (exact 18.0106)"


# -- oxidation -----------------------------------------------------------

OXIDATION_CASES = {
    "H_2O": "H_2O: H +1, O -2",
    "CO_2": "CO_2: C +4, O -2",
    "CH_4": "CH_4: C -4, H +1",
    "NaCl": "NaCl: Cl -1, Na +1",
    "H_2SO_4": "H_2SO_4: H +1, O -2, S +6",
    "NH_3": "NH_3: H +1, N -3",
    "SO_2": "SO_2: O -2, S +4",
    "H_2O_2": "H_2O_2: H +1, O -1",
    "OF_2": "OF_2: F -1, O +2",
    "NaH": "NaH: H -1, Na +1",
    "HOCl": "HOCl: Cl +1, H +1, O -2",
    "O_2": "O_2: O 0",
    "Na_2O_2": "Na_2O_2: Na +1, O -1",
    "CuSO_4": "CuSO_4: Cu +2, O -2, S +6",
    "MnO_4^-": "MnO_4^-: Mn +7, O -2",
    "Cr_2O_7^2-": "Cr_2O_7^2-: Cr +6, O -2",
    "Fe_2O_3": "Fe_2O_3: Fe +3, O -2",
    "HOF": "HOF: F -1, H +1, O 0",
    "FeSO_4": "FeSO_4: Fe +2, O -2, S +6",
    "ClO_4^-": "ClO_4^-: Cl +7, O -2",
    "Fe_2(SO_4)_3": "Fe_2(SO_4)_3: Fe +3, O -2, S +6",
}


@pytest.mark.parametrize("formula,expected",
                         sorted(OXIDATION_CASES.items()))
def test_assigns_oxidation_states(formula, expected):
    assert format_oxidation(oxidation(formula)) == expected


def test_reports_the_atom_list_and_per_element_summary():
    result = oxidation("H_2O")
    assert [(atom.index, atom.element, atom.oxidation_state)
            for atom in result.atoms] == [(0, "H", 1), (1, "O", -2)]
    assert [(row.element, row.oxidation_state)
            for row in result.by_element] == [("H", 1), ("O", -2)]


def test_rejects_a_fractional_oxidation_state_explicitly():
    with pytest.raises(QuantitiesError, match=r"fractional state 5/2"):
        oxidation("S_4O_6^2-")


def test_rejects_an_ambiguous_assignment_explicitly():
    with pytest.raises(QuantitiesError, match="ambiguous assignment"):
        oxidation("SOCl_2")


def test_oxidation_raises_for_a_reaction():
    with pytest.raises(QuantitiesError, match="not a reaction"):
        oxidation("H_2 + O_2 -> H_2O")


# -- CLI -----------------------------------------------------------------

def test_cli_balances_a_reaction_with_balance_i():
    code, out, err = invoke("balance", "-i", "C_3H_8 + O_2 -> CO_2 + H_2O")
    assert code == 0, err
    assert out == "C_3H_8 + 5O_2 -> 3CO_2 + 4H_2O\n"


def test_cli_emits_balance_json_with_the_coefficients():
    code, out, err = invoke("balance", "-i", "H_2 + O_2 -> H_2O", "--json")
    assert code == 0, err
    payload = json.loads(out)
    assert payload["balanced"] == "2H_2 + O_2 -> 2H_2O"
    assert payload["reactants"] == [
        {"formula": "H_2", "coefficient": 2},
        {"formula": "O_2", "coefficient": 1},
    ]
    assert payload["products"] == [{"formula": "H_2O", "coefficient": 2}]


def test_cli_prints_the_mass_line_and_json():
    code, out, err = invoke("mass", "-i", "H_2O")
    assert code == 0, err
    assert out == "H_2O: 18.015 g/mol (exact 18.0106)\n"
    code, out, err = invoke("mass", "-i", "H_2O", "--json")
    assert code == 0, err
    payload = json.loads(out)
    assert payload["formula"] == "H_2O"
    assert payload["molar_mass"] == 18.015
    assert payload["exact_mass"] == 18.010565
    assert payload["composition"] == [
        {"element": "H", "count": 2, "mass_fraction": 0.111907},
        {"element": "O", "count": 1, "mass_fraction": 0.888093},
    ]


def test_cli_prints_the_oxidation_line_and_json():
    code, out, err = invoke("oxidation", "-i", "H_2SO_4")
    assert code == 0, err
    assert out == "H_2SO_4: H +1, O -2, S +6\n"
    code, out, err = invoke("oxidation", "-i", "H_2SO_4", "--json")
    assert code == 0, err
    payload = json.loads(out)
    assert payload["formula"] == "H_2SO_4"
    assert payload["atoms"][0] == {
        "index": 0, "element": "H", "oxidation_state": 1,
    }
    assert {"element": "S", "oxidation_state": 6} \
        in payload["by_element"]


def test_cli_exits_1_with_a_clear_message_when_balancing_fails():
    code, _, err = invoke("balance", "-i", "H_2 -> O_2")
    assert code == 1
    assert err.startswith("Quantities error: ")


def test_cli_exits_1_when_no_source_is_given():
    code, _, err = invoke("mass")
    assert code == 1
    assert err == "Quantities error: provide -i INPUT or -f FILE\n"
