"""Structure interchange (#348): reaction atom maps, reaction SMILES,
SMARTS rejection, multi-record SDF, XYZ records, and the CLI
`--from`/`-t` grammars. Mirrors the Ruby reference feature set against
the Python implementation's own APIs."""
import io
import re

import pytest

from asciichem import (ParseError, from_model_json, parse_cml,
                       parse_reaction_smiles, parse_sdf, parse_smarts,
                       parse_text, parse_xyz, to_cml, to_model_json,
                       write_reaction_smiles, write_sdf, write_xyz)
from asciichem import cli
from asciichem.model import Atom, Formula, Molecule, Reaction, ReactionConditions
from asciichem.smiles import parse_smiles, write_smiles
from asciichem.text import render

WATER_XYZ = ("3\nwater\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\n"
             "H 0.0 -0.7572 -0.4692\n")
CANONICAL_WATER_XYZ = ("3\n\nO 0.000000 0.000000 0.117300\n"
                       "H 0.000000 0.757200 -0.469200\n"
                       "H 0.000000 -0.757200 -0.469200\n")
MULTI_XYZ = WATER_XYZ + "2\nhcl\nH 1.0 0.0 0.0\nCl 2.0 0.0 0.0\n"
CANONICAL_MULTI_XYZ = (CANONICAL_WATER_XYZ
                       + "2\n\nH 1.000000 0.000000 0.000000\n"
                       "Cl 2.000000 0.000000 0.000000\n")


def invoke(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


# -- atom maps: canonical text, wire, CML, SMILES --------------------------

def test_atom_map_parses_to_the_atom_and_round_trips():
    atom = parse_text("C@map(1)").nodes[0].nodes[0]
    assert atom.atom_map == "1"
    assert isinstance(atom.atom_map, str)
    assert render(parse_text("C@map(1)")) == "C@map(1)"


def test_atom_map_rides_alongside_isotope_and_charge():
    formula = parse_text("^14C@map(7)")
    atom = formula.nodes[0].nodes[0]
    assert atom.isotope == "14"
    assert atom.atom_map == "7"
    assert render(formula) == "^14C@map(7)"
    assert parse_text("Fe^3+@map(12)").nodes[0].nodes[0].atom_map == "12"


@pytest.mark.parametrize("bad", ["C@map()", "C@map(x)"])
def test_atom_map_rejects_empty_or_non_numeric(bad):
    with pytest.raises(ParseError):
        parse_text(bad)


def test_atom_map_wire_form_round_trips():
    formula = parse_text("C@map(1)-O")
    wire = to_model_json(formula)
    assert '"atomMap": "1"' in wire
    assert render(from_model_json(wire)) == "C@map(1)-O"


def test_atom_map_cml_round_trips():
    xml = to_cml(parse_text("C@map(1)-O"))
    assert 'aci:atomMap="1"' in xml
    assert render(parse_cml(xml)) == "C@map(1)-O"
    charged = parse_text("Fe^3+@map(12)")
    xml = to_cml(charged)
    assert 'aci:atomMap="12"' in xml
    assert render(parse_cml(xml)) == "Fe^3+@map(12)"


def test_smiles_bracket_map_round_trips_through_model():
    molecule = parse_smiles("[C:1]O").nodes[0]
    assert molecule.nodes[0].atom_map == "1"
    assert render(molecule) == "C@map(1)-O"
    assert write_smiles(parse_smiles("[C:1]O")) == "[C:1]O"
    assert write_smiles(parse_smiles("[13CH4:9]")) == "[13CH4:9]"
    assert write_smiles(parse_text("C@map(1)-O")) == "[C:1]O"


def test_smiles_colon_without_digits_rejects():
    with pytest.raises(ParseError, match="atom-map number"):
        parse_smiles("[C:]")


# -- reaction SMILES -------------------------------------------------------

def test_parse_reaction_smiles_builds_a_forward_reaction():
    reaction = parse_reaction_smiles("CCO>O>C=O")
    assert isinstance(reaction, Reaction)
    assert reaction.arrow == "forward"
    assert [render(m) for m in reaction.reactants] == ["C-C-O"]
    assert [render(m) for m in reaction.products] == ["C=O"]
    assert reaction.conditions.above == "O"
    assert render(reaction) == "C-C-O ->[O] C=O"


def test_parse_reaction_smiles_empty_agents_section():
    reaction = parse_reaction_smiles("CCO>>C=O")
    assert reaction.conditions is None
    assert len(reaction.reactants) == 1
    assert len(reaction.products) == 1
    assert render(reaction) == "C-C-O -> C=O"


def test_parse_reaction_smiles_keeps_dot_components_as_species():
    reaction = parse_reaction_smiles("CCO.O>>C=O")
    assert len(reaction.reactants) == 2


def test_parse_reaction_smiles_preserves_atom_maps():
    reaction = parse_reaction_smiles("[CH3:1][OH:2]>>[CH3:1]O")
    reactant_atoms = [n for n in reaction.reactants[0].nodes
                      if isinstance(n, Atom)]
    product_atoms = [n for n in reaction.products[0].nodes
                     if isinstance(n, Atom)]
    assert [a.atom_map for a in reactant_atoms] == ["1", "2"]
    assert product_atoms[0].atom_map == "1"
    assert render(reactant_atoms[0]) == "C@map(1)"
    assert render(reaction) == "C@map(1)-O@map(2) -> C@map(1)-O"


def test_parse_reaction_smiles_renders_agents_and_components():
    assert (render(parse_reaction_smiles("CCO>O.O>C=O"))
            == "C-C-O ->[O . O] C=O")
    assert (render(parse_reaction_smiles("CC(=O)O.OCC>N>CC(=O)OCC"))
            == "C-C(=O)-O + O-C-C ->[N] C-C(=O)-O-C-C")


@pytest.mark.parametrize("source,fragment", [
    ("CCO>C=O", "two '>'"),
    (">O>C=O", "at least one reactant"),
    ("CCO>O>", "at least one reactant"),
])
def test_parse_reaction_smiles_rejects_malformed_shapes(source, fragment):
    with pytest.raises(ParseError, match=re.escape(fragment)):
        parse_reaction_smiles(source)


def test_write_reaction_smiles_round_trips_mapped_atoms():
    source = "[CH3:1][OH:2]>>[CH3:1]O"
    assert (write_reaction_smiles(parse_reaction_smiles(source))
            == source)


def test_write_reaction_smiles_reconstructs_agents_from_above_condition():
    reaction = parse_text("C-C-O ->[O] C=O")
    assert write_reaction_smiles(reaction) == "CCO>O>C=O"


def test_write_reaction_smiles_accepts_a_formula_wrapper():
    reaction = parse_reaction_smiles("CCO>O>C=O")
    assert (write_reaction_smiles(Formula(nodes=[reaction]))
            == "CCO>O>C=O")


def test_write_reaction_smiles_rejects_non_reaction_inputs():
    with pytest.raises(ParseError, match="not a single reaction"):
        write_reaction_smiles(
            Formula(nodes=[parse_smiles("CCO"), parse_smiles("C=O")]))
    with pytest.raises(ParseError, match="no reaction SMILES form"):
        write_reaction_smiles(parse_smiles("CCO"))
    with pytest.raises(ParseError, match="no reaction SMILES form"):
        write_reaction_smiles(parse_text("CCO . O"))


@pytest.mark.parametrize("text,fragment", [
    ("C-C-O <=> C=O", "equilibrium arrows"),
    ("C-C-O ->[][heat] C=O", "below the arrow"),
    ("2H_2 + O_2 -> 2H_2O", "stoichiometric coefficient"),
    ("Cu(s) -> Cu^2+", "phase, or state mark"),
])
def test_write_reaction_smiles_rejects_unrepresentable_reactions(text, fragment):
    with pytest.raises(ParseError, match=re.escape(fragment)):
        write_reaction_smiles(parse_text(text))


def test_write_reaction_smiles_rejects_non_molecule_agents_and_reactants():
    reaction = Reaction(
        reactants=[parse_smiles("CCO").nodes[0]],
        products=[parse_smiles("C=O").nodes[0]],
        conditions=ReactionConditions(above="heat"))
    with pytest.raises(ParseError, match="agent condition"):
        write_reaction_smiles(reaction)
    from asciichem.model import Electron
    electron_reaction = Reaction(
        reactants=[Electron(charge="-")],
        products=[parse_smiles("C=O").nodes[0]])
    with pytest.raises(ParseError, match="molecules only"):
        write_reaction_smiles(electron_reaction)


# -- SMARTS ----------------------------------------------------------------

def test_parse_smarts_accepts_the_smiles_subset():
    assert (render(parse_smarts("CC(=O)O"))
            == render(parse_smiles("CC(=O)O")))
    assert render(parse_smarts("[C:1]O")) == "C@map(1)-O"


@pytest.mark.parametrize("query", [
    "*CC", "[#6]C", "[NX3]", "[!C]", "[C,N]", "[C&N]", "[C;N]", "[C|N]",
    "CC~C", "[$(C)]", "[R]", "[h]",
])
def test_parse_smarts_rejects_query_features_explicitly(query):
    with pytest.raises(ParseError) as excinfo:
        parse_smarts(query)
    assert "SMARTS" in str(excinfo.value), query
    with pytest.raises(ParseError) as excinfo:
        parse_smiles(query)
    assert "SMARTS" in str(excinfo.value), query


# -- SDF -------------------------------------------------------------------

def test_write_sdf_emits_one_delimited_record_per_structure():
    ethanol = parse_smiles("CCO")
    benzene = parse_smiles("c1ccccc1")
    sdf = write_sdf([ethanol, benzene])
    assert len(re.findall(r"^\$\$\$\$$", sdf, re.MULTILINE)) == 2
    assert sdf.startswith("\n  AsciiChem\n")
    assert sdf.endswith("M  END\n$$$$\n")
    assert "V2000" in sdf


def test_write_sdf_accepts_molecule_formula_and_list():
    ethanol = parse_smiles("CCO")
    expected = write_sdf(ethanol)
    assert write_sdf(ethanol).count("$$$$") == 1
    assert write_sdf(parse_smiles("CCO")) == expected
    formula = Formula(nodes=[ethanol.nodes[0]])
    assert write_sdf(formula) == expected
    assert write_sdf([formula]) == expected


def test_write_sdf_rejects_inputs_without_sdf_form():
    with pytest.raises(ParseError, match="at least one"):
        write_sdf([])
    with pytest.raises(ParseError, match="molecules only|no SDF form"):
        write_sdf(parse_text("H_2O -> H_2O"))


def test_parse_sdf_builds_one_formula_per_record():
    ethanol = parse_smiles("CCO")
    benzene = parse_smiles("c1ccccc1")
    formulas = parse_sdf(write_sdf([ethanol, benzene]))
    assert len(formulas) == 2
    assert all(isinstance(f, Formula) for f in formulas)
    assert all(isinstance(f.nodes[0], Molecule) for f in formulas)
    assert [[a.element for a in f.nodes[0].nodes if isinstance(a, Atom)]
            for f in formulas] == [["C", "C", "O"], list("CCCCCC")]


def test_sdf_round_trips_its_own_bytes():
    sdf = write_sdf([parse_smiles("CCO"), parse_smiles("c1ccccc1")])
    assert write_sdf(parse_sdf(sdf)) == sdf


def test_parse_sdf_final_record_without_delimiter_and_blank_records():
    block = write_sdf(parse_smiles("CCO"))
    assert block.endswith("$$$$\n")
    block = block[:-len("$$$$\n")]
    formulas = parse_sdf(block + "$$$$\n\n$$$$\n")
    assert len(formulas) == 1


def test_parse_sdf_rejects_a_malformed_record():
    with pytest.raises(ParseError):
        parse_sdf("not a molfile\n")


# -- XYZ -------------------------------------------------------------------

def test_parse_xyz_builds_atoms_with_coordinates_and_no_bonds():
    formulas = parse_xyz(WATER_XYZ)
    assert len(formulas) == 1
    molecule = formulas[0].nodes[0]
    assert isinstance(molecule, Molecule)
    atoms = molecule.nodes
    assert all(isinstance(a, Atom) for a in atoms)
    assert [a.element for a in atoms] == ["O", "H", "H"]
    assert [(a.x2, a.y2, a.z2) for a in atoms] == [
        (0.0, 0.0, 0.1173),
        (0.0, 0.7572, -0.4692),
        (0.0, -0.7572, -0.4692),
    ]


def test_parse_xyz_concatenates_multiple_records():
    formulas = parse_xyz(WATER_XYZ + "1\nmethane\nC 0.0 0.0 0.0\n")
    assert len(formulas) == 2
    assert [a.element for a in formulas[1].nodes[0].nodes] == ["C"]


@pytest.mark.parametrize("source,fragment", [
    ("x\ncomment\n", "atom count"),
    ("2\nno atoms\n", "expected 2 atom lines"),
    ("1\ncomment\nC 0.0 0.0\n", "expected 'Element x y z'"),
    ("1\ncomment\nC a b c\n", "not a number"),
    ("1\ncomment\n9 0 0 0\n", "invalid element"),
    ("1\n", "comment line"),
])
def test_parse_xyz_rejects_malformed_records(source, fragment):
    with pytest.raises(ParseError, match=re.escape(fragment)):
        parse_xyz(source)


def test_write_xyz_canonical_record_and_round_trip():
    assert write_xyz(parse_xyz(WATER_XYZ)) == CANONICAL_WATER_XYZ
    assert (write_xyz(parse_xyz(CANONICAL_WATER_XYZ))
            == CANONICAL_WATER_XYZ)
    multi = parse_xyz(MULTI_XYZ)
    assert write_xyz(multi) == CANONICAL_MULTI_XYZ
    assert write_xyz(parse_xyz(CANONICAL_MULTI_XYZ)) == CANONICAL_MULTI_XYZ


def test_write_xyz_emits_a_caller_comment_line():
    out = write_xyz(parse_xyz(WATER_XYZ), comment="water")
    assert out.splitlines()[1] == "water"


def test_write_xyz_accepts_molecule_formula_and_list():
    formula = parse_xyz(WATER_XYZ)[0]
    molecule = formula.nodes[0]
    assert write_xyz(molecule) == CANONICAL_WATER_XYZ
    assert write_xyz(formula) == CANONICAL_WATER_XYZ
    assert write_xyz([molecule, molecule]) == CANONICAL_WATER_XYZ * 2


def test_write_xyz_writes_the_origin_for_atoms_without_coordinates():
    molecule = parse_smiles("CCO").nodes[0]
    out = write_xyz(molecule)
    assert out.splitlines()[0] == "3"
    assert "C 0.000000 0.000000 0.000000\n" in out


def test_write_xyz_rejects_inputs_without_xyz_form():
    with pytest.raises(ParseError, match="at least one"):
        write_xyz([])
    with pytest.raises(ParseError, match="single molecule|no XYZ form"):
        write_xyz(parse_text("H_2O -> H_2O"))


# -- CLI -------------------------------------------------------------------

def test_cli_smiles_grammar_autodetects_reaction_smiles():
    code, out, _ = invoke("convert", "-i", "[CH3:1]O>>[CH3:1]C=O",
                          "--from", "smiles", "-t", "reaction-smiles")
    assert code == 0
    assert out == "[CH3:1]O>>[CH3:1]C=O\n"


@pytest.mark.parametrize("grammar", ["reaction-smiles", "reaction_smiles"])
def test_cli_ingests_reaction_smiles_explicitly(grammar):
    code, out, _ = invoke("convert", "-i", "CCO>O>C=O",
                          "--from", grammar, "-t", "text")
    assert code == 0
    assert out == "C-C-O ->[O] C=O\n"


def test_cli_smarts_accepts_the_subset_and_rejects_query_features():
    code, out, _ = invoke("convert", "-i", "CC(=O)O", "--from", "smarts",
                          "-t", "smiles")
    assert code == 0
    assert out == "CC(=O)O\n"
    code, _, err = invoke("convert", "-i", "*CC", "--from", "smarts",
                          "-t", "text")
    assert code == 1
    assert err.startswith("Parse error: ")
    assert "SMARTS" in err


def test_cli_sdf_multi_record_emits_one_line_per_record(tmp_path):
    sdf = write_sdf([parse_smiles("CCO"), parse_smiles("c1ccccc1")])
    path = tmp_path / "records.sdf"
    path.write_text(sdf)
    code, out, _ = invoke("convert", "-f", str(path), "--from", "sdf",
                          "-t", "smiles")
    assert code == 0
    assert out.splitlines() == ["CCO", "c1ccccc1"]


def test_cli_xyz_ingests_and_re_emits_canonical_xyz():
    code, out, _ = invoke("convert", "-i", "1\nmethane\nC 1.0 2.0 3.0\n",
                          "--from", "xyz", "-t", "xyz")
    assert code == 0
    assert out == "1\n\nC 1.000000 2.000000 3.000000\n"


def test_cli_xyz_multi_record_renders_every_record():
    code, out, _ = invoke("convert", "-i", MULTI_XYZ, "--from", "xyz",
                          "-t", "text")
    assert code == 0
    assert out.splitlines() == [
        "O@(0,0,0.1173)H@(0,0.7572,-0.4692)H@(0,-0.7572,-0.4692)",
        "H@(1,0,0)Cl@(2,0,0)",
    ]


def test_cli_emits_sdf_and_xyz_from_structure_grammars():
    code, sdf, _ = invoke("convert", "-i", "CCO", "--from", "smiles",
                          "-t", "sdf")
    assert code == 0
    assert sdf.startswith("\n  AsciiChem\n")
    assert sdf.endswith("M  END\n$$$$\n")
    code, xyz, _ = invoke("convert", "-i", "CCO", "--from", "smiles",
                          "-t", "xyz")
    assert code == 0
    assert xyz.splitlines()[0] == "3"
