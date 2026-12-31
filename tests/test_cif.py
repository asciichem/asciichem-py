"""CIF import/export (asciichem.cif): the Python mirror of the Ruby
reference specs for the crystal model, plus the CLI contract shapes."""
import io

import pytest

import asciichem
from asciichem import parse_cif, write_cif
from asciichem import cli
from asciichem.model import Atom, Crystal, ParseError, Formula

NACL_CIF = """# sodium chloride (rock salt)
data_NaCl
_cell_length_a 5.640(2)
_cell_length_b 5.640(2)
_cell_length_c 5.640(2)
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F m -3 m'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Na1 Na 0.0000 0.0000 0.0000
Cl1 Cl 0.5000 0.5000 0.5000
"""


def invoke(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


# -- parse ---------------------------------------------------------------

def test_imports_a_nacl_cif_to_crystal_text():
    assert asciichem.text.render(parse_cif(NACL_CIF)) == (
        'crystal[NaCl](a=5.64,b=5.64,c=5.64,alpha=90,beta=90,gamma=90,'
        'sg=F m -3 m){Na@t("Na1")@f(0,0,0) Cl@t("Cl1")@f(0.5,0.5,0.5)}'
    )


def test_reads_a_cod_style_cif_with_extra_tags_and_skipped_loops():
    cif = """data_Al2O3
_audit_creation_method 'from COD 1011012'
_cell_length_a 4.759
_cell_length_b 4.759
_cell_length_c 12.993
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
_space_group_name_H-M_alt 'R -3 c H'
_space_group_IT_number 167
_publ_section_title
;
Corundum
#
;
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z'
'-y, x-y, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Al1 Al 0.00000 0.00000 0.35216 1.0 0.0052
O1 O 0.30624 0.00000 0.25000 1.0 0.0061
"""
    formula = parse_cif(cif)
    crystal = formula.nodes[0]
    assert crystal.name == "Al2O3"
    assert crystal.a == "4.759"
    assert crystal.gamma == "120"
    assert crystal.spacegroup == "R -3 c H"
    assert [atom.element for atom in crystal.atoms] == ["Al", "O"]
    assert crystal.atoms[0].x_fract == 0.0
    assert crystal.atoms[0].z_fract == 0.35216
    assert crystal.atoms[0].atom_title == "Al1"
    assert "crystal[Al2O3](a=4.759,b=4.759,c=12.993," in \
        asciichem.text.render(formula)


def test_falls_back_to_the_it_number_when_no_hm_name_is_present():
    cif = """data_x
_cell_length_a 4
_space_group_IT_number 225
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Cu1 0 0 0
"""
    crystal = parse_cif(cif).nodes[0]
    assert crystal.spacegroup == "225"
    assert crystal.atoms[0].element == "Cu"
    assert crystal.atoms[0].atom_title == "Cu1"


def test_derives_the_element_from_the_label_when_type_symbol_is_absent():
    cif = """data_x
_cell_length_a 5
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
OW1 0.25 0.25 0.25
"""
    assert parse_cif(cif).nodes[0].atoms[0].element == "O"


def test_imports_multiple_data_blocks_as_multiple_crystal_nodes():
    formula = parse_cif("data_A\n_cell_length_a 3\ndata_B\n_cell_length_a 4\n")
    assert [crystal.name for crystal in formula.nodes] == ["A", "B"]
    assert [crystal.a for crystal in formula.nodes] == ["3", "4"]


def test_accepts_an_empty_atom_site_loop_and_just_the_cell():
    cif = ("data_empty\n_cell_length_a 5\nloop_\n_atom_site_label\n"
           "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n")
    crystal = parse_cif(cif).nodes[0]
    assert crystal.atoms == []
    assert crystal.a == "5"


def test_rejects_input_without_a_data_block():
    with pytest.raises(ParseError, match="outside a data_ block"):
        parse_cif("_cell_length_a 5\n")
    with pytest.raises(ParseError, match="no data_ block"):
        parse_cif("")


def test_rejects_an_atom_site_loop_without_fractional_coordinates():
    cif = """data_x
_cell_length_a 5
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_Cartn_x
_atom_site_Cartn_y
_atom_site_Cartn_z
Na1 Na 0 0 0
"""
    with pytest.raises(ParseError, match="_atom_site_fract_x"):
        parse_cif(cif)


def test_rejects_an_invalid_number_with_its_line():
    with pytest.raises(ParseError,
                       match=r'invalid number "5\.6\.4" \(line 2\)'):
        parse_cif("data_x\n_cell_length_a 5.6.4\n")


def test_rejects_a_loop_whose_values_do_not_fill_the_rows():
    cif = """data_x
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Na1 0 0
"""
    with pytest.raises(ParseError, match="do not divide 3 values"):
        parse_cif(cif)


def test_rejects_an_unterminated_quoted_value():
    with pytest.raises(ParseError,
                       match="unterminated quoted value at line 2"):
        parse_cif("data_x\n_cell_length_a '5.64\n")


def test_rejects_an_unterminated_text_field():
    with pytest.raises(ParseError,
                       match="unterminated text field starting at line 3"):
        parse_cif("data_x\n_publ_section_title\n;\nopen text\n")


def test_rejects_a_symbol_that_cannot_yield_an_element():
    cif = """data_x
_cell_length_a 5
loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
12 0 0 0
"""
    with pytest.raises(ParseError,
                       match=r'cannot derive an element symbol from "12"'):
        parse_cif(cif)


def test_rejects_save_frames_clearly():
    with pytest.raises(ParseError,
                       match=r'unsupported CIF construct "save_frame1"'):
        parse_cif("data_x\nsave_frame1\n")


# -- write ---------------------------------------------------------------

def test_writes_minimal_deterministic_cif_that_reimports_to_the_same_model():
    formula = asciichem.parse(
        'crystal[NaCl](a=5.64,b=5.64,c=5.64,alpha=90,beta=90,gamma=90,'
        'sg=Fm-3m){Na@t("Na1")@f(0,0,0) Cl@t("Cl1")@f(0.5,0.5,0.5)}'
    )
    cif = write_cif(formula)
    assert cif == (
        "data_NaCl\n"
        "_cell_length_a 5.64\n_cell_length_b 5.64\n_cell_length_c 5.64\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "_symmetry_space_group_name_H-M Fm-3m\n"
        "loop_\n_atom_site_label\n_atom_site_type_symbol\n"
        "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
        "Na1 Na 0 0 0\nCl1 Cl 0.5 0.5 0.5\n"
    )
    reimported = parse_cif(cif)
    assert asciichem.text.render(reimported) == asciichem.text.render(formula)
    assert reimported.nodes[0] == formula.nodes[0]


def test_generates_labels_for_atoms_without_a_title_and_quotes_spaced_sg():
    crystal = asciichem.parse(
        "crystal[X](a=3,sg=P 21/c){Na@f(0,0,0) O@f(0.25,0.25,0.25)}"
    ).nodes[0]
    cif = write_cif(crystal)
    assert "_symmetry_space_group_name_H-M 'P 21/c'" in cif
    assert "Na1 Na 0 0 0" in cif
    assert "O2 O 0.25 0.25 0.25" in cif
    reimported = parse_cif(cif).nodes[0]
    assert [atom.atom_title for atom in reimported.atoms] == ["Na1", "O2"]
    assert reimported.a == "3"
    assert reimported.spacegroup == "P 21/c"
    assert [atom.x_fract for atom in reimported.atoms] == [0.0, 0.25]


def test_writes_one_block_per_crystal_in_a_formula():
    formula = parse_cif("data_A\n_cell_length_a 3\ndata_B\n_cell_length_a 4\n")
    assert write_cif(formula) == (
        "data_A\n_cell_length_a 3\n\ndata_B\n_cell_length_a 4\n"
    )


def test_rejects_a_formula_without_crystals():
    with pytest.raises(ParseError, match="CIF output needs a crystal"):
        write_cif(asciichem.parse("H_2O"))


def test_rejects_atoms_without_fractional_coordinates():
    crystal = Crystal(name="X", a="3", atoms=[Atom(element="Na")])
    with pytest.raises(ParseError, match="fractional coordinates on atom Na"):
        write_cif(crystal)


# -- CLI -----------------------------------------------------------------

def test_cli_converts_cif_input_to_asciichem_text_with_from_cif():
    code, out, err = invoke("convert", "-i", NACL_CIF, "--from", "cif",
                            "-t", "text")
    assert code == 0, err
    assert out.strip() == (
        'crystal[NaCl](a=5.64,b=5.64,c=5.64,alpha=90,beta=90,gamma=90,'
        'sg=F m -3 m){Na@t("Na1")@f(0,0,0) Cl@t("Cl1")@f(0.5,0.5,0.5)}'
    )


def test_cli_converts_a_crystal_to_cif_with_t_cif():
    code, out, err = invoke(
        "convert", "-i", "crystal[NaCl](a=5.64,sg=Fm-3m){Na@f(0,0,0)}",
        "-t", "cif"
    )
    assert code == 0, err
    assert "data_NaCl\n_cell_length_a 5.64\n" in out
    assert "_symmetry_space_group_name_H-M Fm-3m\n" in out
    assert "Na1 Na 0 0 0" in out


def test_cli_exits_1_with_a_parse_error_for_malformed_cif():
    code, _, err = invoke("convert", "-i", "not a cif", "--from", "cif")
    assert code == 1
    assert err.startswith("Parse error: ")
