"""Biologic expansion and sequence identity (asciichem-ruby#373): the
opt-in expansion of fixed-size polymer, peptide, and nucleic-acid
nodes to a discrete Molecule, the `sequence_sha256` / `helm` identity
fields, and expansion-gated InChI derivation - the Python mirror of
the reference gem's biologic_expansion_spec and the biologic identity
posture."""
import importlib.util

import pytest

from asciichem import ParseError, parse_text
from asciichem.biologic_expansion import (MAX_ATOMS, atom_count, expand)
from asciichem.inchi import biologic_identity, identity_for
from asciichem.model import (AsciiChemError, Atom, Bond, Molecule,
                             NucleicAcid, NucleicBase, Peptide,
                             PeptideResidue, Polymer, PolymerBlock)
from asciichem.smiles import write_smiles


def expand_source(source):
    return expand(parse_text(source).nodes[0])


def _installed_engine():
    if importlib.util.find_spec("chemomer") is not None:
        from asciichem.inchi import ChemomerEngine
        return ChemomerEngine()
    if importlib.util.find_spec("rdkit") is not None:
        from asciichem.inchi import RdkitEngine
        return RdkitEngine()
    return None


def _engine_or_skip():
    engine = _installed_engine()
    if engine is None:
        pytest.skip("no InChI engine extra installed")
    return engine


def _chiral_atoms(molecule):
    return [atom for atom in molecule.nodes
            if isinstance(atom, Atom) and atom.chirality]


# -- peptide expansion ---------------------------------------------------

def test_expands_a_peptide_to_a_stereochemical_molecule():
    molecule = expand_source("peptide{Ala-Gly}")
    assert isinstance(molecule, Molecule)
    assert atom_count(molecule) == 10
    assert [atom.chirality for atom in _chiral_atoms(molecule)] == ["TH2"]
    assert write_smiles(molecule) == "N[CH](C)C(=O)NCC(=O)O"


def test_flips_the_alpha_centre_for_d_residues():
    molecule = expand_source("peptide{D-Ala-Gly}")
    assert atom_count(molecule) == 10
    assert [atom.chirality for atom in _chiral_atoms(molecule)] == ["TH1"]


def test_applies_n_acyl_n_terminal_cap_and_c_terminal_amide_groups():
    molecule = expand_source("peptide(N=Ac,C=NH2){Ala-Gly}")
    assert atom_count(molecule) == 13
    smiles = write_smiles(molecule)
    assert smiles.startswith("N(C(=O)C)")
    assert smiles.endswith("C(=O)N")

    acyl = expand_source("peptide{Ac-Ala-Gly}")
    assert atom_count(acyl) == 13
    assert write_smiles(acyl).startswith("N(C(=O)C)")

    amidated = expand_source("peptide{Ala-Gly-NH2}")
    assert atom_count(amidated) == 10
    assert write_smiles(amidated).endswith("C(=O)N")

    hydrogen_cap = expand_source("peptide(N=H){Ala}")
    assert atom_count(hydrogen_cap) == 6


def test_handles_pro_and_the_sec_pyl_side_chains():
    assert atom_count(expand_source("peptide{Sec-Pyl}")) == 24
    pro = expand_source("peptide{Pro-Ala}")
    assert atom_count(pro) == 13
    assert len(_chiral_atoms(pro)) == 2
    assert write_smiles(pro).startswith("N1CCC")


def test_rejects_unsupported_caps_and_conflicting_n_terminal_acyl_groups():
    with pytest.raises(AsciiChemError, match="unsupported N-terminal cap"):
        expand_source("peptide(N=CH3){Ala}")
    with pytest.raises(AsciiChemError, match="unsupported C-terminal cap"):
        expand_source("peptide(C=CH3){Ala}")
    with pytest.raises(AsciiChemError, match="two N-terminal acyl groups"):
        expand_source("peptide(N=Ac){Ac-Ala}")


def test_rejects_internal_proline_n_acylation_and_suffix_on_non_terminal_residue():
    with pytest.raises(AsciiChemError,
                       match="N-acylation of internal proline"):
        expand_source("peptide{Ala-Ac-Pro-Gly}")
    with pytest.raises(AsciiChemError,
                       match='suffix modifier "NH2" on a non-terminal residue'):
        expand_source("peptide{Ala-NH2-Gly}")


def test_rejects_unknown_residues_and_modifications():
    with pytest.raises(AsciiChemError, match='unknown residue "Xyz"'):
        expand(Peptide(residues=[PeptideResidue(code="Xyz")]))
    with pytest.raises(AsciiChemError, match='unsupported modification "Zz"'):
        expand(Peptide(residues=[PeptideResidue(code="Ala", modification="Zz")]))
    with pytest.raises(AsciiChemError, match="sequence is empty"):
        expand(Peptide(residues=[]))


def test_rejects_a_peptide_atom_cap_overflow():
    node = Peptide(residues=[PeptideResidue(code="Ala") for _ in range(300)])
    with pytest.raises(AsciiChemError, match="exceed the atom cap"):
        expand(node)


# -- nucleic-acid expansion -------------------------------------------------

def test_expands_dna_and_rna_sequences_to_phosphodiester_molecules():
    dna = expand_source("nucleic[DNA]{A-G}")
    assert isinstance(dna, Molecule)
    assert atom_count(dna) == 40
    assert "P(O)(=O)" in write_smiles(dna)

    rna = expand_source("nucleic[RNA]{A-U}")
    assert isinstance(rna, Molecule)
    assert atom_count(rna) == 39
    assert "P(O)(=O)" in write_smiles(rna)


def test_rejects_modified_bases_and_unsupported_caps():
    with pytest.raises(AsciiChemError, match="modified base"):
        expand_source("nucleic[RNA]{A-U(m)}")
    with pytest.raises(AsciiChemError, match="unsupported N-terminal cap"):
        expand_source("nucleic[DNA](N=H){A-G}")
    with pytest.raises(AsciiChemError, match="unsupported C-terminal cap"):
        expand_source("nucleic[DNA](C=NH2){A-G}")


def test_rejects_unknown_nucleic_acid_kinds_and_bases():
    with pytest.raises(AsciiChemError, match='unknown kind "PNA"'):
        expand(NucleicAcid(kind="PNA", bases=[NucleicBase(code="A")]))
    with pytest.raises(AsciiChemError, match='base "U" is not allowed in DNA'):
        expand(NucleicAcid(kind="DNA", bases=[NucleicBase(code="U")]))
    with pytest.raises(AsciiChemError, match="sequence is empty"):
        expand(NucleicAcid(kind="DNA", bases=[]))


def test_rejects_a_nucleic_acid_atom_cap_overflow_before_building_the_chain():
    bases = [NucleicBase(code="A") for _ in range(30)]
    node = NucleicAcid(kind="DNA", bases=bases)
    with pytest.raises(AsciiChemError, match="exceed the atom cap"):
        expand(node)


# -- polymer expansion -------------------------------------------------------

def test_expands_a_fixed_n_single_block_polymer_between_head_and_tail_caps():
    assert write_smiles(expand_source(
        "polymer[PE](n=2,head=H,tail=H){CH_2-CH_2}")) == "CCCC"
    assert write_smiles(expand_source(
        "polymer[PVC](n=2){CH_2-CH(Cl)}")) == "CC(Cl)CCCl"
    assert write_smiles(expand_source(
        "polymer[PE](n=2,head=CH_3,tail=OH){CH_2-CH_2}")) == "CCCCCO"


def test_rejects_unknown_n_block_polymers_and_non_finite_degrees():
    with pytest.raises(AsciiChemError, match="degree of polymerization"):
        expand_source("polymer[PE](n=unknown){CH_2-CH_2}")
    with pytest.raises(AsciiChemError, match="degree of polymerization"):
        expand_source("polymer[PE](n=0){CH_2-CH_2}")
    block = ("polymer[PS-b-PMMA](n=2){block[PS](n=1){CH_2-CH_2} . "
             "block[PMMA](n=1){CH_2-CH_2}}")
    with pytest.raises(AsciiChemError,
                       match="only a single plain repeat-unit block"):
        expand_source(block)


def test_rejects_formula_compressed_repeat_unit_atoms():
    with pytest.raises(AsciiChemError, match=r"formula-compressed atom C_6"):
        expand_source("polymer[PS](n=2){CH_2-CH(C_6H_5)}")


def test_rejects_annotated_repeat_unit_atoms_such_as_ring_closures():
    with pytest.raises(AsciiChemError, match="annotated atom C"):
        expand_source("polymer[CP](n=2){C1-C-C1}")


@pytest.mark.parametrize("atom", [
    Atom("C", isotope="14"),
    Atom("C", atomic_number="6"),
    Atom("C", superscript="+"),
    Atom("C", hydrogens=4),
    Atom("C", atom_map="1"),
    Atom("C", chirality="TH1"),
    Atom("C", atom_parity="odd"),
])
def test_rejects_every_annotated_repeat_unit_atom_field(atom):
    with pytest.raises(AsciiChemError, match="annotated atom C"):
        expand(Polymer(params={"n": "2"}, blocks=[PolymerBlock(
            nodes=[atom])]))


def test_rejects_an_n_beyond_the_atom_cap():
    with pytest.raises(AsciiChemError, match="exceeds the atom cap"):
        expand_source("polymer[PE](n=1000){CH_2-CH_2}")


def test_rejects_a_body_whose_expanded_structure_exceeds_the_atom_cap():
    with pytest.raises(AsciiChemError, match="atom cap"):
        expand_source("polymer[PE](n=200){CH_2-CH_2}")


def test_rejects_a_final_structure_over_the_atom_cap_from_caps():
    with pytest.raises(AsciiChemError, match="257 atoms"):
        expand_source("polymer[PE](n=128,head=CH_4,tail=H){CH_2-CH_2}")


def test_rejects_empty_and_non_plain_polymer_models():
    with pytest.raises(AsciiChemError, match="repeat unit is empty"):
        expand(Polymer(params={"n": "2"},
                       blocks=[PolymerBlock(nodes=[])]))
    with pytest.raises(AsciiChemError,
                       match="only a single plain repeat-unit block"):
        expand(Polymer(params={"n": "2"}, blocks=[]))
    with pytest.raises(AsciiChemError,
                       match="only a single plain repeat-unit block"):
        expand(Polymer(params={"n": "2"}, blocks=[
            PolymerBlock(name="PS", nodes=[Atom("C")])]))


def test_rejects_unsupported_repeat_unit_groups():
    with pytest.raises(AsciiChemError, match="grouped multiplicity"):
        expand_source("polymer[PE](n=2){(CH_2)_2}")
    with pytest.raises(AsciiChemError,
                       match="only parenthesised branches are supported"):
        expand_source("polymer[PE](n=2){[CH_2]}")


def test_rejects_unsupported_bonds_and_repeat_unit_shapes():
    with pytest.raises(AsciiChemError, match="unsupported bond kind :wedge"):
        expand(Polymer(params={"n": "2"}, blocks=[PolymerBlock(
            nodes=[Atom("C"), Bond("wedge"), Atom("C")])]))
    with pytest.raises(AsciiChemError, match="two bond tokens in a row"):
        expand(Polymer(params={"n": "2"}, blocks=[PolymerBlock(
            nodes=[Atom("C"), Bond("single"), Bond("single"), Atom("C")])]))
    with pytest.raises(AsciiChemError, match="dangling bond token"):
        expand(Polymer(params={"n": "2"}, blocks=[PolymerBlock(
            nodes=[Atom("C"), Bond("single")])]))
    with pytest.raises(AsciiChemError,
                       match="adjacent atoms without an explicit bond token"):
        expand(Polymer(params={"n": "2"}, blocks=[PolymerBlock(
            nodes=[Atom("C"), Atom("C")])]))
    with pytest.raises(AsciiChemError,
                       match="hydrogen fragment has no attachment atom"):
        expand(Polymer(params={"n": "2"}, blocks=[PolymerBlock(
            nodes=[Atom("H", subscript="2")])]))
    with pytest.raises(AsciiChemError, match="annotated atom C is not supported"):
        expand(Polymer(params={"n": "2"}, blocks=[PolymerBlock(
            nodes=[Atom("C"), Bond("single"), Atom("C", charge="+")])]))
    with pytest.raises(AsciiChemError, match="unsupported node"):
        expand_source("polymer[PE](n=2){C`x^2`}")


# -- sequence identity --------------------------------------------------------

def test_sequence_identity_for_biologics_without_an_engine():
    peptide = parse_text("peptide(direction=N->C){Ala-Gly}").nodes[0]
    identity = identity_for(peptide)
    assert identity.sequence_sha256 == \
        "52fd2646260d209599bc94ac74603595599a3ce08b3a925f7a3efc190a3ea7ed"
    assert identity.helm == "PEPTIDE1{A.G}$$$$V2.0"
    assert identity.inchi is None

    nucleic = parse_text("nucleic[DNA](direction=5->3){A-G-C-T}").nodes[0]
    identity = identity_for(nucleic)
    assert identity.sequence_sha256 == \
        "8a92727d75b48ddb09eafc7a7e8e0834f7c175367c80a5cf9ac5a95d7ef43c08"
    assert identity.helm == "DNA1{d(A)P.d(G)P.d(C)P.d(T)P}$$$$V2.0"

    polymer = parse_text("polymer[PE](n=10){CH_2-CH_2}").nodes[0]
    identity = identity_for(polymer)
    assert identity.sequence_sha256 == \
        "61d136f2323796a6ce9e88803f48b2a42ad792f8e429feac91a7027300f885c6"
    assert identity.helm is None


def test_biologic_identity_api_matches_identity_for():
    node = parse_text("peptide(direction=N->C){Ala-Gly}").nodes[0]
    assert biologic_identity(node) == identity_for(node)


def test_expand_identity_derives_the_recorded_peptide_inchi():
    engine = _engine_or_skip()
    node = parse_text("peptide(direction=N->C){Ala-Gly}").nodes[0]
    identity = identity_for(node, engine=engine, expand=True)
    assert identity.inchi == (
        "InChI=1S/C5H10N2O3/c1-3(6)5(10)7-2-4(8)9/"
        "h3H,2,6H2,1H3,(H,7,10)(H,8,9)/t3-/m0/s1"
    )
    assert identity.inchikey == "CXISPYVYMQWFLE-VKHMYHEASA-N"
    assert identity.helm == "PEPTIDE1{A.G}$$$$V2.0"
    assert len(identity.sequence_sha256) == 64

    d_node = parse_text("peptide(direction=N->C){D-Ala-Gly}").nodes[0]
    d_identity = identity_for(d_node, engine=engine, expand=True)
    assert d_identity.inchikey == "CXISPYVYMQWFLE-GSVOUGTGSA-N"


def test_expand_identity_derives_the_recorded_polymer_inchi():
    engine = _engine_or_skip()
    node = parse_text(
        "polymer[PE](n=2,head=H,tail=H){CH_2-CH_2}").nodes[0]
    identity = identity_for(node, engine=engine, expand=True)
    assert identity.inchi == "InChI=1S/C4H10/c1-3-4-2/h3-4H2,1-2H3"
    assert identity.inchikey == "IJDNQMDRQITEOD-UHFFFAOYSA-N"
    assert identity.helm is None


def test_expand_identity_derives_a_nucleic_acid_inchi():
    engine = _engine_or_skip()
    node = parse_text("nucleic[DNA](direction=5->3){A-G}").nodes[0]
    identity = identity_for(node, engine=engine, expand=True)
    assert identity.inchi is not None
    assert identity.inchi.startswith("InChI=1S/")
    assert identity.inchikey is not None
    assert len(identity.inchikey) == 27
    assert identity.helm == "DNA1{d(A)P.d(G)P}$$$$V2.0"


def test_expand_identity_rejects_an_unexpandable_biologic():
    node = parse_text("nucleic[RNA]{A-U(m)}").nodes[0]
    with pytest.raises(AsciiChemError, match="modified base"):
        identity_for(node, expand=True)

    node = parse_text("polymer[PE](n=unknown){CH_2-CH_2}").nodes[0]
    with pytest.raises(AsciiChemError, match="degree of polymerization"):
        identity_for(node, expand=True)


def test_graph_expansion_never_mutates_the_source_node():
    node = parse_text("peptide(direction=N->C){Ala-Gly}").nodes[0]
    before = list(node.residues)
    expand(node)
    assert node.residues == before
    assert node.n_cap is None
    assert node.c_cap is None


def test_max_atoms_is_documented_at_256():
    assert MAX_ATOMS == 256
