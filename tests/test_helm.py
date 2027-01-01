"""HELM ingest and egress (asciichem-ruby#353, #374): the supported
subset, positioned rejections, canonical write, the `parse_helm`
convenience, and the CLI's `--from helm` / `-t helm` surface - the
Python mirror of the reference gem's helm_spec."""
import io

import pytest

from asciichem import FormatError, ParseError, cli, parse_helm, parse_text
from asciichem import helm
from asciichem.model import (Formula, NucleicAcid, NucleicBase, Peptide,
                             PeptideResidue)
from asciichem.text import render


def invoke(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


# -- peptide ingest -----------------------------------------------------------

def test_parses_three_letter_helm_peptide_monomers_into_a_peptide_node():
    formula = helm.parse("PEPTIDE1{His.Ser.Gln}$$$$V2.0")
    node = formula.nodes[0]
    assert isinstance(node, Peptide)
    assert node.name is None
    assert node.direction == "N->C"
    assert node.n_cap is None
    assert node.c_cap is None
    assert [residue.code for residue in node.residues] == ["His", "Ser", "Gln"]
    assert [residue.modification for residue in node.residues] == [None, None, None]
    assert render(formula) == "peptide(direction=N->C){His-Ser-Gln}"


def test_maps_the_20_standard_one_letter_codes_to_three_letter_codes():
    source = "PEPTIDE1{A.R.N.D.C.Q.E.G.H.I.L.K.M.F.P.S.T.W.Y.V}$$$$V2.0"
    expected = ["Ala", "Arg", "Asn", "Asp", "Cys", "Gln", "Glu", "Gly",
                "His", "Ile", "Leu", "Lys", "Met", "Phe", "Pro", "Ser",
                "Thr", "Trp", "Tyr", "Val"]
    node = helm.parse(source).nodes[0]
    assert [residue.code for residue in node.residues] == expected


def test_maps_the_one_letter_codes_u_and_o_to_sec_and_pyl():
    node = helm.parse("PEPTIDE1{U.O}$$$$V2.0").nodes[0]
    assert [residue.code for residue in node.residues] == ["Sec", "Pyl"]
    assert [residue.modification for residue in node.residues] == [None, None]


def test_maps_dx_d_residues_to_the_d_modification():
    node = helm.parse("PEPTIDE1{[dA].G.[dS]}$$$$V2.0").nodes[0]
    assert [residue.code for residue in node.residues] == ["Ala", "Gly", "Ser"]
    assert [residue.modification for residue in node.residues] == ["D", None, "D"]


def test_parses_bracketed_prefix_and_suffix_residue_modifications():
    node = helm.parse("PEPTIDE1{[Ac-Ala].G.[Ser-NH2]}$$$$V2.0").nodes[0]
    assert [residue.code for residue in node.residues] == ["Ala", "Gly", "Ser"]
    assert [residue.modification for residue in node.residues] == ["Ac", None, "NH2"]


def test_parses_generic_terminal_caps_and_the_ac_am_aliases():
    node = helm.parse("PEPTIDE1{[N=Ac].A.G.[C=NH2]}$$$$V2.0").nodes[0]
    assert node.n_cap == "Ac"
    assert node.c_cap == "NH2"

    node = helm.parse("PEPTIDE1{[ac].A.G.[am]}$$$$V2.0").nodes[0]
    assert node.n_cap == "Ac"
    assert node.c_cap == "NH2"


def test_parses_a_bracketed_modification_with_terminal_caps():
    node = helm.parse("PEPTIDE1{[N=Boc].[D-Ala].G.[C=OH]}$$$$V2.0").nodes[0]
    assert node.n_cap == "Boc"
    assert node.c_cap == "OH"
    assert [residue.code for residue in node.residues] == ["Ala", "Gly"]
    assert [residue.modification for residue in node.residues] == ["D", None]


def test_accepts_a_trailing_newline_after_the_version_header():
    node = helm.parse("PEPTIDE1{H.S}$$$$V2.0\n").nodes[0]
    assert [residue.code for residue in node.residues] == ["His", "Ser"]


# -- nucleic-acid ingest ------------------------------------------------------

def test_parses_a_dna_helm_polymer_with_dbp_monomers():
    node = helm.parse("DNA1{d(A)P.d(G)P.d(C)P.d(T)P}$$$$V2.0").nodes[0]
    assert isinstance(node, NucleicAcid)
    assert node.kind == "DNA"
    assert node.direction == "5->3"
    assert [base.code for base in node.bases] == ["A", "G", "C", "T"]
    assert [base.modification for base in node.bases] == [None, None, None, None]


def test_parses_a_dna_helm_polymer_with_bare_base_letters():
    node = helm.parse("DNA1{A.G.C.T}$$$$V2.0").nodes[0]
    assert node.kind == "DNA"
    assert [base.code for base in node.bases] == ["A", "G", "C", "T"]


def test_parses_an_rna_helm_polymer_with_rbp_monomers():
    node = helm.parse("RNA1{R(A)P.R(U)P}$$$$V2.0").nodes[0]
    assert node.kind == "RNA"
    assert [base.code for base in node.bases] == ["A", "U"]


def test_parses_an_rna_helm_polymer_with_bare_base_letters():
    node = helm.parse("RNA1{A.U.G.C}$$$$V2.0").nodes[0]
    assert node.kind == "RNA"
    assert [base.code for base in node.bases] == ["A", "U", "G", "C"]


def test_accepts_monomers_without_the_optional_p():
    node = helm.parse("DNA1{d(A).d(T)}$$$$V2.0").nodes[0]
    assert [base.code for base in node.bases] == ["A", "T"]


def test_parses_modified_bases_inside_the_sugar_parentheses():
    node = helm.parse("RNA1{R(A)P.R(U(m))P.R(C(m6A))P}$$$$V2.0").nodes[0]
    assert [base.code for base in node.bases] == ["A", "U", "C"]
    assert [base.modification for base in node.bases] == [None, "m", "m6A"]


def test_parses_bare_modified_base_letters():
    node = helm.parse("DNA1{A.C(m5C)}$$$$V2.0").nodes[0]
    assert [base.code for base in node.bases] == ["A", "C"]
    assert [base.modification for base in node.bases] == [None, "m5C"]


def test_parses_nucleic_acid_terminal_caps():
    node = helm.parse("DNA1{[N=OH].d(A)P.d(T)P.[C=OH]}$$$$V2.0").nodes[0]
    assert node.n_cap == "OH"
    assert node.c_cap == "OH"
    assert [base.code for base in node.bases] == ["A", "T"]


# -- write --------------------------------------------------------------------

def test_emits_canonical_one_letter_helm_for_a_peptide_formula():
    formula = parse_text("peptide(direction=N->C){His-Ser-Gln}")
    assert helm.write(formula) == "PEPTIDE1{H.S.Q}$$$$V2.0"


def test_emits_canonical_helm_for_a_bare_peptide_node():
    node = parse_text("peptide{Ala-Gly}").nodes[0]
    assert helm.write(node) == "PEPTIDE1{A.G}$$$$V2.0"


def test_emits_sec_and_pyl_as_one_letter_helm_monomers():
    formula = parse_text("peptide{Sec-Pyl}")
    assert helm.write(formula) == "PEPTIDE1{U.O}$$$$V2.0"


def test_emits_canonical_dna_helm_with_dbp_monomers():
    formula = parse_text("nucleic[DNA](direction=5->3){A-G-C-T}")
    assert helm.write(formula) == "DNA1{d(A)P.d(G)P.d(C)P.d(T)P}$$$$V2.0"


def test_emits_canonical_rna_helm_with_rbp_monomers():
    formula = parse_text("nucleic[RNA](direction=5->3){A-U-G}")
    assert helm.write(formula) == "RNA1{R(A)P.R(U)P.R(G)P}$$$$V2.0"


@pytest.mark.parametrize("source", [
    "PEPTIDE1{H.S.Q}$$$$V2.0",
    "PEPTIDE1{[N=Ac].[dA].G.[Ser-NH2].[C=OH]}$$$$V2.0",
    "DNA1{[N=OH].d(A)P.d(G)P.d(C(m5C))P.[C=OH]}$$$$V2.0",
    "RNA1{R(A)P.R(U(m))P.R(G)P}$$$$V2.0",
])
def test_round_trips_writes_back_through_parse(source):
    assert helm.write(helm.parse(source)) == source


def test_emits_a_reversed_peptide_direction_in_chemical_n_to_c_order():
    formula = parse_text("peptide(direction=C->N){Ala-Gly}")
    helm_text = helm.write(formula)
    assert helm_text == "PEPTIDE1{G.A}$$$$V2.0"
    back = helm.parse(helm_text).nodes[0]
    assert back.direction == "N->C"
    assert [residue.code for residue in back.residues] == ["Gly", "Ala"]


def test_emits_peptide_terminal_caps_as_generic_cap_tokens():
    formula = parse_text("peptide(direction=N->C,N=Ac){Ala}")
    assert helm.write(formula) == "PEPTIDE1{[N=Ac].A}$$$$V2.0"

    formula = parse_text("peptide(direction=N->C,N=H,C=OH){Ala}")
    assert helm.write(formula) == "PEPTIDE1{[N=H].A.[C=OH]}$$$$V2.0"


def test_emits_peptide_modifications_in_their_bracketed_forms():
    assert helm.write(parse_text("peptide(direction=N->C){D-Ala}")) \
        == "PEPTIDE1{[dA]}$$$$V2.0"
    assert helm.write(parse_text(
        "peptide(direction=N->C){Ac-Ala-Gly-Ala-NH2}")) \
        == "PEPTIDE1{[Ac-Ala].G.[Ala-NH2]}$$$$V2.0"


def test_emits_a_reversed_nucleic_acid_direction_in_chemical_5_to_3_order():
    formula = parse_text("nucleic[DNA](direction=3->5){A-G-C-T}")
    helm_text = helm.write(formula)
    assert helm_text == "DNA1{d(T)P.d(C)P.d(G)P.d(A)P}$$$$V2.0"
    back = helm.parse(helm_text).nodes[0]
    assert back.direction == "5->3"
    assert [base.code for base in back.bases] == ["T", "C", "G", "A"]


def test_emits_nucleic_acid_terminal_caps_as_generic_cap_tokens():
    formula = parse_text("nucleic[DNA](direction=5->3,N=OH){A-G}")
    assert helm.write(formula) == "DNA1{[N=OH].d(A)P.d(G)P}$$$$V2.0"


def test_emits_nucleic_acid_modifications_inside_the_sugar_parentheses():
    formula = parse_text("nucleic[RNA](direction=5->3){A-U(m)}")
    assert helm.write(formula) == "RNA1{R(A)P.R(U(m))P}$$$$V2.0"


def test_round_trips_a_peptide_with_caps_and_modifications():
    source = "peptide(direction=N->C,N=Boc,C=NH2){Ac-Ala-Gly-Ser-OH}"
    helm_text = helm.write(parse_text(source))
    assert helm_text == \
        "PEPTIDE1{[N=Boc].[Ac-Ala].G.[Ser-OH].[C=NH2]}$$$$V2.0"
    assert render(helm.parse(helm_text)) == source


def test_rejects_a_residue_without_a_one_letter_code():
    node = Peptide(direction="N->C",
                   residues=[PeptideResidue(code="Xyz")])
    with pytest.raises(FormatError,
                       match='no one-letter code for peptide residue "Xyz"'):
        helm.write(Formula(nodes=[node]))


def test_rejects_an_unknown_peptide_modification():
    node = Peptide(direction="N->C",
                   residues=[PeptideResidue(code="Ala", modification="Zz")])
    with pytest.raises(FormatError,
                       match='cannot express peptide modification "Zz"'):
        helm.write(Formula(nodes=[node]))


def test_rejects_a_terminal_cap_with_forbidden_characters():
    node = Peptide(direction="N->C", n_cap="A B",
                   residues=[PeptideResidue(code="Ala")])
    with pytest.raises(FormatError,
                       match="cannot express terminal cap"):
        helm.write(Formula(nodes=[node]))


def test_rejects_a_base_outside_the_kinds_alphabet():
    node = NucleicAcid(kind="DNA", direction="5->3",
                       bases=[NucleicBase(code="U")])
    with pytest.raises(FormatError, match='cannot express base "U" in a DNA sequence'):
        helm.write(Formula(nodes=[node]))


@pytest.mark.parametrize("modification", ["m 5", "m.5", "m(5)"])
def test_rejects_nucleic_acid_modifications_with_forbidden_characters(modification):
    formula = parse_text("nucleic[DNA](direction=5->3){A-G}")
    formula.nodes[0].bases[0].modification = modification
    with pytest.raises(FormatError,
                       match="cannot express nucleic-acid modification"):
        helm.write(formula)


def test_rejects_an_empty_sequence():
    node = Peptide(direction="N->C", residues=[])
    with pytest.raises(FormatError, match="at least one peptide residue"):
        helm.write(Formula(nodes=[node]))


def test_rejects_a_formula_with_more_than_one_node():
    formula = parse_text("peptide{Ala} peptide{Gly}")
    with pytest.raises(FormatError,
                       match="exactly one peptide or nucleic-acid node, got 2"):
        helm.write(formula)


def test_rejects_a_non_biologic_node():
    formula = parse_text("H_2O")
    with pytest.raises(FormatError,
                       match="supports a peptide or nucleic-acid node"):
        helm.write(formula)


def test_rejects_an_unknown_nucleic_acid_kind():
    node = NucleicAcid(kind="PNA", direction="5->3",
                       bases=[NucleicBase(code="A")])
    with pytest.raises(FormatError,
                       match='no nucleic-acid kind "PNA"'):
        helm.write(Formula(nodes=[node]))


def test_rejects_an_empty_nucleic_acid_sequence():
    node = NucleicAcid(kind="DNA", direction="5->3", bases=[])
    with pytest.raises(FormatError, match="at least one nucleic-acid base"):
        helm.write(Formula(nodes=[node]))


# -- positioned rejections -----------------------------------------------------

@pytest.mark.parametrize("source,pattern", [
    ("PEPTIDE1{H.S}",
     r"offset \d+.*missing the \$\$\$\$ version terminator"),
    ("PEPTIDE1{H.S}$$$$V2.1",
     r'offset 17.*unsupported HELM version "V2.1"'),
    ("PEPTIDE1{H}|PEPTIDE2{S}$$$$V2.0",
     r"offset 11.*only a single HELM polymer section"),
    ("CHEM1{C}$$$$V2.0",
     r'offset 0.*unsupported HELM polymer "CHEM1"'),
    ("PEPTIDE2{H.S}$$$$V2.0",
     r'unsupported HELM polymer "PEPTIDE2"'),
    ("PEPTIDE1{H.X}$$$$V2.0",
     r'offset 11.*unknown HELM peptide monomer "X"'),
    ("PEPTIDE1{[dB]}$$$$V2.0",
     r'offset 9.*unknown D-residue "\[dB\]"'),
    ("PEPTIDE1{[Xyz].A}$$$$V2.0",
     r'offset 9.*unsupported HELM peptide monomer "\[Xyz\]"'),
    ("PEPTIDE1{[Ac-Xyz]}$$$$V2.0",
     r"offset 9.*unsupported HELM peptide monomer"),
    ("PEPTIDE1{A.[N=Ac].G}$$$$V2.0",
     r"offset 11.*must be the first monomer"),
    ("PEPTIDE1{[C=OH].A}$$$$V2.0",
     r"offset 9.*must be the last monomer"),
    ("PEPTIDE1{[ac].A.[ac]}$$$$V2.0",
     r'offset 16.*N-terminal cap "\[ac\]" must be the first monomer'),
    ("PEPTIDE1{[N=Ac]}$$$$V2.0",
     r"offset 9.*contains no residues"),
    ("PEPTIDE1{[N=Ac].[C=OH]}$$$$V2.0",
     r"offset 9.*contains no residues"),
    ("DNA1{[N=OH]}$$$$V2.0",
     r"offset 5.*contains no monomers"),
    ("RNA1{d(A)}$$$$V2.0",
     r"offset 5.*uses the wrong sugar"),
    ("DNA1{d(A)P.d(U)P}$$$$V2.0",
     r"offset 11.*mixed alphabets.*DNA accepts A, C, G, T"),
    ("RNA1{R(T)}$$$$V2.0",
     r"offset 5.*mixed alphabets.*RNA accepts A, C, G, U"),
    ("DNA1{x(A)}$$$$V2.0",
     r'offset 5.*unsupported HELM DNA1 monomer "x\(A\)"'),
    ("DNA1{d(C(m 6))P}$$$$V2.0",
     r'offset 5.*HELM DNA1 base modification "m 6" must not contain whitespace'),
    ("RNA1{R(A(m 6))P}$$$$V2.0",
     r'offset 5.*HELM RNA1 base modification "m 6" must not contain whitespace'),
    ("DNA1{d(C(m.6))P}$$$$V2.0",
     r'offset 5.*unsupported HELM DNA1 monomer "d\(C\(m"'),
    ("PEPTIDE1{}$$$$V2.0",
     r"offset 9.*contains no monomers"),
    ("PEPTIDE1{H..S}$$$$V2.0",
     r"offset 11.*empty HELM peptide monomer"),
    ("PEPTIDE1{H. S}$$$$V2.0",
     r"whitespace is not allowed"),
    ("PEPTIDE1{H.S$$$$V2.0",
     r"missing '\}'"),
    ("PEPTIDE1{H}G$$$$V2.0",
     r"unexpected content after the HELM polymer body"),
])
def test_positioned_rejections(source, pattern):
    with pytest.raises(ParseError, match=pattern):
        helm.parse(source)


# -- parse_helm convenience ----------------------------------------------------

def test_parse_helm_routes_through_helm_parse():
    assert render(parse_helm("PEPTIDE1{H.S}$$$$V2.0")) \
        == "peptide(direction=N->C){His-Ser}"


# -- CLI ingest and egress -----------------------------------------------------

def test_cli_ingests_helm_with_from_helm():
    code, out, err = invoke("convert", "-i", "PEPTIDE1{His.Ser.Gln}$$$$V2.0",
                            "--from", "helm", "-t", "text")
    assert code == 0, err
    assert out.strip() == "peptide(direction=N->C){His-Ser-Gln}"


def test_cli_ingests_nucleic_helm_with_from_helm():
    code, out, err = invoke("convert", "-i", "DNA1{d(A)P.d(G)P}$$$$V2.0",
                            "--from", "helm", "-t", "text")
    assert code == 0, err
    assert out.strip() == "nucleic(direction=5->3){A-G}"


def test_cli_ingests_modified_helm_peptide_with_caps():
    code, out, err = invoke("convert", "-i",
                            "PEPTIDE1{[N=Ac].[dA].[Ser-NH2].[C=OH]}$$$$V2.0",
                            "--from", "helm", "-t", "text")
    assert code == 0, err
    assert out.strip() == "peptide(direction=N->C,N=Ac,C=OH){D-Ala-Ser-NH2}"


def test_cli_ingests_modified_helm_nucleic_acid():
    code, out, err = invoke("convert", "-i", "RNA1{R(A)P.R(U(m))P}$$$$V2.0",
                            "--from", "helm", "-t", "text")
    assert code == 0, err
    assert out.strip() == "nucleic(direction=5->3){A-U(m)}"


def test_cli_emits_helm_with_t_helm():
    code, out, err = invoke("convert", "-i", "peptide(direction=N->C){His-Ser}",
                            "-t", "helm")
    assert code == 0, err
    assert out.strip() == "PEPTIDE1{H.S}$$$$V2.0"


def test_cli_emits_nucleic_helm_with_t_helm():
    code, out, err = invoke("convert", "-i", "nucleic[DNA](direction=5->3){A-G-C-T}",
                            "-t", "helm")
    assert code == 0, err
    assert out.strip() == "DNA1{d(A)P.d(G)P.d(C)P.d(T)P}$$$$V2.0"


def test_cli_emits_reversed_and_modified_peptide_helm():
    code, out, err = invoke("convert", "-i",
                            "peptide(direction=C->N,N=Ac,C=NH2){Ala-Gly}",
                            "-t", "helm")
    assert code == 0, err
    assert out.strip() == "PEPTIDE1{[N=Ac].G.A.[C=NH2]}$$$$V2.0"


def test_cli_emits_modified_nucleic_acid_helm():
    code, out, err = invoke("convert", "-i",
                            "nucleic[DNA](direction=3->5,N=OH,C=OH){A-G-C(m5C)}",
                            "-t", "helm")
    assert code == 0, err
    assert out.strip() == \
        "DNA1{[N=OH].d(C(m5C))P.d(G)P.d(A)P.[C=OH]}$$$$V2.0"


def test_cli_round_trips_helm_through_helm():
    code, out, err = invoke("convert", "-i", "PEPTIDE1{His.Ser.Gln}$$$$V2.0",
                            "--from", "helm", "-t", "helm")
    assert code == 0, err
    assert out.strip() == "PEPTIDE1{H.S.Q}$$$$V2.0"


def test_cli_exits_1_on_malformed_helm_with_from_helm():
    code, _, err = invoke("convert", "-i", "PEPTIDE1{X}$$$$V2.0",
                          "--from", "helm")
    assert code == 1
    assert err.startswith("Parse error: ")


def test_cli_exits_2_on_unsupported_helm_egress_with_t_helm():
    code, _, err = invoke("convert", "-i", "H_2O", "-t", "helm")
    assert code == 2
    assert err.startswith("Format error: ")
