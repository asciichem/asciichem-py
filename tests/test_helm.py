"""HELM ingest and egress (asciichem-ruby#353): the supported minimal
subset, positioned rejections, canonical write, the `parse_helm`
convenience, and the CLI's `--from helm` / `-t helm` surface - the
Python mirror of the reference gem's helm_spec."""
import io

import pytest

from asciichem import FormatError, ParseError, cli, parse_helm, parse_text
from asciichem import helm
from asciichem.model import Formula, NucleicAcid, NucleicBase, Peptide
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


def test_maps_dx_d_residues_to_the_d_modification():
    node = helm.parse("PEPTIDE1{[dA].G.[dS]}$$$$V2.0").nodes[0]
    assert [residue.code for residue in node.residues] == ["Ala", "Gly", "Ser"]
    assert [residue.modification for residue in node.residues] == ["D", None, "D"]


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


# -- write --------------------------------------------------------------------

def test_emits_canonical_one_letter_helm_for_a_peptide_formula():
    formula = parse_text("peptide(direction=N->C){His-Ser-Gln}")
    assert helm.write(formula) == "PEPTIDE1{H.S.Q}$$$$V2.0"


def test_emits_canonical_helm_for_a_bare_peptide_node():
    node = parse_text("peptide{Ala-Gly}").nodes[0]
    assert helm.write(node) == "PEPTIDE1{A.G}$$$$V2.0"


def test_emits_canonical_dna_helm_with_dbp_monomers():
    formula = parse_text("nucleic[DNA](direction=5->3){A-G-C-T}")
    assert helm.write(formula) == "DNA1{d(A)P.d(G)P.d(C)P.d(T)P}$$$$V2.0"


def test_emits_canonical_rna_helm_with_rbp_monomers():
    formula = parse_text("nucleic[RNA](direction=5->3){A-U-G}")
    assert helm.write(formula) == "RNA1{R(A)P.R(U)P.R(G)P}$$$$V2.0"


@pytest.mark.parametrize("source", [
    "PEPTIDE1{H.S.Q}$$$$V2.0",
    "DNA1{d(A)P.d(G)P.d(C)P.d(T)P}$$$$V2.0",
    "RNA1{R(A)P.R(U)P.R(G)P}$$$$V2.0",
])
def test_round_trips_writes_back_through_parse(source):
    assert helm.write(helm.parse(source)) == source


def test_rejects_a_reversed_peptide_direction():
    formula = parse_text("peptide(direction=C->N){Ala-Gly}")
    with pytest.raises(FormatError,
                       match=r'cannot express peptide direction "C->N" \(only N->C\)'):
        helm.write(formula)


def test_rejects_peptide_terminal_caps():
    formula = parse_text("peptide(direction=N->C,N=Ac){Ala}")
    with pytest.raises(FormatError, match="cannot express peptide terminal caps"):
        helm.write(formula)


def test_rejects_peptide_modifications():
    formula = parse_text("peptide(direction=N->C){D-Ala}")
    with pytest.raises(FormatError, match='cannot express peptide modification "D"'):
        helm.write(formula)


def test_rejects_a_residue_without_a_one_letter_code():
    formula = parse_text("peptide(direction=N->C){Sec}")
    with pytest.raises(FormatError,
                       match='no one-letter code for peptide residue "Sec"'):
        helm.write(formula)


def test_rejects_a_reversed_nucleic_acid_direction():
    formula = parse_text("nucleic[DNA](direction=3->5){A-G-C-T}")
    with pytest.raises(FormatError,
                       match=r'cannot express nucleic-acid direction "3->5" \(only 5->3\)'):
        helm.write(formula)


def test_rejects_nucleic_acid_terminal_caps():
    formula = parse_text("nucleic[DNA](direction=5->3,N=OH){A-G}")
    with pytest.raises(FormatError, match="cannot express nucleic-acid terminal caps"):
        helm.write(formula)


def test_rejects_nucleic_acid_modifications():
    formula = parse_text("nucleic[RNA](direction=5->3){A-U(m)}")
    with pytest.raises(FormatError, match='cannot express nucleic-acid modification "m"'):
        helm.write(formula)


def test_rejects_a_base_outside_the_kinds_alphabet():
    node = NucleicAcid(kind="DNA", direction="5->3",
                       bases=[NucleicBase(code="U")])
    with pytest.raises(FormatError, match='cannot express base "U" in a DNA sequence'):
        helm.write(Formula(nodes=[node]))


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
    ("PEPTIDE1{[Ac].A}$$$$V2.0",
     r'offset 9.*unsupported HELM peptide monomer "\[Ac\]"'),
    ("RNA1{d(A)}$$$$V2.0",
     r"offset 5.*uses the wrong sugar"),
    ("DNA1{d(A)P.d(U)P}$$$$V2.0",
     r"offset 11.*mixed alphabets.*DNA accepts A, C, G, T"),
    ("RNA1{R(T)}$$$$V2.0",
     r"offset 5.*mixed alphabets.*RNA accepts A, C, G, U"),
    ("DNA1{x(A)}$$$$V2.0",
     r'offset 5.*unsupported HELM DNA1 monomer "x\(A\)"'),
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


def test_cli_exits_1_on_malformed_helm_with_from_helm():
    code, _, err = invoke("convert", "-i", "PEPTIDE1{X}$$$$V2.0",
                          "--from", "helm")
    assert code == 1
    assert err.startswith("Parse error: ")


def test_cli_exits_2_on_unsupported_helm_egress_with_t_helm():
    code, _, err = invoke("convert", "-i", "peptide(direction=C->N){Ala}",
                          "-t", "helm")
    assert code == 2
    assert err.startswith("Format error: ")
