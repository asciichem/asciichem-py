"""The CLI: the contract cases beyond the corpus's pinned ones - the
exit-code table (parse 1, format 2, resolve 3, cite 4, identity 5),
the per-command stdin/file/postures, `emit`'s puts semantics, usage
errors at 1, and `tree`'s reference shape. `run` is the seam: every
case dispatches in-process over captured streams."""
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

import asciichem
from asciichem import cli, resolver


def invoke(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


# -- the exit-code table ---------------------------------------------------

@pytest.mark.parametrize("argv,prefix,code", [
    (["convert", "-i", "   "], "Parse error: ", 1),
    (["roundtrip", "-i", "("], "Parse error: ", 1),
    (["lint", "-i", "("], "Parse error: ", 1),
    (["validate", "-i", "("], "Parse error: ", 1),
    (["convert", "-i", "H", "-t", "wav"], "Format error: ", 2),
])
def test_parse_and_format_exit_codes(argv, prefix, code):
    got, _, err = invoke(*argv)
    assert got == code, err
    assert err.startswith(prefix)


def test_convert_without_input_names_the_flag_contract():
    _, _, err = invoke("convert")
    assert err == "Parse error: provide -i INPUT or -f FILE\n"


def test_unknown_format_names_the_formatter():
    _, _, err = invoke("convert", "-i", "H", "-t", "wav")
    assert err == "Format error: unknown formatter :wav\n"


# -- usage errors (the Thor posture) ---------------------------------------

def test_usage_errors_exit_1():
    code, _, err = invoke("roundtrip")            # -i is required
    assert code == 1
    assert "required" in err
    code, _, err = invoke("convert", "--from", "wat", "-i", "H_2O")
    assert code == 1


def test_bare_invocation_prints_help_with_exit_0():
    code, out, _ = invoke()
    assert code == 0
    assert "convert" in out


def test_version_flag_mirrors_the_subcommand():
    code, out, _ = invoke("--version")
    assert code == 0
    assert out == f"asciichem {asciichem.__version__}\n"
    code, out, _ = invoke("-v")
    assert out == f"asciichem {asciichem.__version__}\n"


# -- convert ----------------------------------------------------------------

def test_convert_reads_from_a_file(tmp_path):
    source = tmp_path / "input.chem"
    source.write_text("H_2O")
    code, out, _ = invoke("convert", "-f", str(source), "-t", "text")
    assert code == 0
    assert out == "H_2O\n"


def test_convert_default_format_is_mathml():
    code, out, _ = invoke("convert", "-i", "H_2O")
    assert code == 0
    assert out.startswith('<?xml version="1.0"?>') or "<math" in out


@pytest.mark.parametrize("fmt,marker", [
    ("text", "H_2O"),
    ("html", '<span class="asciichem">'),
    ("latex", "\\ce{"),
    ("svg", "<svg"),
    ("structural-svg", "<svg"),
    ("model-json", '"type": "formula"'),
    ("cml", "<cml "),
])
def test_convert_targets_emit_their_format(fmt, marker):
    code, out, _ = invoke("convert", "-i", "H_2O", "-t", fmt)
    assert code == 0, out
    assert marker in out


def test_convert_smiles_needs_a_structure():
    # H_2O is a formula, not a structure (no bonds) - the writer
    # rejects it through the parse family (exit 1).
    code, _, err = invoke("convert", "-i", "H_2O", "-t", "smiles")
    assert code == 1
    assert err.startswith("Parse error: ")
    code, out, _ = invoke("convert", "-i", "C-C-O", "-t", "smiles")
    assert code == 0
    assert out == "CCO\n"


def test_convert_from_smiles_land_in_the_same_model():
    code, out, _ = invoke("convert", "-i", "CCO", "--from", "smiles",
                          "-t", "text")
    assert code == 0
    assert out == "C-C-O\n"


# -- roundtrip --------------------------------------------------------------

def test_roundtrip_prints_the_canonical_form():
    code, out, _ = invoke("roundtrip", "-i", "H_2O")
    assert code == 0
    assert out == "H_2O\n"


def test_roundtrip_mismatch_reports_both_sides():
    _, _, err = invoke("roundtrip", "-i", "H2O")
    assert err.startswith("round-trip mismatch:\n")
    assert "input:    'H2O'" in err
    assert "rendered: 'H_2O'" in err


# -- lint -------------------------------------------------------------------

def test_lint_text_reports_and_exits_nonzero():
    code, out, _ = invoke("lint", "-i", "H_2 + O_2 -> H_2O")
    assert code == 1
    assert out == "[error] Reaction: Reaction is not balanced: O: 2 vs 1\n"


def test_lint_clean_prints_nothing():
    code, out, _ = invoke("lint", "-i", "H_2O")
    assert code == 0
    assert out == ""


def test_lint_json_payload():
    code, out, _ = invoke("lint", "-i", "H_2 + O_2 -> H_2O", "-f", "json")
    assert code == 1
    assert json.loads(out) == [{
        "severity": "error",
        "message": "Reaction is not balanced: O: 2 vs 1",
        "node": "Reaction",
    }]


# -- validate ---------------------------------------------------------------

def test_validate_status_column_and_exit():
    code, out, _ = invoke("validate", "-i",
                          'H_2O @cas("7732-18-5") @cas("50-7-8")')
    assert code == 1
    assert out == ("cas          7732-18-5"
                   "                                ok\n"
                   "cas          50-7-8"
                   "                                   INVALID\n")


def test_validate_unknown_convention_does_not_fail_the_run():
    code, out, _ = invoke("validate", "-i", 'H_2O @chebi("CHEBI:16183")')
    assert code == 0
    assert "unknown convention" in out


def test_validate_without_annotations():
    code, out, _ = invoke("validate", "-i", "H_2O")
    assert code == 0
    assert out == "no identifier annotations found\n"


# -- parse-cml --------------------------------------------------------------

def test_parse_cml_emits_text():
    xml = ('<cml xmlns="http://www.xml-cml.org/schema"><molecule id="m1">'
           "<atomArray>"
           '<atom id="a1" elementType="H" count="2"/>'
           '<atom id="a2" elementType="O"/>'
           "</atomArray></molecule></cml>")
    code, out, _ = invoke("parse-cml", "-i", xml)
    assert code == 0
    assert out == "H_2O\n"


def test_parse_cml_alias_form():
    xml = ('<cml xmlns="http://www.xml-cml.org/schema">'
           "<molecule><atomArray><atom elementType=\"O\"/>"
           "</atomArray></molecule></cml>")
    code, out, _ = invoke("parse_cml", "-i", xml)
    assert code == 0
    assert out == "O\n"


def test_parse_cml_errors_exit_1():
    code, _, err = invoke("parse-cml", "-i", "<not-cml/>")
    assert code == 1
    assert err.startswith("CML parse error: ")


# -- version / tree ---------------------------------------------------------

def test_version_prints_the_package_version():
    code, out, _ = invoke("version")
    assert code == 0
    assert out == f"asciichem {asciichem.__version__}\n"


def test_tree_mirrors_the_reference_shape():
    code, out, _ = invoke("tree")
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == "ascii_chem:cli"
    assert lines[1] == ("  ├─ balance (Balance a reaction (smallest positive "
                        "integer coefficients))")
    assert lines[2] == ("  ├─ cite (Resolve a substance and emit a "
                        "dataset-type Relaton bibitem (XML))")
    assert lines[3].startswith("  ├─ convert (Convert INPUT to FORMAT ")
    assert lines[-1] == ("  └─ version (Print the asciichem version)")
    # tree itself is not listed (Thor's posture)
    assert "  ├─ tree" not in out


# -- emit semantics ----------------------------------------------------------

def test_emit_adds_exactly_one_newline():
    out = io.StringIO()
    cli._emit(out, "H_2O")
    cli._emit(out, "ends-with\n")
    assert out.getvalue() == "H_2O\nends-with\n"


# -- identity (engine-scaled; the seam the corpus leaves to unit tests) ------

def _engine_extra_installed():
    import importlib.util
    return (importlib.util.find_spec("rdkit") is not None
            or importlib.util.find_spec("chemomer") is not None)


def test_identity_without_engine_exits_5():
    if _engine_extra_installed():
        pytest.skip("an InChI engine extra is installed (inchi posture job)")
    from asciichem import inchi
    previous = inchi.get_engine()
    inchi.set_engine(None)
    try:
        code, _, err = invoke("identity", "-i", "C-C-O")
        assert code == 5
        assert err.startswith("Identity error: ")
    finally:
        inchi.set_engine(previous)


def test_identity_auto_uses_an_installed_engine():
    if not _engine_extra_installed():
        pytest.skip("no InChI engine extra installed")
    from asciichem import inchi
    previous = inchi.get_engine()
    inchi.set_engine(None)
    try:
        code, out, _ = invoke("identity", "-i", "C-C-O")
        assert code == 0
        assert out.splitlines()[0].startswith("InChI=1S/C2H6O/")
    finally:
        inchi.set_engine(previous)


def test_identity_rejects_engine_bin():
    code, _, err = invoke("identity", "-i", "C-C-O", "--engine-bin",
                          "/usr/bin/inchi-1")
    assert code == 5
    assert "--engine-bin" in err


def test_identity_needs_exactly_one_molecule():
    pytest.importorskip("rdkit")
    from asciichem.inchi import RdkitEngine, get_engine, set_engine
    previous = get_engine()
    set_engine(RdkitEngine())
    try:
        code, _, err = invoke("identity", "-i", "H_2 + O_2 -> H_2O")
        assert code == 5
        assert "exactly one molecule, got 3" in err
    finally:
        set_engine(previous)


def test_identity_prints_a_sequence_identity_for_biologics():
    code, out, _ = invoke("identity", "-i", "peptide(direction=N->C){Ala-Gly}")
    assert code == 0
    assert out == (
        "sequence-sha256: 52fd2646260d209599bc94ac74603595599a3ce08b3a925f7a3efc190a3ea7ed\n"
        "helm: PEPTIDE1{A.G}$$$$V2.0\n"
    )

    code, out, _ = invoke("identity", "-i", "nucleic[DNA](direction=5->3){A-G-C-T}")
    assert code == 0
    assert out == (
        "sequence-sha256: 8a92727d75b48ddb09eafc7a7e8e0834f7c175367c80a5cf9ac5a95d7ef43c08\n"
        "helm: DNA1{d(A)P.d(G)P.d(C)P.d(T)P}$$$$V2.0\n"
    )

    code, out, _ = invoke("identity", "-i", "polymer[PE](n=10){CH_2-CH_2}")
    assert code == 0
    assert out == (
        "sequence-sha256: 61d136f2323796a6ce9e88803f48b2a42ad792f8e429feac91a7027300f885c6\n"
    )
    assert "exactly one molecule" not in out


def test_identity_expand_rejects_an_unexpandable_biologic_with_exit_5():
    code, _, err = invoke("identity", "-i", "polymer[PE](n=unknown){CH_2-CH_2}",
                          "--expand")
    assert code == 5
    assert err.startswith("Identity error: ")
    assert "cannot expand polymer" in err


def test_identity_expand_derives_inchi_and_inchikey_with_an_engine():
    if not _engine_extra_installed():
        pytest.skip("no InChI engine extra installed")
    from asciichem import inchi
    previous = inchi.get_engine()
    inchi.set_engine(None)
    try:
        code, out, err = invoke("identity", "-i",
                                "peptide(direction=N->C){Ala-Gly}",
                                "--expand")
        assert code == 0, err
        assert "sequence-sha256: " in out
        assert "helm: PEPTIDE1{A.G}$$$$V2.0\n" in out
        assert (
            "InChI=1S/C5H10N2O3/c1-3(6)5(10)7-2-4(8)9/"
            "h3H,2,6H2,1H3,(H,7,10)(H,8,9)/t3-/m0/s1\n"
        ) in out
        assert "CXISPYVYMQWFLE-VKHMYHEASA-N\n" in out

        code, out, err = invoke(
            "identity", "-i", "polymer[PE](n=2,head=H,tail=H){CH_2-CH_2}",
            "--expand")
        assert code == 0, err
        assert "InChI=1S/C4H10/c1-3-4-2/h3-4H2,1-2H3\n" in out
        assert "IJDNQMDRQITEOD-UHFFFAOYSA-N\n" in out
    finally:
        inchi.set_engine(previous)


def test_identity_without_engine_prints_engine_error_for_expand():
    if _engine_extra_installed():
        pytest.skip("an InChI engine extra is installed (inchi posture job)")
    from asciichem import inchi
    previous = inchi.get_engine()
    inchi.set_engine(None)
    try:
        code, _, err = invoke("identity", "-i",
                              "peptide(direction=N->C){Ala-Gly}", "--expand")
        assert code == 5
        assert err.startswith("Identity error: ")
    finally:
        inchi.set_engine(previous)


def test_identity_derives_and_prints_the_inchi():
    pytest.importorskip("rdkit")
    from asciichem.inchi import RdkitEngine, get_engine, set_engine
    previous = get_engine()
    set_engine(RdkitEngine())
    try:
        code, out, _ = invoke("identity", "-i", "C-C-O")
        assert code == 0
        lines = out.splitlines()
        assert lines[0].startswith("InChI=1S/C2H6O/")
        assert len(lines[1]) == 27  # the InChIKey shape
    finally:
        set_engine(previous)


# -- cite / resolve formats and new sources (#349) ---------------------------

PUBCHEM_ASPIRIN = {
    "PropertyTable": {"Properties": [{
        "CID": 2244,
        "CanonicalSMILES": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "MolecularFormula": "C9H8O4",
        "MolecularWeight": "180.16",
        "IUPACName": "2-acetyloxybenzoic acid",
        "InChI": "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)",
        "InChIKey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
    }]}}


class RecordedFetch:
    def __init__(self, body):
        self.body = body if isinstance(body, str) else json.dumps(body)

    def get(self, url, headers=None):
        return self.body


def seed_cli_cache(monkeypatch, tmp_path, source, convention, value, body):
    """Seeds the default resolver cache (XDG_CACHE_HOME redirected to
    tmp_path) through the real adapter, so the CLI path answers from
    the cache without touching the network."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    cache = resolver.Cache()
    substance = resolver.adapters[source]().resolve(
        value=value, convention=convention, fetch=RecordedFetch(body),
        cache=cache, now="2026-01-05T09:30:00Z")
    assert substance is not None


def test_cite_emits_bibtex_csl_and_ris_formats(monkeypatch, tmp_path):
    seed_cli_cache(monkeypatch, tmp_path, "pubchem", "name", "aspirin",
                   PUBCHEM_ASPIRIN)
    code, out, _ = invoke("cite", "--name", "aspirin",
                          "--format", "bibtex")
    assert code == 0
    assert out.startswith("@misc{BSYNRYMUTXBXSQ-UHFFFAOYSA-N,\n")
    code, out, _ = invoke("cite", "--name", "aspirin", "-t", "csl")
    assert code == 0
    assert json.loads(out)["type"] == "dataset"
    code, out, _ = invoke("cite", "--name", "aspirin", "-t", "ris")
    assert code == 0
    assert out.startswith("TY  - DATA\n")
    # The default stays Relaton XML.
    code, out, _ = invoke("cite", "--name", "aspirin")
    assert code == 0
    assert 'type="dataset"' in out


def test_cite_rejects_an_unknown_format(monkeypatch, tmp_path):
    seed_cli_cache(monkeypatch, tmp_path, "pubchem", "name", "aspirin",
                   PUBCHEM_ASPIRIN)
    code, _, err = invoke("cite", "--name", "aspirin", "-t", "endnote")
    assert code == 4
    assert err.startswith("Cite error: ")
    assert "unknown citation format" in err


def test_resolve_and_cite_support_the_new_sources(monkeypatch, tmp_path):
    body = (Path(__file__).parent / "fixtures" / "resolver" / "chebi"
            / "aspirin.json").read_text(encoding="utf-8")
    seed_cli_cache(monkeypatch, tmp_path, "chebi", "inchikey",
                   "BSYNRYMUTXBXSQ-UHFFFAOYSA-N", body)
    code, out, _ = invoke("resolve", "--inchikey",
                          "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                          "--source", "chebi", "-t", "text")
    assert code == 0
    assert out == "acetylsalicylic acid\n"
    code, out, _ = invoke("cite", "--inchikey",
                          "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                          "--source", "chebi", "-t", "bibtex")
    assert code == 0
    assert out.startswith("@misc{BSYNRYMUTXBXSQ-UHFFFAOYSA-N,\n")
    assert "ChEBI, European Bioinformatics Institute (EMBL-EBI)" in out


def test_python_m_asciichem_runs_the_cli():
    result = subprocess.run(
        [sys.executable, "-m", "asciichem", "convert",
         "-i", "H_2O", "-t", "text"],
        capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "H_2O\n"

    bad = subprocess.run(
        [sys.executable, "-m", "asciichem", "convert", "-i", "(", "-t", "text"],
        capture_output=True, text=True, check=False)
    assert bad.returncode == 1
    assert bad.stderr.startswith("Parse error: ")
