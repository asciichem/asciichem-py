"""CIF interchange conformance (asciichem-ruby#346): crystal import to
canonical text, deterministic export, and positioned rejections, fixed
by the corpus (fixtures/cif-import.json). Skips when the corpus is not
cloned as a sibling."""
import json
import os
from pathlib import Path

import pytest

from asciichem import parse_cif, write_cif
from asciichem.model import ParseError
from asciichem.text import render

CORPUS = Path(os.environ.get("ASCIICHEM_CORPUS",
                             Path.cwd().parent / "asciichem-tests"))

CIF_FILE = CORPUS / "corpus" / "fixtures" / "cif-import.json"


def cif_cases():
    if not CIF_FILE.is_file():
        return []
    return json.loads(CIF_FILE.read_text())


@pytest.mark.skipif(not CIF_FILE.is_file(),
                    reason="corpus not cloned as sibling (or set ASCIICHEM_CORPUS)")
def test_has_cif_cases():
    assert len(cif_cases()) >= 10


@pytest.mark.skipif(not CIF_FILE.is_file(),
                    reason="corpus not cloned as sibling (or set ASCIICHEM_CORPUS)")
@pytest.mark.parametrize("case", cif_cases(), ids=lambda c: c["id"])
def test_cif_case(case):
    if case["parses"]:
        formula = parse_cif(case["cif"])
        assert render(formula) == case["text"]
        if "writtenCif" in case:
            assert write_cif(formula) == case["writtenCif"]
        if case.get("cifRoundTrip"):
            reimported = parse_cif(write_cif(formula))
            assert render(reimported) == case["text"]
            assert reimported == formula
    else:
        with pytest.raises(ParseError) as info:
            parse_cif(case["cif"])
        for fragment in case.get("errorIncludes", []):
            assert fragment in str(info.value)
