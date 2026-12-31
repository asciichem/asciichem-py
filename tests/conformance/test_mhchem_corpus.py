"""mhchem import conformance (asciichem-ruby#345): canonical text,
LaTeX round-trip, and positioned rejections fixed by the corpus
(fixtures/mhchem-import.json). Skips when the corpus is not cloned as
a sibling."""
import json
import os
from pathlib import Path

import pytest

from asciichem import parse_mhchem
from asciichem.latex import render as render_latex
from asciichem.model import ParseError
from asciichem.text import render

CORPUS = Path(os.environ.get("ASCIICHEM_CORPUS",
                             Path.cwd().parent / "asciichem-tests"))

MHCHEM_FILE = CORPUS / "corpus" / "fixtures" / "mhchem-import.json"


def mhchem_cases():
    if not MHCHEM_FILE.is_file():
        return []
    return json.loads(MHCHEM_FILE.read_text())


@pytest.mark.skipif(not MHCHEM_FILE.is_file(),
                    reason="corpus not cloned as sibling (or set ASCIICHEM_CORPUS)")
def test_has_mhchem_cases():
    assert len(mhchem_cases()) >= 20


@pytest.mark.skipif(not MHCHEM_FILE.is_file(),
                    reason="corpus not cloned as sibling (or set ASCIICHEM_CORPUS)")
@pytest.mark.parametrize("case", mhchem_cases(), ids=lambda c: c["id"])
def test_mhchem_case(case):
    if case["parses"]:
        parsed = parse_mhchem(case["mhchem"])
        assert render(parsed) == case["text"]
        if case.get("roundTrip"):
            reimported = parse_mhchem(render_latex(parsed))
            assert render(reimported) == render(parsed)
    else:
        with pytest.raises(ParseError) as info:
            parse_mhchem(case["mhchem"])
        for fragment in case.get("errorIncludes", []):
            assert fragment in str(info.value)
