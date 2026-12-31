"""JCAMP-DX import and spectrum stick-plot SVG conformance
(asciichem-ruby#347): canonical spectrum text and positioned rejections
(fixtures/jcamp-import.json), and byte-exact stick-plot SVGs
(fixtures/spectrum-svg.json). Skips when the corpus is not cloned as a
sibling."""
import json
import os
from pathlib import Path

import pytest

from asciichem import parse_jcamp, parse_text
from asciichem.model import ParseError
from asciichem.svg import render_svg
from asciichem.text import render

CORPUS = Path(os.environ.get("ASCIICHEM_CORPUS",
                             Path.cwd().parent / "asciichem-tests"))

JCAMP_FILE = CORPUS / "corpus" / "fixtures" / "jcamp-import.json"
SPECTRUM_SVG_FILE = CORPUS / "corpus" / "fixtures" / "spectrum-svg.json"


def _load(path: Path):
    if not path.is_file():
        return []
    return json.loads(path.read_text())


@pytest.mark.skipif(not JCAMP_FILE.is_file(),
                    reason="corpus not cloned as sibling (or set ASCIICHEM_CORPUS)")
def test_has_jcamp_cases():
    assert len(_load(JCAMP_FILE)) >= 10


@pytest.mark.skipif(not JCAMP_FILE.is_file(),
                    reason="corpus not cloned as sibling (or set ASCIICHEM_CORPUS)")
@pytest.mark.parametrize("case", _load(JCAMP_FILE), ids=lambda c: c["id"])
def test_jcamp_case(case):
    if case["parses"]:
        assert render(parse_jcamp(case["jcamp"])) == case["text"]
    else:
        with pytest.raises(ParseError) as info:
            parse_jcamp(case["jcamp"])
        for fragment in case.get("errorIncludes", []):
            assert fragment in str(info.value)


@pytest.mark.skipif(not SPECTRUM_SVG_FILE.is_file(),
                    reason="corpus not cloned as sibling (or set ASCIICHEM_CORPUS)")
def test_has_spectrum_svg_cases():
    assert len(_load(SPECTRUM_SVG_FILE)) >= 3


@pytest.mark.skipif(not SPECTRUM_SVG_FILE.is_file(),
                    reason="corpus not cloned as sibling (or set ASCIICHEM_CORPUS)")
@pytest.mark.parametrize("case", _load(SPECTRUM_SVG_FILE),
                         ids=lambda c: c["id"])
def test_spectrum_svg_case(case):
    assert render_svg(parse_text(case["input"])) == case["spectrumSvg"]
