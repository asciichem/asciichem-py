"""The Sphinx extension: the ``.. asciichem::`` directive renders an
AsciiChem block into inline HTML/SVG/MathML. The build tests skip when
Sphinx is not installed."""
import importlib.util
import subprocess
import sys

import pytest

from asciichem import ParseError
from asciichem.sphinx import MODES, render_block

HAS_SPHINX = importlib.util.find_spec("sphinx") is not None
needs_sphinx = pytest.mark.skipif(not HAS_SPHINX, reason="sphinx not installed")


def test_render_block_modes():
    assert "<svg" in render_block("H_2O", "svg")
    assert "<svg" in render_block("CH_3-CH_2-OH", "structural-svg")
    assert "<math" in render_block("H_2O", "mathml")
    assert "<sub>2</sub>" in render_block("H_2O", "html")
    assert render_block("H_2O", "text") == "H_2O"
    # default is svg
    assert render_block("H_2O") == render_block("H_2O", "svg")


def test_render_block_unknown_mode():
    with pytest.raises(ValueError):
        render_block("H_2O", "nope")


def test_render_block_parse_error():
    with pytest.raises(ParseError):
        render_block("Ca(OH_2", "svg")


def _build(tmp_path, body):
    src = tmp_path / "src"
    out = tmp_path / "out"
    src.mkdir()
    (src / "conf.py").write_text('extensions = ["asciichem.sphinx"]\n', encoding="utf-8")
    (src / "index.rst").write_text(body, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "sphinx", "-b", "html", str(src), str(out)],
        capture_output=True,
        text=True,
    )
    html = (out / "index.html").read_text(encoding="utf-8") if (out / "index.html").exists() else ""
    return result, html


@needs_sphinx
def test_directive_renders_svg(tmp_path):
    result, html = _build(tmp_path, "Title\n=====\n\n.. asciichem::\n\n   H_2O\n")
    assert result.returncode == 0, result.stderr
    assert "<svg" in html
    assert ".. asciichem::" not in html


@needs_sphinx
def test_directive_structural_svg_mode(tmp_path):
    result, html = _build(
        tmp_path,
        "Title\n=====\n\n.. asciichem:: structural-svg\n\n   CH_3-CH_2-OH\n",
    )
    assert result.returncode == 0, result.stderr
    assert "<svg" in html


@needs_sphinx
def test_directive_mathml_and_text_modes(tmp_path):
    result, html = _build(
        tmp_path,
        "Title\n=====\n\n.. asciichem:: mathml\n\n   H_2O\n\n"
        ".. asciichem:: text\n\n   H_2O\n",
    )
    assert result.returncode == 0, result.stderr
    assert "<math" in html
    assert "H_2O" in html


@needs_sphinx
def test_malformed_source_is_a_warning(tmp_path):
    result, _html = _build(tmp_path, "Title\n=====\n\n.. asciichem::\n\n   Ca(OH_2\n")
    assert result.returncode == 0, result.stderr
    assert "asciichem" in result.stderr
    assert "Parse error" in result.stderr


@needs_sphinx
def test_unknown_mode_is_a_warning(tmp_path):
    result, html = _build(tmp_path, "Title\n=====\n\n.. asciichem:: nope\n\n   H_2O\n")
    assert result.returncode == 0, result.stderr
    assert "unknown mode" in result.stderr


def test_modes_constant():
    assert MODES == ("svg", "structural-svg", "mathml", "html", "text")
