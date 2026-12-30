"""Resource limits for untrusted input (asciichem-rs#144): input size and
bracket nesting depth, enforced before the parser runs."""
import io

import pytest

from asciichem import LimitError, ParseError, cli, parse_text
from asciichem.limits import MAX_INPUT_BYTES, MAX_NESTING_DEPTH, check, nesting_depth
from asciichem.molfile import parse_molfile
from asciichem.smiles import parse_smiles


def test_limit_constants():
    assert MAX_INPUT_BYTES == 1_048_576
    assert MAX_NESTING_DEPTH == 32
    assert issubclass(LimitError, ParseError)


@pytest.mark.parametrize("text,depth", [
    ("Ca(OH)_2", 1),
    ("(NH_4)_2SO_4", 1),
    ("crystal(a=1){C@f(0,0,0)}", 2),
    ("H_2O", 0),
    ('"(((("', 0),
    ("`((((`", 0),
])
def test_nesting_depth(text, depth):
    assert nesting_depth(text) == depth


def test_check_accepts_input_at_the_limits():
    assert check("a" * MAX_INPUT_BYTES) == "a" * MAX_INPUT_BYTES
    depth = MAX_NESTING_DEPTH
    assert check("(" * depth + "x" + ")" * depth)


def test_check_rejects_oversized_input():
    with pytest.raises(LimitError, match="input limit exceeded: .* bytes"):
        check("a" * (MAX_INPUT_BYTES + 1))


def test_check_rejects_too_deep_input():
    depth = MAX_NESTING_DEPTH + 1
    with pytest.raises(LimitError, match=f"nesting depth {depth}"):
        check("(" * depth + "x" + ")" * depth)


def test_check_skips_depth_when_not_nesting():
    depth = MAX_NESTING_DEPTH + 1
    assert check("(" * depth + "x", nesting=False)


def test_parse_text_rejects_too_deep_source():
    depth = MAX_NESTING_DEPTH + 1
    with pytest.raises(LimitError):
        parse_text("(" * depth + "x" + ")" * depth)


def test_parse_text_rejects_oversized_source():
    with pytest.raises(LimitError, match="input limit exceeded"):
        parse_text("H_2O" + " " * MAX_INPUT_BYTES)


def test_smiles_and_molfile_reject_oversized_input():
    source = "C" * (MAX_INPUT_BYTES + 1)
    with pytest.raises(LimitError):
        parse_smiles(source)
    with pytest.raises(LimitError):
        parse_molfile(source)


def test_cli_reports_limit_as_parse_error():
    depth = MAX_NESTING_DEPTH + 1
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(["convert", "-i", "(" * depth + "x", "-t", "text"], out=out, err=err)
    assert code == 1
    assert err.getvalue().startswith("Parse error: ")
    assert "input limit exceeded" in err.getvalue()
