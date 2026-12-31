"""OMML output for embedded math (asciichem-ruby#350): the Plurimath OMML
writer when the math extra is present, the documented math-less
degradation otherwise, and FormatError for non-math nodes."""
import io

from asciichem import parse_text, render_omml, FormatError
from asciichem import cli
from asciichem.math_plurimath import plurimath_available, register_plurimath_math

if plurimath_available():
    register_plurimath_math()


def invoke(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_renders_embedded_math_through_plurimath_when_installed():
    omml = render_omml(parse_text("`K_c = 1`"))
    if plurimath_available():
        assert omml.startswith("<m:oMathPara ")
        assert "<m:oMath>" in omml
        assert "<m:sSub>" in omml
        assert "<m:t>K</m:t>" in omml
        assert "<m:t>c</m:t>" in omml
        assert "</m:oMath>\n</m:oMathPara>" in omml
    else:
        assert omml == "<m:oMath><m:r><m:t>K_c = 1</m:t></m:r></m:oMath>"


def test_renders_each_embedded_math_node_as_its_own_document():
    omml = render_omml(parse_text("`a = b` `c = d`"))
    assert omml.count("<m:oMath") >= 2


def test_rejects_non_math_nodes_with_format_error():
    try:
        render_omml(parse_text("H_2O"))
        raise AssertionError("expected FormatError")
    except FormatError as error:
        assert "omml output needs embedded math" in str(error)
    try:
        render_omml(parse_text("H_2O `K_c = 1`"))
        raise AssertionError("expected FormatError")
    except FormatError as error:
        assert "omml output needs embedded math" in str(error)


def test_cli_emits_omml_with_t_omml():
    code, out, err = invoke("convert", "-i", "`K_c = 1`", "-t", "omml")
    assert code == 0, err
    assert "<m:oMath" in out


def test_cli_exits_2_with_format_error_for_non_math_input():
    code, _, err = invoke("convert", "-i", "H_2O", "-t", "omml")
    assert code == 2
    assert err.startswith("Format error: omml output needs embedded math")
