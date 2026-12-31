"""JCAMP-DX import and spectrum stick-plot SVG (asciichem.jcamp,
asciichem.spectrum_plot): the Python mirror of the Ruby reference specs,
plus the CLI contract shapes."""
import io

import pytest

import asciichem
from asciichem import parse_jcamp
from asciichem import cli
from asciichem.model import ParseError
from asciichem.svg import render_svg
from asciichem.text import render

IR = """##TITLE=Ethanol IR
##JCAMP-DX=4.24
##DATA TYPE=INFRARED SPECTRUM
##XUNITS=1/CM
##YUNITS=TRANSMITTANCE
##FIRSTX=400
##LASTX=4000
##NPOINTS=3
##PEAK TABLE=(XY..XY)
400, 10 $$ trailing comment
1000, 55.5
4000, 100
##END=
"""


def invoke(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


# -- parse ---------------------------------------------------------------

def test_imports_an_ir_peak_table_to_spectrum_text():
    assert render(parse_jcamp(IR)) == (
        "spectrum[ir](title=Ethanol IR,xunits=1/CM,yunits=TRANSMITTANCE){\n"
        "  400: 10\n  1000: 55.5\n  4000: 100\n}"
    )


def test_applies_xfactor_and_yfactor_and_skips_ignored_records():
    jdx = """##TITLE=Ethanol 1H NMR
##JCAMP-DX=4.24
$$ vendor comment
##DATA TYPE=NMR SPECTRUM
##ORIGIN=Test Lab
##OWNER=Public Domain
##CAS REGISTRY NO=64-17-5
##XUNITS=PPM
##YUNITS=ARBITRARY UNITS
##XFACTOR=1
##YFACTOR=2
##$CUSTOM=ignored
##XYPOINTS=(XY..XY)
1.2, 1.5
7.2, 2.5
##END=
"""
    assert render(parse_jcamp(jdx)) == (
        "spectrum[nmr](title=Ethanol 1H NMR,xunits=PPM,"
        "yunits=ARBITRARY UNITS){\n  1.2: 3\n  7.2: 5\n}"
    )


def test_imports_affn_xydata_x_plus_plus_y_y_with_firstx_lastx_step():
    jdx = """##TITLE=Methane MS
##JCAMP-DX=4.24
##DATA TYPE=MASS SPECTRUM
##XUNITS=M/Z
##YUNITS=RELATIVE INTENSITY
##FIRSTX=15
##LASTX=19
##NPOINTS=5
##XFACTOR=1
##YFACTOR=1
##XYDATA=(X++(Y..Y))
15 10 20 30 40
19 50
##END=
"""
    assert render(parse_jcamp(jdx)) == (
        "spectrum[ms](title=Methane MS,xunits=M/Z,"
        "yunits=RELATIVE INTENSITY){\n  15: 10\n  16: 20\n  17: 30\n"
        "  18: 40\n  19: 50\n}"
    )


def test_imports_xydata_in_inline_pairs_form():
    jdx = """##DATA TYPE=RAMAN SPECTRUM
##XYDATA=(XY..XY)
100, 1 200, 2
##END=
"""
    assert render(parse_jcamp(jdx)) == "spectrum[raman]{\n  100: 1\n  200: 2\n}"


def test_rejects_a_malformed_record():
    with pytest.raises(ParseError,
                       match="malformed JCAMP-DX record at line 2"):
        parse_jcamp("##DATA TYPE=INFRARED SPECTRUM\n##TITLE\n##END=\n")


def test_rejects_an_unsupported_record():
    with pytest.raises(ParseError,
                       match=r"unsupported JCAMP-DX record ##FOO \(line 2\)"):
        parse_jcamp("##DATA TYPE=INFRARED SPECTRUM\n##FOO=bar\n##END=\n")


def test_rejects_an_unsupported_data_type():
    with pytest.raises(
            ParseError,
            match=r'unsupported JCAMP-DX DATA TYPE "X-RAY SPECTRUM" \(line 1\)'):
        parse_jcamp("##DATA TYPE=X-RAY SPECTRUM\n##END=\n")


def test_rejects_an_unsupported_data_form():
    jdx = """##DATA TYPE=INFRARED SPECTRUM
##XYDATA=(X++(Y..Y), DIF)
15 10
##END=
"""
    with pytest.raises(
            ParseError,
            match=r'unsupported JCAMP-DX data form "\(X\+\+\(Y\.\.Y\), DIF\)" \(line 2\)'):
        parse_jcamp(jdx)


def test_rejects_an_invalid_number_with_its_line():
    jdx = """##DATA TYPE=INFRARED SPECTRUM
##PEAK TABLE=(XY..XY)
400, abc
##END=
"""
    with pytest.raises(ParseError,
                       match=r'invalid number "abc" \(line 3\)'):
        parse_jcamp(jdx)


def test_rejects_pair_data_with_an_odd_value_count():
    jdx = """##DATA TYPE=INFRARED SPECTRUM
##PEAK TABLE=(XY..XY)
400, 10, 500
##END=
"""
    with pytest.raises(ParseError,
                       match=r"even number of values \(line 3\)"):
        parse_jcamp(jdx)


def test_rejects_xpp_data_without_npoints():
    jdx = """##DATA TYPE=INFRARED SPECTRUM
##XYDATA=(X++(Y..Y))
15 10
##END=
"""
    with pytest.raises(ParseError, match="needs ##NPOINTS="):
        parse_jcamp(jdx)


def test_rejects_xpp_data_whose_point_count_differs_from_npoints():
    jdx = """##DATA TYPE=MASS SPECTRUM
##FIRSTX=15
##LASTX=16
##NPOINTS=3
##XYDATA=(X++(Y..Y))
15 10 20
##END=
"""
    with pytest.raises(ParseError,
                       match="##NPOINTS=3 but data holds 2 points"):
        parse_jcamp(jdx)


def test_rejects_missing_data_type():
    with pytest.raises(ParseError, match="missing ##DATA TYPE="):
        parse_jcamp("##END=\n")


def test_rejects_missing_data_records():
    with pytest.raises(ParseError, match="has no data record"):
        parse_jcamp("##DATA TYPE=INFRARED SPECTRUM\n##END=\n")


def test_rejects_a_truncated_file_without_end():
    with pytest.raises(ParseError,
                       match=r"missing ##END= record \(truncated file\)"):
        parse_jcamp("##DATA TYPE=INFRARED SPECTRUM\n")


def test_rejects_duplicate_data_records():
    jdx = """##DATA TYPE=INFRARED SPECTRUM
##PEAK TABLE=(XY..XY)
400, 10
##XYDATA=(XY..XY)
500, 20
##END=
"""
    with pytest.raises(ParseError, match="duplicate JCAMP-DX data record"):
        parse_jcamp(jdx)


# -- spectrum stick-plot SVG ---------------------------------------------

PLOT_SOURCE = (
    "spectrum[ir](title=Water,xunits=1/CM){\n"
    "  400: 10\n  1000: 55.5\n  4000: 100\n}"
)


def test_draws_a_deterministic_480x320_plot_with_title_desc_and_axes():
    plot = render_svg(asciichem.parse(PLOT_SOURCE))
    assert plot.startswith("<?xml")
    assert 'width="480" height="320" viewBox="0 0 480 320"' in plot
    assert 'role="img" aria-label="spectrum[ir] — Water stick plot"' in plot
    assert "<title>spectrum[ir] — Water stick plot</title>" in plot
    assert (
        "<desc>spectrum[ir] — Water stick plot with 3 peaks; "
        "x: position (1/CM), y: intensity</desc>"
    ) in plot
    assert ">position (1/CM)</text>" in plot
    assert ">intensity</text>" in plot
    for tick in ["400", "1300", "2200", "3100", "4000"]:
        assert f">{tick}</text>" in plot
    assert ">33.333333</text>" in plot
    assert ">66.666667</text>" in plot


def test_draws_one_stick_per_peak_proportional_to_intensity():
    plot = render_svg(asciichem.parse(PLOT_SOURCE))
    sticks = [line for line in plot.split("\n")
              if 'stroke-width="1.5"' in line]
    assert len(sticks) == 3
    assert '<line x1="56" y1="276" x2="56" y2="252"' in sticks[0]
    assert '<line x1="123.3" y1="276" x2="123.3" y2="142.8"' in sticks[1]
    assert '<line x1="460" y1="276" x2="460" y2="36"' in sticks[2]


def test_gives_a_peak_without_numeric_intensity_the_default_stick_height():
    svg = render_svg(asciichem.parse("spectrum[ir]{400: broad}"))
    assert (
        "<desc>spectrum[ir] stick plot with 1 peaks; "
        "x: position, y: intensity</desc>"
    ) in svg
    assert [line for line in svg.split("\n")
            if 'stroke-width="1.5"' in line] == [
        '  <line x1="258" y1="276" x2="258" y2="36" '
        'stroke="currentColor" stroke-width="1.5"/>'
    ]


def test_escapes_title_text_and_attribute_values():
    svg = render_svg(asciichem.parse("spectrum[ir](title=A & B){400: 10}"))
    assert 'aria-label="spectrum[ir] — A &amp; B stick plot"' in svg
    assert "<title>spectrum[ir] — A &amp; B stick plot</title>" in svg


def test_renders_an_empty_spectrum_with_default_0_1_axes():
    svg = render_svg(asciichem.parse("spectrum[nmr]"))
    assert (
        "<desc>spectrum[nmr] stick plot with 0 peaks; "
        "x: position, y: intensity</desc>"
    ) in svg
    assert [line for line in svg.split("\n")
            if 'stroke-width="1.5"' in line] == []


# -- CLI -----------------------------------------------------------------

def test_cli_converts_jcamp_input_to_spectrum_text_with_from_jcamp():
    code, out, err = invoke("convert", "-i", IR, "--from", "jcamp",
                            "-t", "text")
    assert code == 0, err
    assert out.strip() == (
        "spectrum[ir](title=Ethanol IR,xunits=1/CM,yunits=TRANSMITTANCE){\n"
        "  400: 10\n  1000: 55.5\n  4000: 100\n}"
    )


def test_cli_accepts_the_jdx_alias():
    code, out, err = invoke("convert", "-i", IR, "--from", "jdx",
                            "-t", "text")
    assert code == 0, err
    assert "spectrum[ir]" in out


def test_cli_renders_a_spectrum_as_a_stick_plot_with_t_svg():
    code, out, err = invoke("convert", "-i", IR, "--from", "jcamp",
                            "-t", "svg")
    assert code == 0, err
    assert 'width="480" height="320"' in out
    assert "<title>spectrum[ir] — Ethanol IR stick plot</title>" in out
    assert len([line for line in out.split("\n")
                if 'stroke-width="1.5"' in line]) == 3


def test_cli_exits_1_with_a_positioned_jcamp_parse_error():
    code, _, err = invoke("convert", "-i",
                          "##DATA TYPE=INFRARED SPECTRUM\n", "--from",
                          "jcamp")
    assert code == 1
    assert err.startswith("Parse error: ")
