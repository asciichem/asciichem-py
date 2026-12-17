"""Unit coverage for the plurimath math engine (asciichem.math_plurimath)
- the optional math extra. When plurimath is installed (the
plurimath-posture CI job installs it), embedded math renders
byte-identically with the reference through the engine; when it is
absent, the renderers degrade and the tests assert the degradation -
a posture, never a failure."""
import importlib.util

import pytest

from asciichem import parse_text
from asciichem.html import render_html
from asciichem.latex import render_latex
from asciichem.mathml import render_mathml
from asciichem.math_plurimath import (latex_for_source, mathml_for_source,
                                      plurimath_available,
                                      register_plurimath_math)

INSTALLED = plurimath_available()


def test_detects_the_extras_installation_posture():
    # Whatever this environment says, the detection must agree with
    # reality (the posture is configuration, not a failure).
    assert plurimath_available() == (
        importlib.util.find_spec("plurimath") is not None)


@pytest.mark.skipif(INSTALLED,
                    reason="plurimath installed; the math-less posture is unreachable")
def test_degrades_embedded_math_in_the_math_less_posture():
    formula = parse_text("`K_c = 1`")
    assert render_html(formula) == '<span class="asciichem"><mtext>K_c = 1</mtext></span>'
    assert render_latex(formula) == "\\ce{$K_c = 1$}"
    assert "<mtext>K_c = 1</mtext>" in render_mathml(formula)
    assert mathml_for_source("K_c = 1") is None
    assert latex_for_source("K_c = 1") is None


@pytest.mark.skipif(not INSTALLED,
                    reason="the plurimath math extra is not installed")
def test_renders_embedded_math_byte_identically_with_the_reference():
    register_plurimath_math()
    formula = parse_text("`K_c = 1`")
    assert render_latex(formula) == "\\ce{$K_{c} = 1$}"
    html = render_html(formula)
    assert 'displaystyle="true"' in html
    assert "<msub>" in html
    # The mathml surface grafts the engine's children into the
    # formula's mrow (the engine's <math> wrapper - and its
    # displaystyle attribute with it - is not part of that surface).
    mml = render_mathml(formula)
    assert '<msub xmlns="http://www.w3.org/1998/Math/MathML">' in mml
    assert "<mo xmlns=" in mml
