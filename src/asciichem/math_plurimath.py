"""The plurimath math engine - the OPTIONAL math extra for asciichem-py.

The PyPI package `plurimath` (the Plurimath family's Python facade)
renders AsciiMath to MathML and LaTeX; embedded math (`K_c = 1`
between backticks) renders through it byte-identically with the
reference. AsciiMath is never reimplemented here.

The engine stays OPTIONAL - never a hard dependency, so the default
posture stays math-less (embedded math degrades: the source renders
as <mtext> in mathml, inside a <mtext> pair in html, and raw between
`$...$` in latex - the corpus's referenceRender rows skip).
Installing the extra flips the posture:

    pip install "asciichem[math]"   # the math extra (README)

CI mirrors the chemomer posture's two-job shape: the default job
runs the math-less posture; the `plurimath-posture` job installs
the extra and runs the same suite with the referenceRender rows
live.
"""
from __future__ import annotations

import importlib.util

_engine = None


def plurimath_available() -> bool:
    """Whether the math extra is installed. Resolvability - not an
    import - keeps the posture detection side-effect free, so tests
    can decide their posture at collection time and register in a
    fixture."""
    return importlib.util.find_spec("plurimath") is not None


def register_plurimath_math() -> None:
    """Install the plurimath engine (the facade's parse entry: AsciiMath
    source -> Formula with to_mathml()/to_latex()). Rendering itself
    stays pure - the facade parses per call."""
    global _engine
    if _engine is not None:
        return
    from plurimath import parse

    _engine = parse


def mathml_for_source(source: str):
    """The engine's MathML for an AsciiMath source, or None in the
    math-less posture."""
    if _engine is None:
        return None
    return _engine(source, "asciimath").to_mathml()


def latex_for_source(source: str):
    """The engine's LaTeX for an AsciiMath source, or None in the
    math-less posture."""
    if _engine is None:
        return None
    return _engine(source, "asciimath").to_latex()


def omml_for_source(source: str):
    """The engine's OMML for an AsciiMath source, or None in the
    math-less posture."""
    if _engine is None:
        return None
    return _engine(source, "asciimath").to_omml()
