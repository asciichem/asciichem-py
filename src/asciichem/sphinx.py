"""Sphinx extension: the ``.. asciichem::`` directive.

Renders an AsciiChem source block into inline HTML/SVG/MathML in Sphinx
HTML builds. Enable in ``conf.py``::

    extensions = ["asciichem.sphinx"]

Then in reStructuredText::

    .. asciichem::

       H_2O

    .. asciichem:: structural-svg

       CH_3-CH_2-OH

    .. asciichem:: mathml

       `K_c = 1`

Modes: ``svg`` (default, linear typographic SVG), ``structural-svg``,
``mathml``, ``html``, ``text``.

Sphinx (and its docutils) is imported only when the extension is enabled;
importing :mod:`asciichem` never imports sphinx or docutils.
"""
from __future__ import annotations

from typing import Any

from .engine import parse_text
from .model import AsciiChemError
from .html import render as render_html
from .mathml import render_mathml
from .svg import render_structural_svg, render_svg
from .text import render as render_text

MODES = ("svg", "structural-svg", "mathml", "html", "text")
DEFAULT_MODE = "svg"


def render_block(source: str, mode: str = DEFAULT_MODE) -> str:
    """Render an AsciiChem source block in one of :data:`MODES`."""
    if mode not in MODES:
        raise ValueError(
            f"unknown mode {mode!r} (expected one of {', '.join(MODES)})"
        )
    formula = parse_text(source)
    if mode == "svg":
        return render_svg(formula)
    if mode == "structural-svg":
        return render_structural_svg(formula)
    if mode == "mathml":
        return render_mathml(formula)
    if mode == "html":
        return render_html(formula)
    return render_text(formula)


def _build_directive():
    from docutils import nodes
    from docutils.parsers.rst import Directive

    class AsciiChemDirective(Directive):
        has_content = True
        required_arguments = 0
        optional_arguments = 1
        final_argument_whitespace = False

        def run(self):
            source = "\n".join(self.content).strip()
            if not source:
                raise self.error("asciichem directive requires a source block")
            mode = self.arguments[0].strip() if self.arguments else DEFAULT_MODE
            if mode not in MODES:
                raise self.error(
                    f"asciichem: unknown mode {mode!r} "
                    f"(expected one of {', '.join(MODES)})"
                )
            try:
                rendered = render_block(source, mode)
            except (AsciiChemError, ValueError) as error:
                raise self.error(f"asciichem: {error}") from error
            if mode == "text":
                return [nodes.literal_block(rendered, rendered)]
            return [nodes.raw("", rendered, format="html")]

    return AsciiChemDirective


def setup(app: Any) -> dict[str, Any]:
    """Sphinx extension entry point."""
    app.add_directive("asciichem", _build_directive())
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
