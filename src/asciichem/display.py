"""Notebook rich display for asciichem-py.

Jupyter renders any returned object that carries duck-typed `_repr_*`
methods — the model classes (`Formula`, `Molecule`, `Atom`, ...) inherit
`_Display` in model.py, which forwards here. `asciichem.display(...)`
returns a handle for explicit display in the last expression of a cell:

    parse("H_2O")                          # rich HTML + SVG + text
    asciichem.display("2H_2 + O_2 -> 2H_2O")          # SVG by default
    asciichem.display("H_2O", format="mathml")

Nothing here imports IPython or any notebook dependency.
"""
from __future__ import annotations

from .html import escape, render as render_html
from .mathml import render_mathml
from .model import Formula
from .svg import render_structural_svg, render_svg
from .text import render as render_text

DISPLAY_FORMATS = ("svg", "structural-svg", "mathml", "html", "text")


def _node(value):
    """A source string is parsed; a model node passes through."""
    if isinstance(value, str):
        from .engine import parse_text
        return parse_text(value)
    return value


def _as_formula(node) -> Formula:
    return node if isinstance(node, Formula) else Formula(nodes=[node])


def render_for_display(value, format: str = "svg") -> str:
    """Render a source string or model node in one of
    DISPLAY_FORMATS: svg (linear typographic SVG), structural-svg (2D
    skeletal diagram), mathml, html, text."""
    node = _node(value)
    if format == "svg":
        return render_svg(node)
    if format == "structural-svg":
        return render_structural_svg(_as_formula(node))
    if format == "mathml":
        return render_mathml(node)
    if format == "html":
        return render_html(node)
    if format == "text":
        return render_text(node)
    raise ValueError(
        f"unknown display format: {format!r} (expected one of {', '.join(DISPLAY_FORMATS)})"
    )


def mimebundle(node, include=None, exclude=None) -> dict:
    """The notebook MIME bundle for a model node: inline HTML, the SVG
    (structural diagram with linear fallback), and canonical plain text."""
    bundle = {
        "text/plain": render_text(node),
        "text/html": render_html(node),
        "image/svg+xml": render_structural_svg(_as_formula(node)),
    }
    if include is not None:
        bundle = {mime: text for mime, text in bundle.items() if mime in include}
    if exclude is not None:
        bundle = {mime: text for mime, text in bundle.items() if mime not in exclude}
    return bundle


class _DisplayHandle:
    """What `display(...)` returns — the render target with the same
    duck-typed `_repr_*` surface as the model nodes."""

    def __init__(self, node, format: str):
        self._node = node
        self._format = format

    def __repr__(self) -> str:
        return render_text(self._node)

    def _repr_html_(self) -> str:
        rendered = render_for_display(self._node, self._format)
        if self._format == "text":
            return f"<pre>{escape(rendered)}</pre>"
        return rendered

    def _repr_svg_(self):
        if self._format in ("svg", "structural-svg"):
            return render_for_display(self._node, self._format)
        return None

    def _repr_mimebundle_(self, include=None, exclude=None) -> dict:
        bundle = {
            "text/plain": render_text(self._node),
            "text/html": self._repr_html_(),
        }
        if self._format in ("svg", "structural-svg"):
            bundle["image/svg+xml"] = render_for_display(self._node, self._format)
        if include is not None:
            bundle = {mime: text for mime, text in bundle.items() if mime in include}
        if exclude is not None:
            bundle = {mime: text for mime, text in bundle.items() if mime not in exclude}
        return bundle


def display(value, *, format: str = "svg") -> _DisplayHandle:
    """Build a display handle for an AsciiChem source string or model
    node. Use as the last expression of a notebook cell.

    format: svg (default, linear typographic SVG) | structural-svg |
    mathml | html | text."""
    if format not in DISPLAY_FORMATS:
        raise ValueError(
            f"unknown display format: {format!r} (expected one of {', '.join(DISPLAY_FORMATS)})"
        )
    return _DisplayHandle(_node(value), format)
