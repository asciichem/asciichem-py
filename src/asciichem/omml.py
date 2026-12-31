"""OMML (Office Math Markup Language) output for embedded math
(asciichem-ruby#350). OMML is math: every byte comes from the Plurimath
family's to_omml - this module only selects the embedded-math nodes and
joins their documents. Non-math nodes raise FormatError."""
from __future__ import annotations

from .math_plurimath import omml_for_source
from .model import EmbeddedMath, FormatError, Formula


def _escape_xml(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _embedded_math_omml(embedded: EmbeddedMath) -> str:
    omml = omml_for_source(embedded.source)
    if omml is not None:
        return omml
    # Math-less posture: the same degradation contract as the other math
    # formats (the source renders as plain text; corpus referenceRender
    # rows skip).
    return f"<m:oMath><m:r><m:t>{_escape_xml(embedded.source)}</m:t></m:r></m:oMath>"


def render_omml(node) -> str:
    """Renders a Formula (or EmbeddedMath node) as OMML."""
    if isinstance(node, EmbeddedMath):
        return _embedded_math_omml(node)
    if isinstance(node, Formula):
        parts = []
        for child in node.nodes:
            if isinstance(child, EmbeddedMath):
                parts.append(_embedded_math_omml(child))
            else:
                raise FormatError(
                    "omml output needs embedded math "
                    "(backtick-delimited AsciiMath)"
                )
        return "\n".join(parts)
    raise FormatError(
        "omml output needs embedded math (backtick-delimited AsciiMath)"
    )


__all__ = ["render_omml"]
