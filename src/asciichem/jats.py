"""JATS-compatible inline output (asciichem-ruby#350). The whole
rendering is one well-formed XML fragment serialized through leptris
(the XML layer):

    <alternatives xmlns:xlink="http://www.w3.org/1999/xlink">
      <math xmlns="http://www.w3.org/1998/Math/MathML">...</math>
      <inline-graphic xlink:href="data:image/svg+xml;base64,..."/>
    </alternatives>

- `<math>` is the existing MathML rendering (identical to
  `render_mathml` minus the declaration; embedded math arrives
  through Plurimath).
- `<inline-graphic>` carries the deterministic SVG rendering
  (identical to `render_svg`) as a base64 data URI for structures;
  embedded-math-only nodes omit the graphic.
- A reaction (or cascade) is block-level: the output root is
  `<disp-formula>` wrapping the `<alternatives>`.
- Plain text (a Text node, or a formula of Text nodes only) renders
  as escaped text inside `<alternatives>`.

Every byte of XML parsing and serialization goes through leptris: the
MathML rendering parses back through `leptris.fromstring` (the
reference's `Leptris::XML.parse`), the surrounding fragment is built
with the construction API, and the serializer emits the element
without an XML declaration."""
from __future__ import annotations

import base64
from typing import cast

from leptris import Document, Element, fromstring, tostring

from .mathml import render_fragment
from .model import EmbeddedMath, Formula, Reaction, ReactionCascade, Text
from .svg import render_svg

XLINK_NS = "http://www.w3.org/1999/xlink"
SVG_DATA_URI = "data:image/svg+xml;base64,"


def render_jats(node) -> str:
    """Renders a model node as a JATS-compatible XML fragment (no XML
    declaration): the root is `<alternatives>`, or `<disp-formula>`
    wrapping the `<alternatives>` for block-level reactions."""
    if _block_reaction(node):
        return _render_block(node)
    if _text_only(node):
        return _render_text_alternatives(node)
    return _render_alternatives_root(node)


def _block_reaction(node) -> bool:
    if isinstance(node, (Reaction, ReactionCascade)):
        return True
    if not isinstance(node, Formula) or len(node.nodes) != 1:
        return False
    return isinstance(node.nodes[0], (Reaction, ReactionCascade))


def _text_only(node) -> bool:
    if isinstance(node, Text):
        return True
    if not isinstance(node, Formula):
        return False
    return bool(node.nodes) and all(isinstance(child, Text)
                                    for child in node.nodes)


def _graphic(node) -> bool:
    if isinstance(node, EmbeddedMath):
        return False
    if isinstance(node, Formula):
        return not all(_math_or_text(child) for child in node.nodes)
    return True


def _math_or_text(child) -> bool:
    return isinstance(child, (EmbeddedMath, Text))


def _mathml_element(node) -> Element:
    """The MathML rendering parsed back through leptris - the element
    `render_mathml` embeds, without its XML declaration. The parsed
    element's document is the construction document for the
    surrounding fragment: leptris appends only same-document nodes."""
    return fromstring(render_fragment(node))


def _render_text_alternatives(node) -> str:
    document = Document.create()
    root = document.create_element("alternatives")
    document.set_root(root)
    if isinstance(node, Text):
        text = node.content
    else:
        text = "".join(child.content for child in node.nodes)
    root.text = text
    return cast(str, tostring(document, encoding="unicode"))


def _render_alternatives_root(node) -> str:
    math = _mathml_element(node)
    document = math.document
    root = document.create_element("alternatives")
    _attach_alternatives(root, math, node)
    document.set_root(root)
    return cast(str, tostring(document, encoding="unicode"))


def _render_block(node) -> str:
    math = _mathml_element(node)
    document = math.document
    root = document.create_element("disp-formula")
    alternatives = root.create_child("alternatives")
    _attach_alternatives(alternatives, math, node)
    document.set_root(root)
    return cast(str, tostring(document, encoding="unicode"))


def _attach_alternatives(alternatives, math, node) -> None:
    graphic = _graphic(node)
    if graphic:
        alternatives.set("xmlns:xlink", XLINK_NS)
    alternatives.append(math)
    if not graphic:
        return
    element = alternatives.create_child("inline-graphic")
    encoded = base64.b64encode(render_svg(node).encode("utf-8")).decode("ascii")
    element.set("xlink:href", SVG_DATA_URI + encoded)


__all__ = ["render_jats"]
