"""JATS-compatible inline output (asciichem-ruby#350): the fragment
through leptris, the MathML and base64 SVG payloads, text escaping,
block-level reactions, determinism, and the CLI surface."""
import base64
import io
import re
import xml.etree.ElementTree as ET

import pytest

from asciichem import parse_text, render_jats
from asciichem import cli
from asciichem.mathml import render_mathml
from asciichem.svg import render_svg

DATA_URI = "data:image/svg+xml;base64,"
GRAPHIC_RE = re.compile(r"data:image/svg\+xml;base64,([A-Za-z0-9+/=]+)")


def invoke(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = cli.run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def render(source):
    return render_jats(parse_text(source))


# -- the reference-pinned shapes ------------------------------------------

def test_wraps_a_formula_in_alternatives_with_mathml_and_an_inline_graphic():
    xml = render("H_2O")
    assert "<?xml" not in xml
    assert xml.startswith('<alternatives xmlns:xlink="http://www.w3.org/1999/xlink">')
    assert '<math xmlns="http://www.w3.org/1998/Math/MathML">' in xml
    assert '<inline-graphic xlink:href="data:image/svg+xml;base64,' in xml
    assert xml.endswith("</alternatives>")
    root = ET.fromstring(xml)
    assert root.tag == "alternatives"
    tags = [child.tag for child in root]
    assert tags == ["{http://www.w3.org/1998/Math/MathML}math",
                    "inline-graphic"]


def test_embeds_the_svg_rendering_in_the_inline_graphic_data_uri():
    formula = parse_text("H-O-H")
    xml = render_jats(formula)
    match = GRAPHIC_RE.search(xml)
    assert match is not None
    encoded = match.group(1)
    assert "\n" not in encoded
    assert base64.b64decode(encoded, validate=True) == render_svg(formula).encode("utf-8")


def test_embeds_the_exact_mathml_rendering():
    formula = parse_text("H_2O")
    xml = render_jats(formula)
    math = re.search(r"<math.*</math>", xml, re.S)
    assert math is not None
    expected = render_mathml(formula)
    expected = re.sub(r"\A<\?xml[^>]*\?>\s*", "", expected).strip()
    assert math.group(0) == expected


def test_renders_embedded_math_without_an_inline_graphic():
    xml = render("`K_c = 1`")
    assert xml.startswith("<alternatives>")
    assert "<math" in xml
    assert "inline-graphic" not in xml
    assert "xmlns:xlink" not in xml
    assert "<?xml" not in xml
    root = ET.fromstring(xml)
    assert root.tag == "alternatives"
    assert [child.tag for child in root] == [
        "{http://www.w3.org/1998/Math/MathML}math"]


def test_renders_mixed_embedded_math_and_structure_with_an_inline_graphic():
    xml = render("`K_c = 1` H_2O")
    assert "<math" in xml
    assert "<inline-graphic" in xml
    assert 'xmlns:xlink="http://www.w3.org/1999/xlink"' in xml
    ET.fromstring(xml)


def test_wraps_reactions_in_disp_formula():
    xml = render("H_2 + O_2 -> H_2O")
    assert xml.startswith("<disp-formula>")
    assert '<alternatives xmlns:xlink="http://www.w3.org/1999/xlink">' in xml
    assert '<inline-graphic xlink:href="data:image/svg+xml;base64,' in xml
    assert xml.endswith("</alternatives></disp-formula>")
    assert "<?xml" not in xml
    root = ET.fromstring(xml)
    assert root.tag == "disp-formula"
    assert root[0].tag == "alternatives"


def test_wraps_reaction_cascades_in_disp_formula():
    formula = parse_text("A -> B -> C")
    xml = render_jats(formula)
    assert xml.startswith("<disp-formula>")
    assert xml.endswith("</alternatives></disp-formula>")
    ET.fromstring(xml)
    # A reaction cascade node itself (not only the wrapping Formula)
    # is block-level.
    assert render_jats(formula.nodes[0]).startswith("<disp-formula>")


def test_renders_text_nodes_as_escaped_text_inside_alternatives():
    source = '"hello <world> & friends"'
    xml = render(source)
    assert xml == "<alternatives>hello &lt;world&gt; &amp; friends</alternatives>"
    assert ET.fromstring(xml).text == "hello <world> & friends"
    # A bare Text node takes the same path.
    assert render_jats(parse_text(source).nodes[0]) == xml


def test_renders_a_formula_of_text_nodes_as_joined_escaped_text():
    # The reference joins the Text nodes' contents verbatim (no
    # separator): `node.nodes.map(&:content).join`.
    xml = render('"a < b" "c & d"')
    assert xml == "<alternatives>a &lt; bc &amp; d</alternatives>"
    assert ET.fromstring(xml).text == "a < bc & d"


def test_renders_a_bare_embedded_math_node_without_a_graphic():
    embedded = parse_text("`K_c = 1`").nodes[0]
    xml = render_jats(embedded)
    assert xml.startswith("<alternatives>")
    assert "inline-graphic" not in xml
    assert "xmlns:xlink" not in xml
    ET.fromstring(xml)


def test_is_deterministic():
    assert render("H_2O") == render("H_2O")
    assert render("H_2 + O_2 -> H_2O") == render("H_2 + O_2 -> H_2O")


def test_accepts_a_bare_molecule_node():
    xml = render_jats(parse_text("H_2O").nodes[0])
    assert '<inline-graphic xlink:href="data:image/svg+xml;base64,' in xml
    ET.fromstring(xml)


# -- CLI -------------------------------------------------------------------

def test_cli_emits_jats_with_convert_t_jats():
    code, out, err = invoke("convert", "-i", "H_2O", "-t", "jats")
    assert code == 0, err
    assert "<alternatives" in out
    assert "<inline-graphic" in out
    assert DATA_URI in out


def test_cli_emits_disp_formula_for_a_reaction():
    code, out, err = invoke("convert", "-i", "H_2 + O_2 -> H_2O", "-t", "jats")
    assert code == 0, err
    assert "<disp-formula>" in out
    assert "<inline-graphic" in out


def test_cli_emits_escaped_text_for_a_text_formula():
    code, out, err = invoke("convert", "-i", '"hello <world> & friends"',
                            "-t", "jats")
    assert code == 0, err
    assert out == ("<alternatives>hello &lt;world&gt; &amp; friends"
                   "</alternatives>\n")


def test_cli_rejects_unknown_format():
    code, _, err = invoke("convert", "-i", "H_2O", "-t", "jats-unknown")
    assert code == 2
    assert err.startswith("Format error: unknown formatter :jats-unknown")
