"""asciichem - Python implementation of the AsciiChem contract.

parse("H_2O").to_text()      canonical AsciiChem text (round-trip contract)
parse("H_2O").to_model_json()   asciichem-model v1 wire JSON
"""
from .model import AsciiChemError, ParseError, LimitError, FormatError
from .engine import parse_text
from .text import render
from .mathml import render_mathml
from .html import render_html
from .latex import render_latex
from .svg import render_structural_svg, render_svg
from .cml import parse_cml, to_cml
from .wire import (from_model_json, substance_from_wire, substance_to_wire,
                   to_model_json, to_wire)
from .unicode_text import to_unicode
from .display import display
from .cif import parse_cif, write_cif
from .jcamp import parse_jcamp
from .mhchem import parse_mhchem, translate_mhchem
from .omml import render_omml
from .jats import render_jats
from .helm import parse as parse_helm
from .helm import write as write_helm
from .reaction_smiles import parse_reaction_smiles, write_reaction_smiles
from .sdf import parse_sdf, write_sdf
from .smiles import parse_smarts
from .spectrum_plot import render_spectrum_plot
from .quantities import (CompositionResult, CompositionRow, MassResult,
                         OxidationAtom, OxidationElement, OxidationResult,
                         QuantitiesError, balance, format_mass,
                         format_oxidation, formula_composition, mass,
                         oxidation, species_composition)
from .xyz import parse_xyz, write_xyz

__version__ = "1.2.20.11"
__all__ = ["parse_text", "from_model_json", "to_model_json", "to_wire",
           "substance_from_wire", "substance_to_wire",
           "render_mathml", "render_html", "render_latex",
           "render_structural_svg", "render_svg",
           "parse_cml", "to_cml",
           "to_unicode", "display",
           "parse_cif", "write_cif", "parse_jcamp", "render_spectrum_plot",
           "parse_mhchem", "translate_mhchem", "render_omml", "render_jats",
           "parse_helm", "write_helm",
           "FormatError",
           "parse_reaction_smiles", "write_reaction_smiles", "parse_smarts",
           "parse_sdf", "write_sdf", "parse_xyz", "write_xyz",
           "balance", "mass", "oxidation", "format_mass", "format_oxidation",
           "species_composition", "formula_composition",
           "CompositionResult", "CompositionRow", "MassResult",
           "OxidationAtom", "OxidationElement", "OxidationResult",
           "QuantitiesError",
           "AsciiChemError", "ParseError", "LimitError", "__version__"]


def _render(node):
    return render(node)


# Convenience: attach to_text()/to_model_json() to nodes dynamically is
# un-Pythonic; expose a parse() that returns the Formula plus helpers.
def parse(source: str):
    return parse_text(source)
