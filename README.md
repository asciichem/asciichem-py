# asciichem (Python)

[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/asciichem/asciichem-py/badge)](https://securityscorecards.dev/viewer/?uri=github.com/asciichem/asciichem-py)

Python implementation of [AsciiChem](https://asciichem.org) — parse
ASCII chemistry into a **semantic model** (atoms, bonds, isotopes,
charges, reactions, electron configurations), then render canonical
text or the canonical wire JSON. The defining fix over AsciiMath:
`^14C` binds the isotope to the atom, never to a phantom `{}` carrier.

Strategy A of the ecosystem's [language-binding
ADR](https://github.com/asciichem/asciichem-ts/blob/main/docs/adr/0001-language-bindings.adoc):
a native implementation conforming to the shared contracts —
`asciichem-model` (v1 wire form) and `asciichem-tests` (the corpus
every implementation passes). This package, like the TypeScript one,
must agree with the reference on every corpus case.

Parsing runs on the **parsanol family** (TODO.v2/17 slice 9): the
grammar is NOT reimplemented here — `asciichem.engine` consumes the
checksummed AsciiChem PARG artifact (vendored at
`src/asciichem/parg/asciichem.json`, the same artifact the Rust core
embeds and the Ruby reference vendors) through
[`parsanol`](https://pypi.org/project/parsanol/), the one runtime
dependency (its per-platform wheels vendor the native engine).

## Usage

```python
from asciichem import parse_text
from asciichem.text import render
from asciichem.wire import to_model_json, from_model_json

from asciichem.smiles import parse_smiles, write_smiles

formula = parse_text("2H_2 + O_2 ->[heat] 2H_2O")
aspirin = parse_smiles("CC(=O)OC1=CC=CC=C1C(=O)O")  # same model, same renderers
write_smiles(aspirin)  # deterministic writer; round-trips exactly
render(formula)          # canonical AsciiChem text (round-trip contract)
to_model_json(formula)   # asciichem-model v1 wire JSON
back = from_model_json(to_model_json(formula))
```

### Identity, resolution, citation, linting (TODO.v2 07/08/10)

```python
from asciichem import linter, citation, identifiers
from asciichem import resolver
from asciichem.inchi import RdkitEngine, ChemomerEngine, set_engine
# either extra: 'asciichem[inchi]' (RDKit) or 'asciichem[rinchi]' (chemomer, precompiled wheels)

linter.run(parse_text("H_2 + O_2 -> H_2O"))   # [error] Reaction is not balanced: O: 2 vs 1
resolver.resolve(value="50-78-2", convention="cas")   # Substance with per-identifier provenance
citation.to_xml(substance)                    # dataset-type Relaton bibitem (through leptris)
citation.to_bibtex(substance)                 # @misc{InChIKey, ..., note={...}}
citation.to_csl_json(substance)               # CSL-JSON dataset item
citation.to_ris(substance)                    # TY  - DATA ... ER  -
citation.write(substance, "bibtex")           # relaton (default) | bibtex | csl | ris
identifiers.valid("cas", "50-78-2")           # offline CAS checksum validation
```

The `asciichem identity -i ...` CLI picks an installed engine up
automatically (RDKit first, else chemomer); in library code register
one with `set_engine(RdkitEngine())` or `set_engine(ChemomerEngine())`.
The CLI is also available as a module: `python -m asciichem convert ...`.

Sources self-register (PubChem, OPSIN, CAS Common Chemistry — CC BY-NC
4.0, default-on per the maintainer decision of 2026-11-11 — Wikidata —
CC0 1.0, ChEBI — CC BY 4.0, ChEMBL — CC BY-SA 3.0); attribution and
licence ride every record. `resolver.resolve` stops at the first
answering source in registration order, and a source-level failure
falls through to the next. The transport is injectable for offline
runs, the TTL cache lives in the user cache dir, and one dead endpoint
never poisons the fan-out. Callers that must stay NC/SA-free limit the
set explicitly (`sources=[...]` or the metanorma plugin's
`asciichem-sources` attribute).

Keyed lookups: `wikidata` (name/cas/inchi/inchikey/smiles), `chebi`
(name/cas/inchi/inchikey/smiles), `chembl`
(name/inchi/inchikey/smiles). The CLI exposes the citation formats via
`asciichem cite --format|-t relaton|bibtex|csl|ris` and the new sources
via `asciichem resolve --source chebi` (etc.).

### Sphinx: the `.. asciichem::` directive

The optional `asciichem.sphinx` extension renders an AsciiChem block into
inline HTML/SVG/MathML in Sphinx HTML builds (`pip install 'asciichem[sphinx]'`):

```python
# conf.py
extensions = ["asciichem.sphinx"]
```

```rst
.. asciichem::

   H_2O

.. asciichem:: structural-svg

   CH_3-CH_2-OH

.. asciichem:: mathml

   `K_c = 1`
```

Modes: `svg` (default), `structural-svg`, `mathml`, `html`, `text`. A
malformed source or an unknown mode becomes a Sphinx warning, not a crash.

### Embedded math (Plurimath)

Embedded math (`` `K_c = 1` ``) is likewise an optional extra — install
the Plurimath family's Python facade alongside to render it
byte-identically with the reference (MathML, LaTeX; the
`plurimath-posture` CI job runs the corpus suite with the math goldens
live; the default install keeps the math-less posture, where the
source degrades):

```python
from asciichem.math_plurimath import register_plurimath_math
register_plurimath_math()   # pip install 'asciichem[math]'
```

`render_omml(node)` / `convert -t omml` emits Office Math Markup for
embedded-math nodes through Plurimath's `to_omml` — the same
`<m:oMathPara>` document as the Ruby reference (issue
[asciichem-ruby#350](https://github.com/asciichem/asciichem-ruby/issues/350)).
Non-math nodes raise `FormatError` (the CLI's `Format error: ` exit-2
family). In the math-less posture the embedded-math source degrades into a
plain `<m:oMath><m:r><m:t>…` run, the same degradation contract as the
other math formats.

`render_jats(node)` / `convert -t jats` emits JATS-compatible inline
markup, serialized through leptris: a fragment (no XML declaration)
rooted at `<alternatives xmlns:xlink="http://www.w3.org/1999/xlink">`
holding `<math>` (the MathML rendering) and, for structures, an
`<inline-graphic xlink:href="data:image/svg+xml;base64,..."/>` carrying
the SVG rendering. Reactions and cascades are block-level and wrap
their `<alternatives>` in `<disp-formula>`. Embedded-math-only nodes
omit the graphic; plain text renders as escaped text inside
`<alternatives>`.

### Notebooks (Jupyter): rich display and Unicode text

In Jupyter/Colab a parsed formula displays as inline HTML, an SVG diagram and
canonical text — the model classes carry duck-typed `_repr_mimebundle_` /
`_repr_html_` / `_repr_svg_` methods (no IPython dependency). `display()`
renders any format as the last expression of a cell, and `to_unicode()` gives
pretty plain text (Unicode subscripts/superscripts, arrows, states):

```python
import asciichem
asciichem.parse("H_2SO_4")                       # rich HTML + SVG + text
asciichem.display("2H_2 + O_2 -> 2H_2O")          # SVG (default)
asciichem.display("H_2O", format="mathml")        # svg|structural-svg|mathml|html|text
asciichem.to_unicode("Ca^2+")                     # 'Ca²⁺'
asciichem.to_unicode("^14C_6H_12O_6 + 6O_2 -> 6CO_2 + 6H_2O")
# '¹⁴C₆H₁₂O₆ + 6O₂ → 6CO₂ + 6H₂O'
```

## Resource limits

Untrusted input is capped before the parser runs (issue
[asciichem-rs#144](https://github.com/asciichem/asciichem-rs/issues/144)):

| limit | value | constant |
|---|---|---|
| input size | 1 MiB | `asciichem.limits.MAX_INPUT_BYTES` |
| bracket nesting depth | 32 | `asciichem.limits.MAX_NESTING_DEPTH` |
| resolver response size | 1 MiB | `asciichem.limits.MAX_RESPONSE_BYTES` |
| resolver redirects | 3 | `asciichem.limits.MAX_REDIRECTS` |

A violation raises `LimitError` (a `ParseError` subclass) with the message
`input limit exceeded: ...`. The nesting scan skips quoted text and backtick
math; SMILES, reaction SMILES, SMARTS, molfile, SDF, and XYZ inputs are
size-capped only.

The resolver transport (`NetFetch` in `asciichem.resolver.adapter`) is
HTTPS-only, follows at most `MAX_REDIRECTS` redirect hops (a no-redirect
opener so the cap is enforced manually), uses a 10 s timeout, and refuses
any response body over `MAX_RESPONSE_BYTES` — the declared `Content-Length`
is checked first, then the body is read at most `limit + 1` bytes
(`read_capped`). The on-disk resolution cache applies the same ceiling: an
oversized entry reads as a miss and an oversized substance is not written.

## Quantitative tools

Three calculations on the semantic model (issue
[asciichem-ruby#352](https://github.com/asciichem/asciichem-ruby/issues/352)):
`balance`, `mass`, and `oxidation` — each accepts AsciiChem source text or a
parsed `Formula`; failures raise `QuantitiesError`.

```python
from asciichem import balance, mass, oxidation, format_mass, format_oxidation
from asciichem.text import render

render(balance("C_3H_8 + O_2 -> CO_2 + H_2O"))
# "C_3H_8 + 5O_2 -> 3CO_2 + 4H_2O"
mass("H_2O")
# MassResult(formula='H_2O', molar_mass=18.015, exact_mass=18.010565, ...)
format_oxidation(oxidation("H_2SO_4"))
# "H_2SO_4: H +1, O -2, S +6"
```

```sh
asciichem balance -i "C_3H_8 + O_2 -> CO_2 + H_2O" [--json]
asciichem mass -i "H_2O" [--json]
asciichem oxidation -i "H_2SO_4" [--json]
```

- **balance** solves the smallest positive integer stoichiometric coefficients
  over element and charge conservation by exact rational Gaussian elimination
  (`fractions.Fraction`). Redox reactions balance through charge conservation.
  No solution, an underdetermined system, or a non-positive coefficient raises
  with the reason.
- **mass** returns the molar mass from standard atomic weights (Hill-order
  composition rows with mass fractions) and the exact (monoisotopic) mass —
  isotope-aware via the nuclide tables (`MONOISOTOPIC_MASSES`,
  `NUCLIDE_MASSES` in `asciichem.periodic_table`). Adducts, ions and hydrates
  are included; an element without data yields `None` masses. Rounding: molar
  mass 4 decimals, exact mass and mass fractions 6 decimals.
- **oxidation** assigns states from standard rules (F, alkali and
  alkaline-earth metals, Zn/Ag/Sc/Al, H, O, halogens) and charge conservation;
  a single unassigned element is solved exactly, several are searched over
  bounded candidate states. A fractional state (`S_4O_6^2-`) or an ambiguous
  assignment (`SOCl_2`) raises explicitly instead of guessing.

The CLI `--json` payload keys match the Ruby reference (`mass_fraction`,
`oxidation_state`, `by_element`, ...).

## CIF interchange

CIF (IUCr Crystallographic Information File) import and export for the
`crystal[...]` model (issue
[asciichem-ruby#346](https://github.com/asciichem/asciichem-ruby/issues/346)):

```python
from asciichem import parse_cif, write_cif

formula = parse_cif(cif_text)   # Formula with one Crystal per data_ block
write_cif(formula)              # minimal deterministic CIF (one block per crystal)
```

```sh
asciichem convert -f nacl.cif --from cif -t text
asciichem convert -i "crystal[NaCl](a=5.64,sg=Fm-3m){Na@f(0,0,0)}" -t cif
```

- **Import** reads `data_<name>` blocks, cell tags (`_cell_length_a/b/c`,
  `_cell_angle_alpha/beta/gamma`, with standard uncertainties like `5.640(2)`
  dropped), the space group (`_symmetry_space_group_name_H-M`, then
  `_space_group_name_H-M_alt`, `_space_group_IT_number`,
  `_symmetry_Int_Tables_number`), and `_atom_site_*` loops
  (`_atom_site_label`, `_atom_site_type_symbol`, `_atom_site_fract_x/_y/_z`,
  optional `_atom_site_occupancy`) into `@f(x,y,z)` atoms, keeping the label
  as `@t("Na1")`. `#` comments, quoted values and `;` text fields are
  handled; non-atom-site loops are skipped; multiple `data_` blocks become
  multiple `Crystal` nodes. Malformed input raises `ParseError` with the line
  number.
- **Export** writes cell tags, the space group (quoted when needed), and an
  atom-site loop with fractional coordinates; `crystal → CIF → parse_cif`
  reproduces the same model.

## mhchem import

Import of LaTeX `mhchem` notation (`\ce{...}` / `\pu{...}`) into the
semantic model (issue
[asciichem-ruby#345](https://github.com/asciichem/asciichem-ruby/issues/345)):

```python
from asciichem import parse_mhchem, translate_mhchem
from asciichem.text import render

render(parse_mhchem("\\ce{2H2 + O2 -> 2H2O}"))  # "2H_2 + O_2 -> 2H_2O"
translate_mhchem("\\ce{H2O}")                    # "H_2O"
```

```sh
asciichem convert -i '\ce{2H2 + O2 -> 2H2O}' --from mhchem -t text
```

The importer translates the supported subset into canonical AsciiChem text
and parses that with the one parser. Supported: digit subscripts, `_`/`^`
groups (`Ca^{2+}`, `SO4^{2-}`), isotope prefixes (`^{14}C`, `^14C`;
left subscripts `^{14}_{6}C` → `^14_6C`), charges (`Na+`, `Fe3+`),
coefficients, groups (`Ca(OH)2` → `Ca(OH)_2`), states `(s)/(l)/(g)/(aq)`
and `\text{(l)}`, arrows `->`, `<-`, `<=>`, `<->` (shifted `<=>>`/`<<=>` →
`<=>`), conditions, cascades, bonds `-`, `=`, `#`, `\bond{...}` and
`\equiv{}`, adducts `.`/`\cdot`, and `\pu{...}`/`$...$` math (embedded-math
node, content verbatim). Unsupported constructs raise a positioned
`ParseError` (`mhchem: <reason> at character N`). `\ce{...}` imports
round-trip through `render_latex` and re-import (documented limits:
below-only arrow conditions flatten in `to_latex`; `\pu` math is not
re-imported through Plurimath LaTeX).

## JCAMP-DX and spectrum plots

JCAMP-DX import and the spectrum stick-plot SVG formatter (issue
[asciichem-ruby#347](https://github.com/asciichem/asciichem-ruby/issues/347)):

```python
from asciichem import parse_jcamp, parse, render_svg

formula = parse_jcamp(jcamp_text)   # Formula with one Spectrum
render_svg(parse(spectrum_text))    # the stick plot (SVG formatter dispatch)
```

```sh
asciichem convert -f ethanol.jdx --from jcamp -t text
asciichem convert -f ethanol.jdx --from jcamp -t svg
```

- **Import** (`--from jcamp`, alias `--from jdx`): LDRs up to `##END=`
  (`TITLE`, `JCAMP-DX`, `DATA TYPE` mapped to `ir`/`nmr`/`ms`/`raman`/
  `uv-vis`/`fluorescence`, `XUNITS`/`YUNITS` as `xunits`/`yunits` params,
  `FIRSTX`/`LASTX`/`NPOINTS`/`XFACTOR`/`YFACTOR`/`FIRSTY`), known metadata
  records and `##$…` comments skipped, `$$` comments stripped. Data forms:
  `PEAK TABLE=(XY..XY)`, `XYPOINTS=(XY..XY)`, `XYDATA=(XY..XY)` and AFFN
  `XYDATA=(X++(Y..Y))` (FIRSTX/LASTX step, NPOINTS validated). Packed
  encodings reject as unsupported; malformed/truncated input raises a
  positioned `ParseError`.
- **Stick-plot SVG**: `render_svg` dispatches on node type — a Spectrum
  renders as a 480×320 plot with axes, ticks and unit labels, one stick per
  peak proportional to intensity, a type/title label, and accessible
  `<title>`/`<desc>`/`aria-label`. Missing or non-numeric intensity draws at
  the default intensity 1 (full height when no numeric intensities exist).
  Deterministic numeric formatting.

## Electrochemistry: electrons, half-reactions, and cells

Grammar v0.12.0 (asciichem-grammar#20) adds the free electron, the
half-reaction, and electrochemical cell notation:

```python
parse("e^-")                                    # Electron
parse("Fe^3+ + e^- -> Fe^2+")                   # half-reaction
parse("Zn(s) | Zn^2+(aq) || Cu^2+(aq) | Cu(s)") # Cell with HalfCell sides
```

- **Free electron** (`Electron`): `e^-` (charge `-`) or `e^+` (charge
  `+`), optionally coefficiented (`2e^-`). The charge superscript is
  required, so a trailing lowercase `e` (the systematic element name
  `Uue`) cannot split into an atom plus a bare electron. Electrons carry
  no atoms: they count in the linter's charge balance only.
- **Half-reactions**: reaction terms accept electrons, so
  `Fe^3+ + e^- -> Fe^2+` and `Cu^2+ + 2e^- -> Cu(s)` are ordinary
  `Reaction`s; the charge-balance linter passes them clean.
- **Cells** (`Cell` / `HalfCell`): two half-cells joined by the salt
  bridge `||`, each half-cell a `|`-separated species list:
  `Zn(s) | Zn^2+(aq) || Cu^2+(aq) | Cu(s)`. Whitespace around the
  separators is optional and canonicalised to one space.
- **Formats**: Text/HTML/LaTeX/MathML/SVG render both constructs; the
  wire form gains `electron` (`charge`, optional `coefficient`) and
  `cell` (`left`/`right` molecule arrays); CML carries top-level
  electrons/cells through the `aci:` text channel and reaction electrons
  as atom-less molecules titled `electron`.

## Structure interchange: atom maps, reaction SMILES, SDF, XYZ

Grammar v0.13.0 (asciichem-grammar#348) adds the reaction atom-map
annotation `@map(n)`, and the interchange grammars of
asciichem-ruby#348 ride the same semantic model:

```python
from asciichem import (parse_text, to_model_json, parse_reaction_smiles,
                       write_reaction_smiles, parse_smarts, parse_sdf,
                       write_sdf, parse_xyz, write_xyz)
from asciichem.smiles import parse_smiles, write_smiles
from asciichem.text import render

mapped = parse_smiles("[C:1]O")
render(mapped)                         # "C@map(1)-O"
to_model_json(parse_text("C@map(1)"))  # atomMap: "1" on the atom

# Reaction SMILES: reactants>agents>products (agents ride the above condition)
reaction = parse_reaction_smiles("[CH3:1][OH:2]>>[CH3:1]O")
write_reaction_smiles(reaction)        # "[CH3:1][OH:2]>>[CH3:1]O"
render(parse_reaction_smiles("CCO>O>C=O"))  # "C-C-O ->[O] C=O"

# SMARTS: the SMILES-compatible subset parses; query features reject explicitly
parse_smarts("CC(=O)O")
parse_smarts("*CC")                    # raises ParseError (SMARTS query feature '*')

# Multi-record SDF ($$$$-delimited molblocks) and XYZ coordinate records
records = parse_sdf(sdf_text)          # [Formula, ...]
sdf = write_sdf(records)               # molblocks each ended by $$$$
coords = parse_xyz(xyz_text)           # [Formula, ...] (x2/y2/z2)
xyz = write_xyz(coords)                # canonical XYZ records
```

- **Atom maps**: SMILES bracket `:n` ↔ `Atom.atom_map` ↔ text `@map(n)`
  ↔ wire `atomMap` ↔ CML `aci:atomMap`. `:` without digits rejects
  (`atom-map number`); the writer brackets mapped atoms and emits `:n`.
- **Reaction SMILES**: forward reactions only; the agents section becomes
  the above-arrow condition text (the canonical AsciiChem spelling of the
  agent molecules joined by ` . `). Below-arrow conditions, non-forward
  arrows, stoichiometric coefficients, and phase or state marks have no
  reaction SMILES form and raise.
- **SMARTS**: the SMILES-compatible subset parses identically to SMILES;
  query features (`*`, `[#6]`, `[NX3]`, `!`, `&`, `|`, `,`, `;`, `$`,
  `~`, unknown element symbols, lowercase query letters like `[h]`) raise
  an explicit `ParseError` naming `SMARTS` — never silently parsed as
  SMILES.
- **SDF**: `$$$$`-delimited V2000 molblocks; parse returns one `Formula`
  per record, the writer accepts a `Molecule`, `Formula`, or list of
  either and ends each record with `$$$$`.
- **XYZ**: atom-count line, comment line, and `Element x y z` lines; parse
  returns one `Formula` per record with atoms carrying `x2`/`y2`/`z2`
  floats and no bonds; canonical output writes six decimals with a blank
  comment line and `0.000000` for atoms without coordinates.
- **CLI**: `--from smiles` auto-detects `>` as reaction SMILES;
  `--from reaction-smiles|reaction_smiles|smarts|sdf|xyz` selects the
  grammar explicitly; `-t reaction-smiles|sdf|xyz` emits it. Multi-record
  parse results render one record per output line/block.

## Atom-mapped mechanisms

Mechanism electron-flow markers bind to reaction atoms through the
`@map(n)` atom maps (asciichem-ruby#351):

```python
from asciichem import linter, parse_text
from asciichem.text import render

src = ("mechanism{\n  s1: C@map(1)-Br@map(2) + O@map(3) -> "
       "C@map(1)-O@map(3) + Br@map(2) | flow: :2 > :3\n}")
formula = parse_text(src)
flow = formula.nodes[0].steps[0].flows[0]
flow.source      # ":2"
flow.target      # ":3"
flow.source_map  # "2"
flow.target_map  # "3"
render(formula)  # round-trips the :N endpoints
linter.run(formula)  # [] (clean reaction centre)
```

- **Mapped flow endpoints** — any flow endpoint may be `:N` (an atom
  map id) instead of plain text; mixed flows such as `C-Br > :1` are
  allowed. The wire form carries `sourceAtomMap` / `targetAtomMap`
  beside the canonical `source` / `target` endpoint text, and CML
  round-trips through the mechanism text carrier.
- **Reaction-centre validation** (the `mechanism_flow` linter check)
  parses each step's reaction and compares the mapped atoms'
  bond-order sums across the reactants and products:
  `flow-source-not-broken` (source atom keeps its bonds),
  `flow-target-not-formed` (target atom gains no bond), and
  `unmapped-flow` (a mapped atom absent from its expected side is an
  error; a plain-text endpoint with no map is a warning).

## Polymers and biologics: repeat units, peptides, nucleic acids, and HELM

Grammar v0.14.0 (asciichem-grammar#24) adds polymer, peptide, and
nucleic-acid nodes (asciichem-model#34; asciichem-ruby#353):

```python
from asciichem import parse_text, parse_helm, write_helm
from asciichem.text import render
from asciichem.wire import from_model_json, to_model_json

poly = parse_text("polymer[PE](n=1000,head=H,tail=H){CH_2-CH_2}")
poly.nodes[0]                          # Polymer
render(poly)                           # canonical text (round-trips)

parse_text("peptide[d-Ala-d-Ala](direction=N->C,N=H,C=OH){D-Ala-D-Ala}")
parse_text("nucleic[siRNA](direction=5->3){A-U-G-C(m6A)-A}")

# HELM is an ingest/egress edge (--from helm, -t helm)
render(parse_helm("PEPTIDE1{His.Ser.Gln}$$$$V2.0"))
# => "peptide(direction=N->C){His-Ser-Gln}"
write_helm(parse_text("nucleic[DNA](direction=5->3){A-G-C-T}"))
# => "DNA1{d(A)P.d(G)P.d(C)P.d(T)P}$$$$V2.0"
```

- **Polymer** (`Polymer`) — `polymer[Name](params){repeat-unit}`.
  Parameters are `key=value` pairs over `n` (degree of
  polymerization: positive integer or `unknown`), `head` / `tail`
  end groups, `dispersity`, `tacticity`, `type`, and `ratio`; an
  unknown key is a `ParseError`. Block copolymers list
  `block[Name](n=Count){repeat-unit}` blocks joined by the adduct
  ` . ` connective at brace depth 0. The repeat-unit fragment is an
  ordinary AsciiChem molecule. `Polymer.children()` is empty: element
  and valence checks skip repeat-unit boundaries.
- **Peptide** (`Peptide`) —
  `peptide[Name](direction=N->C,N=<cap>,C=<cap>){residues}` with
  `direction` `N->C` (default) or `C->N`. Residues are the 20 standard
  three-letter IUPAC codes plus `Sec` and `Pyl`, separated by `-`;
  modifications are prefix (`D-`, `L-`, `Ac-`, `Boc-`, `Fmoc-`) or
  suffix (`-NH2`, `-OH`) and ride `modification`. The model keeps the
  authored residue order; renderers typeset N->C order (a `C->N`
  spelling reverses it) with terminal caps.
- **Nucleic acid** (`NucleicAcid`) —
  `nucleic[Name](direction=5->3,N=<cap>,C=<cap>){bases}` with
  `direction` `5->3` (default) or `3->5`. DNA accepts `A C G T`,
  RNA accepts `A C G U`; `T` in RNA or `U` in DNA is a mixed-alphabet
  `ParseError`. `kind` is inferred from the name (`siRNA`, `DNA`)
  else from the bases (`T` -> DNA, `U` -> RNA, default DNA). Base
  modifications are parenthesised (`C(m6A)`).
- **Canonical text** — each node round-trips through `render()`:
  polymer params emit in canonical order `n, head, tail, dispersity,
  tacticity, type, ratio` (only authored keys, no synthesized
  defaults); the `direction` parameter is always emitted for peptides
  and nucleic acids.
- **Wire and renderers** — the v1 wire forms (`polymer`, `peptide`,
  `nucleic-acid`) round-trip losslessly through `to_model_json` /
  `from_model_json`; MathML/HTML/LaTeX render repeat-unit bracket
  notation `[ ... ]_n` and sequence typography, SVG renders linear
  repeat-unit / sequence rows (the 2D structural SVG falls back to
  it), and JATS follows. CML carries all three through the `aci:`
  top-level text channel (`aci:polymer`, `aci:peptide`,
  `aci:nucleic-acid`): CML has a native `<polymer>` element, but the
  chemicalml wire carries no polymer classes, so the native mapping
  waits on the schema.
- **Linter** — `polymer_count` requires an outer `n` that is a
  positive integer or `unknown` and validates block `count`s (zero,
  leading zeros, and non-numeric values are errors);
  `biologic_sequence` reports unknown residue codes and bases outside
  a node's alphabet for directly constructed models.
- **Identity posture** — `identity` / InChI derivation rejects these
  nodes by name (`not InChI-able: polymer|peptide|nucleic-acid`).
  InChI has no layer for an unspecified degree of polymerization or
  block copolymers; peptide/nucleic sequence digests are deferred
  rather than forged.
- **HELM edge** — `asciichem.helm.parse` / `asciichem.helm.write`
  (CLI `--from helm`, `-t helm`) support a strict minimal subset: one
  `PEPTIDE1{...}` (three-letter or one-letter natural residues,
  `[dX]` D-residues), `DNA1{d(A)P...}`, or `RNA1{R(A)P...}` section
  followed by `$$$$V2.0`. Reversed direction, terminal caps,
  modifications, other chemistries and malformed HELM raise
  positioned errors (`ParseError` on ingest, `FormatError` on egress).

## Conformance claim

Verified in CI against the [asciichem-tests](https://github.com/asciichem/asciichem-tests)
corpus and [asciichem-model](https://github.com/asciichem/asciichem-model)
schemas (both cloned as siblings):

| Level | Claim |
|---|---|
| parse/reject | 100% — every corpus case parses or raises `ParseError` exactly as marked |
| L0 | 100% — emission validates against the v1 JSON Schemas |
| L1 | 100% — `render(parse(s)) == s` for every `roundTrip` case |
| L3 | 100% — `@`/`@@` chirality, directional bonds; every stereo fixture |
| SMILES | 100% — ingestion + deterministic emission, every `structure/smiles/*` fixture |
| molfile | 100% — V2000 ingestion + emission, every `structure/molfile/*` fixture |
| structure interchange | 100% — reaction SMILES, SMARTS rejection, multi-record SDF, and XYZ fixtures (suite 0.37.0) |
| L2 (MathML goldens) | 100% — byte-identical against the corpus goldens; embedded-math rows are `referenceRender` (they embed the reference's Plurimath output): the `plurimath-posture` CI job installs `plurimath` and renders them live through it, while the default math-less posture skips them — a posture, not a failure |
| linter | 100% — every engine-independent case plus this run's engine posture (suite 0.11.0); CI runs both postures (no-engine and rdkit) |
| resolver | 100% — recorded-source replay, provenance, TTL caching, per-source failure isolation (suite 0.11.0) |
| citation | 100% — byte-identical dataset bibitem goldens, emitted through leptris (suite 0.11.0) |
| CML round-trip | 100% — three-way (parse → CML → parse → text) every `cml-roundtrip` fixture (23/23), through leptris with the `aci:` extension channels (atom attributes, top-level constructs — crystal/spectrum/calculation/zmatrix/mechanism included, groups, reaction conditions) |
| mechanism flows | 100% — every `mechanisms.json` fixture's per-step electron-flow markers, keyed by step label (suite 0.11.0) |
| html / latex | byte parity with the reference formatters — gated through the CLI family's `convert -t html` / `-t latex` cases |
| cli | 100% — the offline command set (`convert`, `lint` + `--json`, `validate`, `roundtrip`, `parse-cml`, `version`, `tree`) at 22/22 (suite 0.11.0), dispatched in-process |
| Resolver / InChI | offline validators + engine seam — `asciichem.inchi` wraps RDKit via the `inchi` extra; live resolution needs network |
| rinchi (reaction identity) | 100% — the full 36-case corpus family byte-exact in the chemomer posture (derive: the five oracle lines from every RXNfile edge and the identifier line from every RDfile edge; decode: role-resolved components, forced-equilibrium readings order-free); CI runs both postures (no-engine skips with a reported posture) — `asciichem.rinchi` wraps the chemomer engine via the `rinchi` extra |

### Conformance levels

Mapped onto the ecosystem's formal levels — see
[the levels document](https://www.asciichem.org/guides/conformance-levels/):

| Level | Claim |
|---|---|
| L0 notation | **yes** — parse/reject and canonical Text round-trip at 100% |
| L1 semantics | **yes** — wire emission validates against the v1 JSON Schemas (corpus `L0` gate at 100%) |
| L2 render | **yes** — canonical text, wire, MathML goldens, SVG byte-exact with the TypeScript implementation |
| L3 stereo | **yes** — `@`/`@@` chirality, directional bonds |
| L4 identity | engine seam + offline identity cross-check — linter diagnostics gate at 100% (engine-posture aware); derivation wraps RDKit via the `inchi` extra |

## Development

```sh
pip install -e ".[dev]"
python -m pytest           # unit + corpus conformance (siblings cloned)
```

## Verifying releases

Each GitHub Release attaches the built wheel and sdist, a CycloneDX SBOM
(`sbom.cdx.json`), and GitHub build-provenance (SLSA) attestations for
both artifacts. After downloading the release assets, verify them with
the GitHub CLI:

```sh
gh attestation verify asciichem-*.whl --repo asciichem/asciichem-py
gh attestation verify asciichem-*.tar.gz --repo asciichem/asciichem-py
```

PyPI uploads carry PEP 740 attestations in addition.

## License

BSD-2-Clause — same as the rest of the AsciiChem ecosystem.
