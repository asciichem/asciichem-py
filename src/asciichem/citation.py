"""Citation track (TODO.v2 08; TODO.impl 44) - the Python mirror of
`AsciiChem::Citation`: a bibitem is a function of (substance, source)
- one dataset-type Relaton bibitem per source the user chooses to
cite, because two databases agreeing on a substance are still two
different documents.

Source-specific fields (link shape, publisher string, docidentifier
scheme) live in PROFILES; adding a source is one entry (OCP).

The bibitem XML is BUILT and SERIALIZED through leptris (the
mandated serialization layer, the family's lxml-shaped binding of
libleptris): `relaton_payload` assembles the typed Bibitem payload
and `to_xml` emits it via leptris's programmatic construction API
(Document.create / create_child / set / .text) and serializer - no
hand-rolled XML strings; escaping, well-formedness, and the
emitted bytes all come from libleptris. The corpus citation goldens
are byte-captures of the reference implementation's emission for the
same substances; a wire-shape change re-records them against the
reference in a corpus PR - never per-implementation."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, cast

from leptris import Document, tostring

from .model import AsciiChemError, Molecule
from .resolver import Cache, Fetch, Substance, adapters as source_adapters
from .resolver.substance import Provenance

# The relaton-models schema version relaton-bib 2.1.9 renders on
# every bibitem (`Relaton.schema_versions["relaton-models"]`); the
# goldens pin it, so a relaton ride that bumps it re-records them
# deliberately.
SCHEMA_VERSION = "v1.5.6"


class CitationError(AsciiChemError):
    pass


@dataclass
class Profile:
    """Source-specific citation profile. Default fields fall back to
    the substance's provenance."""
    publisher: Optional[str] = None
    link_for: Callable[[Substance], Optional[str]] = lambda s: None
    identifier_for: Callable[[Substance], Optional[str]] = lambda s: None


def _pubchem_link(substance: Substance) -> Optional[str]:
    cid = substance.identifier_value("pubchem-cid")
    return f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}" if cid else None


def _pubchem_identifier(substance: Substance) -> Optional[str]:
    cid = substance.identifier_value("pubchem-cid")
    return f"PubChem CID {cid}" if cid else None


def _cc_link(substance: Substance) -> Optional[str]:
    cas = substance.identifier_value("cas")
    return f"https://commonchemistry.cas.org/detail?cas_rn={cas}" if cas else None


def _cc_identifier(substance: Substance) -> Optional[str]:
    cas = substance.identifier_value("cas")
    return f"CAS RN {cas}" if cas else None


def _wikidata_link(substance: Substance) -> Optional[str]:
    qid = substance.identifier_value("wikidata-qid")
    return f"https://www.wikidata.org/wiki/{qid}" if qid else None


def _wikidata_identifier(substance: Substance) -> Optional[str]:
    qid = substance.identifier_value("wikidata-qid")
    return f"Wikidata {qid}" if qid else None


def _chebi_link(substance: Substance) -> Optional[str]:
    chebi_id = substance.identifier_value("chebi")
    return (f"https://www.ebi.ac.uk/chebi/searchId.do?chebiId={chebi_id}"
            if chebi_id else None)


def _chebi_identifier(substance: Substance) -> Optional[str]:
    chebi_id = substance.identifier_value("chebi")
    return f"ChEBI {chebi_id}" if chebi_id else None


def _chembl_link(substance: Substance) -> Optional[str]:
    chembl_id = substance.identifier_value("chembl")
    return (f"https://www.ebi.ac.uk/chembl/compound_report_card/"
            f"{chembl_id}/" if chembl_id else None)


def _chembl_identifier(substance: Substance) -> Optional[str]:
    chembl_id = substance.identifier_value("chembl")
    return f"ChEMBL {chembl_id}" if chembl_id else None


def _default_identifier(substance: Substance) -> Optional[str]:
    key = substance.identifiers[0] if substance.identifiers else None
    return f"{key.convention}: {key.value}" if key else None


# The known sources. Keys are the resolver's source names.
PROFILES: dict[str, Profile] = {
    "pubchem": Profile(
        publisher="PubChem, U.S. National Library of Medicine",
        link_for=_pubchem_link,
        identifier_for=_pubchem_identifier,
    ),
    "common_chemistry": Profile(
        publisher="CAS Common Chemistry",
        link_for=_cc_link,
        identifier_for=_cc_identifier,
    ),
    "wikidata": Profile(
        publisher="Wikidata, Wikimedia Foundation",
        link_for=_wikidata_link,
        identifier_for=_wikidata_identifier,
    ),
    "chebi": Profile(
        publisher="ChEBI, European Bioinformatics Institute (EMBL-EBI)",
        link_for=_chebi_link,
        identifier_for=_chebi_identifier,
    ),
    "chembl": Profile(
        publisher="ChEMBL, European Bioinformatics Institute (EMBL-EBI)",
        link_for=_chembl_link,
        identifier_for=_chembl_identifier,
    ),
}

# The fallback profile for sources without a dedicated entry: no
# publisher override, no link, and the document identifier is the
# substance's first identifier.
DEFAULT_PROFILE = Profile(identifier_for=_default_identifier)

# The citation format writers (#349): Relaton XML (default), BibTeX,
# CSL-JSON, and RIS.
FORMATS = ("relaton", "bibtex", "csl", "ris")

# LaTeX special-character escapes for BibTeX field values.
BIBTEX_ESCAPES = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}",
    "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


@dataclass
class Bibitem:
    """The dataset bibitem payload: the version-independent fields the
    citation track assembles, translated to the wire shape by
    `to_xml`."""
    bibitem_type: str
    title: str
    docidentifier_type: str
    docidentifier: str
    publisher: str
    accessed_on: str
    link: Optional[str] = None
    keywords: list = field(default_factory=list)
    note: Optional[str] = None


def bibitem(substance: Substance) -> Bibitem:
    """Builds the Relaton dataset-type bibitem payload for the
    substance as cited from its recorded source. Raises when the
    substance carries no provenance (hand-built, not resolved)."""
    provenance = _require_provenance(substance)
    profile = PROFILES.get(provenance.source, DEFAULT_PROFILE)
    fields = _fields(substance, profile, provenance)
    return Bibitem(
        bibitem_type="dataset",
        title=fields["title"],
        docidentifier_type=fields["docidentifier_type"],
        docidentifier=fields["docidentifier"],
        publisher=fields["publisher"],
        accessed_on=fields["accessed_on"],
        link=fields["link"],
        keywords=fields["keywords"],
        note=fields["note"],
    )


def to_xml(substance: Substance) -> str:
    """The bibitem XML (what a document pipeline embeds)."""
    return _serialize(bibitem(substance))


def write(substance: Substance, format: str = "relaton") -> str:
    """The citation format writers (#349): Relaton XML (default),
    BibTeX, CSL-JSON, and RIS. One citation per (substance, source)."""
    name = str(format)
    if name == "relaton":
        return to_xml(substance)
    if name == "bibtex":
        return to_bibtex(substance)
    if name in ("csl", "csl-json", "csl_json"):
        return to_csl_json(substance)
    if name == "ris":
        return to_ris(substance)
    raise CitationError(
        f"unknown citation format {format!r} "
        f"(formats: {', '.join(FORMATS)})")


def to_bibtex(substance: Substance) -> str:
    """BibTeX @misc entry: deterministic key (InChIKey else
    source:convention:value), title, year, howpublished = \\url{link}
    when the source has a link, and a note carrying the identifier,
    source, retrieval date, and provenance attribution."""
    data = _citation_data(substance)
    lines = ["@misc{" + data["key"] + ","]
    lines.append(f"  title = {{{_bibtex_escape(data['title'])}}},")
    lines.append(f"  year = {{{data['year']}}},")
    if data["link"]:
        lines.append("  howpublished = {\\url{" + data["link"] + "}},")
    lines.append(f"  note = {{{_bibtex_escape(data['note'])}}}")
    lines.append("}")
    return "\n".join(lines)


def to_csl_json(substance: Substance) -> str:
    """CSL-JSON item (one object, compact, fixed key order)."""
    data = _citation_data(substance)
    item: dict = {
        "id": data["key"],
        "type": "dataset",
        "title": data["title"],
        "publisher": data["publisher"],
    }
    if data["link"]:
        item["URL"] = data["link"]
    item["accessed"] = {
        "date-parts": [[int(part) for part in data["accessed_on"].split("-")]]
    }
    item["note"] = data["note"]
    item["keyword"] = ", ".join(data["keywords"])
    return json.dumps(item, separators=(",", ":"), ensure_ascii=False)


def to_ris(substance: Substance) -> str:
    """RIS record: TY DATA with TI/AU/PY/UR/N1/ID/KW fields and the
    ER terminator."""
    data = _citation_data(substance)
    lines = ["TY  - DATA",
             f"TI  - {data['title']}",
             f"AU  - {data['publisher']}",
             f"PY  - {data['year']}"]
    if data["link"]:
        lines.append(f"UR  - {data['link']}")
    lines.append(f"N1  - {data['note']}")
    lines.append(f"ID  - {data['key']}")
    for keyword in data["keywords"]:
        lines.append(f"KW  - {keyword}")
    lines.append("ER  - ")
    return "\n".join(lines)


def relaton_payload(substance: Substance) -> Bibitem:
    """Alias of `bibitem` (the payload-building half, exposed for
    consumers that want the fields without the XML)."""
    return bibitem(substance)


def for_molecule(molecule: Molecule, cache: Optional[Cache] = None,
                 fetch: Optional[Fetch] = None,
                 sources=None) -> list[tuple[str, Bibitem]]:
    """The cite syntax (TODO.impl 45): a molecule annotated
    `@cite("pubchem")` (a property annotation - the grammar needs no
    extension) declares *which source to cite it from*. This resolves
    the molecule's identifiers and emits one bibitem per cited
    source. Returns (source, Bibitem) pairs; empty when the molecule
    has no @cite annotations.

    `sources` limits the citable set (an allow-list): cited sources
    outside it are skipped - the document pipeline (the metanorma
    plugin's `asciichem-sources` attribute) warns about the
    exclusions; the library stays silent and total."""
    citable = _citation_sources(molecule)
    if sources is not None:
        citable = [s for s in citable if s in [str(x) for x in sources]]
    if not citable:
        return []

    convention, value = _lookup_key(molecule)
    if not value:
        raise CitationError(
            "molecule carries no resolvable identifier for citation "
            "(annotate @cas/@inchikey/@smiles or @name)")

    pairs = []
    for source in citable:
        adapter_class = source_adapters.get(source)
        if adapter_class is None:
            continue
        substance = adapter_class().resolve(value=value,
                                            convention=convention,
                                            cache=cache, fetch=fetch)
        if substance is None:
            continue
        pairs.append((source, bibitem(substance)))
    return pairs


# -- payload fields ------------------------------------------------------

def _require_provenance(substance: Substance) -> Provenance:
    provenance = substance.provenance
    if provenance is None or not provenance.source:
        raise CitationError(
            "substance has no provenance - resolve it first "
            "(asciichem.resolver)")
    return provenance


def _fields(substance: Substance, profile: Profile,
            provenance: Provenance) -> dict:
    """The version-independent citation fields shared by every format
    writer: the Relaton payload and the plain-text formats."""
    publisher = profile.publisher or provenance.source
    identifier = profile.identifier_for(substance) or \
        f"{provenance.source} substance"
    return {
        "title": f"{_title_base(substance)} - {publisher} substance record",
        "docidentifier_type": provenance.source,
        "docidentifier": identifier,
        "publisher": publisher,
        "accessed_on": _accessed_on(provenance),
        "link": profile.link_for(substance),
        "keywords": [f"{i.convention}={i.value}" for i in substance.identifiers],
        "note": provenance.note_text(),
    }


def _citation_data(substance: Substance) -> dict:
    """The citation fields shared by the plain-text formats (BibTeX,
    CSL-JSON, RIS): the Relaton fields plus the deterministic entry
    key, year, and note text."""
    provenance = _require_provenance(substance)
    profile = PROFILES.get(provenance.source, DEFAULT_PROFILE)
    fields = _fields(substance, profile, provenance)
    return {
        "key": _entry_key(substance, provenance),
        "title": fields["title"],
        "publisher": fields["publisher"],
        "year": fields["accessed_on"][:4],
        "accessed_on": fields["accessed_on"],
        "link": fields["link"],
        "keywords": fields["keywords"],
        "note": _note_text(fields, provenance),
    }


def _entry_key(substance: Substance, provenance: Provenance) -> str:
    """Deterministic entry key: the InChIKey when present, otherwise
    source:convention:value of the first identifier, sanitized to
    BibTeX-key-safe characters."""
    key = substance.identifier_value("inchikey")
    if key:
        return key
    first = substance.identifiers[0] if substance.identifiers else None
    raw = (f"{provenance.source}:{first.convention}:{first.value}"
           if first else str(provenance.source))
    return re.sub(r"[^A-Za-z0-9:._-]", "_", raw)


def _note_text(fields: dict, provenance: Provenance) -> str:
    """The note: identifier, source, retrieval date, and the
    provenance sentence (version + attribution) when it has content."""
    parts = [fields["docidentifier"], f"source: {provenance.source}",
             f"retrieved: {fields['accessed_on']}"]
    provenance_note = provenance.note_text()
    if provenance_note:
        parts.append(provenance_note)
    return "; ".join(part for part in parts if part)


def _bibtex_escape(text: str) -> str:
    return "".join(BIBTEX_ESCAPES.get(char, char) for char in str(text))


def _title_base(substance: Substance) -> str:
    return (substance.preferred_name
            or substance.identifier_value("cas")
            or substance.identifier_value("inchikey")
            or "Substance")


def _accessed_on(provenance: Provenance) -> str:
    if provenance.retrieved_at:
        return provenance.retrieved_at[:10]
    return time.strftime("%Y-%m-%d", time.gmtime())


def _citation_sources(molecule: Molecule) -> list[str]:
    """The property annotation whose title is "cite": values are the
    source names to cite from."""
    return [p["value"] for p in molecule.properties
            if p.get("title") == "cite" and p.get("value")]


def _lookup_key(molecule: Molecule) -> tuple[str, Optional[str]]:
    """First identifier the resolver can look up by, in preference
    order: unambiguous registry keys before names."""
    for identifier in molecule.identifiers:
        if identifier.convention in ("cas", "inchikey", "pubchem-cid",
                                     "chebi", "chembl", "wikidata-qid"):
            return identifier.convention, identifier.value
    if molecule.names:
        return "name", molecule.names[0].content
    return "", None


# -- XML emission (through leptris) --------------------------------------

def derived_id(docidentifier: str) -> Optional[str]:
    """The bibitem `id`: relaton derives it from the document
    identifier by stripping every non-word character (ASCII letters,
    digits, underscore). An identifier that reduces to nothing
    carries no id."""
    id_chars = [c for c in docidentifier
                if c.isascii() and (c.isalnum() or c == "_")]
    return "".join(id_chars) or None


def _serialize(payload: Bibitem) -> str:
    """Serializes through leptris: the document is built with
    leptris's construction API and emitted with its serializer (two-
    space indentation, no XML declaration, self-closing empty
    elements) - the Relaton bibitem emission shape the goldens pin."""
    document = Document.create()
    root = document.create_element("bibitem")
    id_value = derived_id(payload.docidentifier)
    if id_value:
        root.set("id", id_value)
    root.set("type", payload.bibitem_type)
    root.set("schema-version", SCHEMA_VERSION)

    title = root.create_child("title")
    title.set("type", "main")
    title.text = payload.title

    if payload.link:
        uri = root.create_child("uri")
        uri.set("type", "src")
        uri.text = payload.link

    docidentifier = root.create_child("docidentifier")
    docidentifier.set("type", payload.docidentifier_type)
    docidentifier.text = payload.docidentifier

    date = root.create_child("date")
    date.set("type", "accessed")
    on = date.create_child("on")
    on.text = payload.accessed_on

    contributor = root.create_child("contributor")
    role = contributor.create_child("role")
    role.set("type", "publisher")
    organization = contributor.create_child("organization")
    name = organization.create_child("name")
    name.text = payload.publisher

    if payload.note:
        note = root.create_child("note")
        note.set("type", "provenance")
        note.text = payload.note

    for keyword in payload.keywords:
        keyword_element = root.create_child("keyword")
        vocab = keyword_element.create_child("vocab")
        vocab.text = keyword

    document.set_root(root)
    return cast(str, tostring(document, pretty_print=True, encoding="unicode"))
