"""ChEBI source adapter (#349) - the Python mirror of
`AsciiChem::Resolver::Chebi`: the ChEBI backend search API
(https://www.ebi.ac.uk/chebi/backend/api/public/es_search/). One
search per resolution; the term matches the ChEBI name, accession,
InChI, InChIKey, SMILES, and CAS registrations. CC BY 4.0 licence.

Citation profile: publisher EMBL-EBI, entry link
https://www.ebi.ac.uk/chebi/searchId.do?chebiId={accession},
identifier "ChEBI {accession}"."""
from __future__ import annotations

import json
from typing import Optional
from urllib.parse import quote_plus

from ..model import AsciiChemError
from .adapter import Adapter, Fetch, add_identifier, to_float
from .pubchem import parse_structure
from .substance import Substance

BASE = "https://www.ebi.ac.uk/chebi/backend/api/public/es_search/"


class Chebi(Adapter):
    source_name = "chebi"
    supported_conventions = ("name", "cas", "inchi", "inchikey",
                             "smiles", "canonical-smiles")

    def fetch_record(self, *, value: str, convention: str,
                     fetch: Fetch, now=None) -> Optional[Substance]:
        if not self.supports(convention):
            raise AsciiChemError(
                f"chebi does not support the {convention} convention")
        body = fetch.get(f"{BASE}?term={quote_plus(str(value))}")
        if body is None:
            return None
        try:
            payload = json.loads(body)
        except ValueError as exc:
            raise AsciiChemError(
                f"chebi returned malformed JSON: {exc}") from exc
        results = payload.get("results") or []
        source = results[0].get("_source") if results else None
        if not source:
            return None
        return self.substance_from(source, now)

    def attribution(self) -> str:
        return "ChEBI (CC BY 4.0)"

    def substance_from(self, source: dict, now=None) -> Optional[Substance]:
        provenance = self.default_provenance(now)
        identifiers: list = []
        add_identifier(identifiers, source.get("chebi_accession"),
                       "chebi", provenance)
        add_identifier(identifiers, source.get("inchikey"),
                       "inchikey", provenance)
        add_identifier(identifiers, source.get("inchi"), "inchi", provenance)
        add_identifier(identifiers, source.get("smiles"),
                       "canonical-smiles", provenance)
        if not identifiers:
            return None
        name = source.get("name")
        if name is None:
            name = source.get("ascii_name")
        return Substance(
            preferred_name=name,
            formula=source.get("formula"),
            molecular_weight=to_float(source.get("mass")),
            identifiers=identifiers,
            properties=[],
            structure=parse_structure(source.get("smiles")),
        )
