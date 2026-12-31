"""Wikidata source adapter (#349) - the Python mirror of
`AsciiChem::Resolver::Wikidata`: entity lookup over the Wikidata Query
Service (SPARQL). One query per resolution, keyed by the chemical
properties: P231 CAS, P233 canonical SMILES, P234 InChI, P235 InChIKey;
names match the English label. CC0 licence.

Citation profile: publisher Wikimedia Foundation, entity link
https://www.wikidata.org/wiki/{qid}, identifier "Wikidata {qid}"."""
from __future__ import annotations

import json
import re
from typing import Optional
from urllib.parse import quote_plus

from ..model import AsciiChemError
from .adapter import Adapter, Fetch, add_identifier
from .pubchem import parse_structure
from .substance import Substance

BASE = "https://query.wikidata.org/sparql"
FILTERS = {
    "name": '?item rdfs:label "%<value>s"@en .',
    "cas": '?item wdt:P231 "%<value>s" .',
    "inchi": '?item wdt:P234 "%<value>s" .',
    "inchikey": '?item wdt:P235 "%<value>s" .',
    "smiles": '?item wdt:P233 "%<value>s" .',
    "canonical-smiles": '?item wdt:P233 "%<value>s" .',
}
QUERY = (
    "SELECT ?item ?itemLabel ?cas ?inchi ?inchikey ?smiles WHERE { %<filter>s "
    "OPTIONAL { ?item wdt:P231 ?cas } OPTIONAL { ?item wdt:P234 ?inchi } "
    "OPTIONAL { ?item wdt:P235 ?inchikey } OPTIONAL { ?item wdt:P233 ?smiles } "
    'SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } } LIMIT 1'
)


class Wikidata(Adapter):
    source_name = "wikidata"
    supported_conventions = ("name", "cas", "inchi", "inchikey",
                             "smiles", "canonical-smiles")

    def fetch_record(self, *, value: str, convention: str,
                     fetch: Fetch, now=None) -> Optional[Substance]:
        query = self.query_for(value, convention)
        body = fetch.get(self.url_for(query))
        if body is None:
            return None
        try:
            payload = json.loads(body)
        except ValueError as exc:
            raise AsciiChemError(
                f"wikidata returned malformed JSON: {exc}") from exc
        bindings = (payload.get("results") or {}).get("bindings") or []
        if not bindings:
            return None
        return self.substance_from(bindings[0], now)

    def attribution(self) -> str:
        return "Wikidata (CC0 1.0)"

    def query_for(self, value: str, convention: str) -> str:
        try:
            filter_clause = FILTERS[str(convention)]
        except KeyError:
            raise AsciiChemError(
                f"wikidata does not support the {convention} convention"
            ) from None
        escaped = _escape_literal(value)
        return QUERY.replace("%<filter>s",
                             filter_clause.replace("%<value>s", escaped))

    def url_for(self, query: str) -> str:
        return f"{BASE}?format=json&query={quote_plus(query)}"

    def substance_from(self, binding: dict, now=None) -> Optional[Substance]:
        provenance = self.default_provenance(now)
        item = _value_of(binding, "item")
        qid = item.split("/")[-1] if item else None
        identifiers: list = []
        add_identifier(identifiers, qid, "wikidata-qid", provenance)
        add_identifier(identifiers, _value_of(binding, "cas"), "cas", provenance)
        add_identifier(identifiers, _value_of(binding, "inchikey"),
                       "inchikey", provenance)
        add_identifier(identifiers, _value_of(binding, "inchi"),
                       "inchi", provenance)
        smiles = _value_of(binding, "smiles")
        add_identifier(identifiers, smiles, "canonical-smiles", provenance)
        if not identifiers:
            return None
        return Substance(
            preferred_name=_value_of(binding, "itemLabel"),
            identifiers=identifiers,
            properties=[],
            structure=parse_structure(smiles),
        )


def _escape_literal(value) -> str:
    return re.sub(r'["\\]', lambda match: "\\" + match.group(0), str(value))


def _value_of(binding: dict, key: str) -> Optional[str]:
    entry = binding.get(key)
    return entry.get("value") if isinstance(entry, dict) else None
