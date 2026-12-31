"""ChEMBL source adapter (#349) - the Python mirror of
`AsciiChem::Resolver::Chembl`: the ChEMBL molecule resource
(https://www.ebi.ac.uk/chembl/api/data/molecule.json). One filtered
request per resolution: pref_name for names, standard_inchi_key /
standard_inchi for InChI keys and strings, canonical_smiles flexmatch
for SMILES. CC BY-SA 3.0 licence.

Citation profile: publisher EMBL-EBI, entry link
https://www.ebi.ac.uk/chembl/compound_report_card/{chembl_id}/,
identifier "ChEMBL {chembl_id}"."""
from __future__ import annotations

import json
from typing import Optional
from urllib.parse import quote_plus

from ..model import AsciiChemError
from .adapter import Adapter, Fetch, add_identifier, to_float
from .pubchem import parse_structure
from .substance import Substance

BASE = "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
PARAMS = {
    "name": "pref_name__iexact",
    "inchi": "molecule_structures__standard_inchi",
    "inchikey": "molecule_structures__standard_inchi_key",
    "smiles": "molecule_structures__canonical_smiles__flexmatch",
    "canonical-smiles": "molecule_structures__canonical_smiles__flexmatch",
}


class Chembl(Adapter):
    source_name = "chembl"
    supported_conventions = ("name", "inchi", "inchikey", "smiles",
                             "canonical-smiles")

    def fetch_record(self, *, value: str, convention: str,
                     fetch: Fetch, now=None) -> Optional[Substance]:
        body = fetch.get(self.url_for(value, convention))
        if body is None:
            return None
        try:
            payload = json.loads(body)
        except ValueError as exc:
            raise AsciiChemError(
                f"chembl returned malformed JSON: {exc}") from exc
        molecules = payload.get("molecules") or []
        molecule = molecules[0] if molecules else None
        if not molecule:
            return None
        return self.substance_from(molecule, now)

    def attribution(self) -> str:
        return "ChEMBL (CC BY-SA 3.0)"

    def url_for(self, value: str, convention: str) -> str:
        try:
            param = PARAMS[str(convention)]
        except KeyError:
            raise AsciiChemError(
                f"chembl does not support the {convention} convention"
            ) from None
        return f"{BASE}?{param}={quote_plus(str(value))}"

    def substance_from(self, molecule: dict, now=None) -> Optional[Substance]:
        provenance = self.default_provenance(now)
        structures = molecule.get("molecule_structures") or {}
        properties = molecule.get("molecule_properties") or {}
        identifiers: list = []
        add_identifier(identifiers, molecule.get("molecule_chembl_id"),
                       "chembl", provenance)
        add_identifier(identifiers, structures.get("standard_inchi_key"),
                       "inchikey", provenance)
        add_identifier(identifiers, structures.get("standard_inchi"),
                       "inchi", provenance)
        add_identifier(identifiers, structures.get("canonical_smiles"),
                       "canonical-smiles", provenance)
        if not identifiers:
            return None
        return Substance(
            preferred_name=molecule.get("pref_name"),
            formula=properties.get("full_molformula"),
            molecular_weight=to_float(properties.get("full_mwt")),
            identifiers=identifiers,
            properties=[],
            structure=parse_structure(structures.get("canonical_smiles")),
        )
