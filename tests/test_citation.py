"""Unit coverage for the citation track (asciichem.citation) - mirrors
of the reference gem's citation specs: source profiles, the provenance
note, rejection of provenance-less substances, and the cite syntax
(@cite property annotations resolved through the resolver)."""
import json
import tempfile
from pathlib import Path

import pytest

from asciichem import citation, parse_text
from asciichem.model import AsciiChemError
from asciichem import resolver
from asciichem.resolver.substance import (Identifier, Provenance, Property,
                                          Substance)

PUBCHEM_ASPIRIN = {
    "PropertyTable": {"Properties": [{
        "CID": 2244,
        "CanonicalSMILES": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "MolecularFormula": "C9H8O4",
        "MolecularWeight": "180.16",
        "IUPACName": "2-acetyloxybenzoic acid",
        "InChI": "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)",
        "InChIKey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
    }]}}


class RecordedFetch:
    def __init__(self, body):
        self.body = body if body is None else \
            (json.dumps(body) if isinstance(body, dict) else body)

    def get(self, url, headers=None):
        return self.body


@pytest.fixture(autouse=True)
def hermetic_key_chain(monkeypatch):
    from asciichem.resolver import common_chemistry

    monkeypatch.delenv("COMMON_CHEMISTRY_API_KEY", raising=False)
    monkeypatch.setattr(common_chemistry, "KEY_FILE",
                        Path("/nonexistent/cas-common-chemistry-api.key"))


def pubchem_aspirin(cache):
    return resolver.resolve(
        value="50-78-2", convention="cas", sources=["pubchem"],
        fetch=RecordedFetch(PUBCHEM_ASPIRIN), cache=cache,
        now="2026-01-05T09:30:00Z")


@pytest.fixture
def cache():
    return resolver.Cache(dir=Path(tempfile.mkdtemp(prefix="asciichem-cite-")))


def test_builds_a_dataset_bibitem_from_a_resolved_substance(cache):
    xml = citation.to_xml(pubchem_aspirin(cache))
    assert 'type="dataset"' in xml
    assert "2-acetyloxybenzoic acid" in xml
    assert "PubChem CID 2244" in xml
    assert "https://pubchem.ncbi.nlm.nih.gov/compound/2244" in xml
    assert '<date type="accessed">' in xml
    assert "<on>2026-01-05</on>" in xml
    assert 'id="PubChemCID2244"' in xml


def test_carries_every_identifier_as_keywords(cache):
    xml = citation.to_xml(pubchem_aspirin(cache))
    assert "inchikey=BSYNRYMUTXBXSQ-UHFFFAOYSA-N" in xml
    assert "canonical-smiles=CC(=O)OC1=CC=CC=C1C(=O)O" in xml


def test_provenance_note_survives_into_the_document(cache):
    xml = citation.to_xml(pubchem_aspirin(cache))
    assert '<note type="provenance">' in xml
    assert "Retrieved from pubchem" in xml
    assert "PubChem, U.S. National Library of Medicine" in xml


def test_source_version_in_the_note():
    provenance = Provenance(source="example",
                            retrieved_at="2026-11-10T00:00:00Z",
                            source_version="2026.11",
                            attribution="Example Data Source")
    substance = Substance(identifiers=[Identifier(value="50-78-2",
                                                  convention="cas",
                                                  provenance=provenance)])
    xml = citation.to_xml(substance)
    assert "Retrieved from example; version 2026.11; Example Data Source" in xml


def test_note_suppressed_when_it_would_say_nothing_beyond_the_source():
    provenance = Provenance(source="example",
                            retrieved_at="2026-11-10T00:00:00Z")
    substance = Substance(identifiers=[Identifier(value="50-78-2",
                                                  convention="cas",
                                                  provenance=provenance)])
    xml = citation.to_xml(substance)
    assert "<note" not in xml
    # The default profile names the docidentifier after the first
    # identifier and the publisher after the source itself.
    assert '<docidentifier type="example">cas: 50-78-2</docidentifier>' in xml
    assert "<name>example</name>" in xml
    assert 'id="cas50782"' in xml


def test_raises_for_substances_without_provenance():
    bare = Substance(identifiers=[Identifier(value="50-78-2",
                                             convention="cas")])
    with pytest.raises(AsciiChemError, match="no provenance"):
        citation.bibitem(bare)


def test_payload_fields_are_available_without_xml(cache):
    payload = citation.bibitem(pubchem_aspirin(cache))
    assert payload.bibitem_type == "dataset"
    assert payload.docidentifier_type == "pubchem"
    assert payload.publisher == "PubChem, U.S. National Library of Medicine"
    assert payload.accessed_on == "2026-01-05"
    assert payload.note.startswith("Retrieved from pubchem")


def test_derived_id_strips_non_word_characters():
    assert citation.derived_id("PubChem CID 2244") == "PubChemCID2244"
    assert citation.derived_id("CAS RN 50-78-2") == "CASRN50782"
    assert citation.derived_id("cas: 50-78-2") == "cas50782"
    assert citation.derived_id("///") is None


def test_for_molecule_resolves_one_bibitem_per_cited_source(cache):
    formula = parse_text('H_2O @name("water") @cite("pubchem")')
    molecule = formula.nodes[0]
    assert molecule.properties[-1] == {"title": "cite", "value": "pubchem"}
    pairs = citation.for_molecule(molecule, cache=cache,
                                  fetch=RecordedFetch(PUBCHEM_ASPIRIN))
    assert [source for source, _ in pairs] == ["pubchem"]
    assert 'type="dataset"' in pairs[0][1].title or pairs[0][1].bibitem_type \
        == "dataset"


def test_for_molecule_empty_without_cite_annotations(cache):
    molecule = parse_text('H_2O @name("water")').nodes[0]
    assert citation.for_molecule(molecule, cache=cache) == []


def test_for_molecule_respects_the_allow_list(cache):
    molecule = parse_text('H_2O @name("water") @cite("pubchem") '
                          '@cite("opsin")').nodes[0]
    pairs = citation.for_molecule(molecule, cache=cache,
                                  fetch=RecordedFetch(PUBCHEM_ASPIRIN),
                                  sources=["pubchem"])
    assert [source for source, _ in pairs] == ["pubchem"]


def test_for_molecule_requires_a_resolvable_identifier(cache):
    molecule = parse_text("H_2O @cite(\"pubchem\")").nodes[0]
    with pytest.raises(AsciiChemError, match="no resolvable identifier"):
        citation.for_molecule(molecule, cache=cache,
                              fetch=RecordedFetch(PUBCHEM_ASPIRIN))


# -- format writers (#349) -----------------------------------------------

def test_writes_a_bibtex_entry_with_deterministic_key_note_and_url(cache):
    bibtex = citation.to_bibtex(pubchem_aspirin(cache))
    assert bibtex.startswith("@misc{BSYNRYMUTXBXSQ-UHFFFAOYSA-N,")
    assert ("  title = {2-acetyloxybenzoic acid - PubChem, U.S. National "
            "Library of Medicine substance record},") in bibtex
    assert "  year = {2026}," in bibtex
    assert ("  howpublished = {\\url{"
            "https://pubchem.ncbi.nlm.nih.gov/compound/2244}},") in bibtex
    assert ("  note = {PubChem CID 2244; source: pubchem; retrieved: "
            "2026-01-05; Retrieved from pubchem; PubChem, U.S. National "
            "Library of Medicine}") in bibtex
    assert bibtex.endswith("}")


def test_bibtex_escapes_latex_special_characters():
    provenance = Provenance(source="common_chemistry",
                            retrieved_at="2026-01-05T09:30:00Z",
                            attribution="CAS Common Chemistry (CC BY-NC 4.0)")
    substance = Substance(identifiers=[Identifier(
        value="50-78-2", convention="cas", provenance=provenance)])
    bibtex = citation.to_bibtex(substance)
    assert r"common\_chemistry" in bibtex
    assert bibtex.startswith("@misc{common_chemistry:cas:50-78-2,")


def test_bibtex_escapes_every_special_character():
    provenance = Provenance(source="example",
                            retrieved_at="2026-01-05T09:30:00Z")
    substance = Substance(
        preferred_name="A\\B{C}D&E%F$G#H_I~J^K",
        identifiers=[Identifier(value="X", convention="cas",
                                provenance=provenance)])
    bibtex = citation.to_bibtex(substance)
    expected = (r"A\textbackslash{}B\{C\}D\&E\%F\$G\#H\_I"
                r"\textasciitilde{}J\textasciicircum{}K - example "
                "substance record")
    assert f"  title = {{{expected}}}," in bibtex


def test_entry_key_falls_back_to_sanitized_source_convention_value():
    provenance = Provenance(source="example",
                            retrieved_at="2026-01-05T09:30:00Z")
    substance = Substance(identifiers=[Identifier(
        value="a b/c", convention="cas", provenance=provenance)])
    assert citation.to_bibtex(substance).startswith(
        "@misc{example:cas:a_b_c,")


def test_writes_a_csl_json_dataset_item(cache):
    substance = pubchem_aspirin(cache)
    item = json.loads(citation.to_csl_json(substance))
    assert item["id"] == "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    assert item["type"] == "dataset"
    assert item["title"] == (
        "2-acetyloxybenzoic acid - PubChem, U.S. National Library of "
        "Medicine substance record")
    assert item["publisher"] == "PubChem, U.S. National Library of Medicine"
    assert item["URL"] == "https://pubchem.ncbi.nlm.nih.gov/compound/2244"
    assert item["accessed"] == {"date-parts": [[2026, 1, 5]]}
    assert item["note"] == (
        "PubChem CID 2244; source: pubchem; retrieved: 2026-01-05; "
        "Retrieved from pubchem; PubChem, U.S. National Library of Medicine")
    assert "inchikey=BSYNRYMUTXBXSQ-UHFFFAOYSA-N" in item["keyword"]
    # Compact, fixed key order.
    assert list(item) == ["id", "type", "title", "publisher", "URL",
                          "accessed", "note", "keyword"]
    assert citation.to_csl_json(substance).startswith(
        '{"id":"BSYNRYMUTXBXSQ-UHFFFAOYSA-N","type":"dataset",')


def test_csl_json_omits_the_url_when_the_source_has_no_link():
    provenance = Provenance(source="example",
                            retrieved_at="2026-01-05T09:30:00Z")
    substance = Substance(identifiers=[Identifier(value="50-78-2",
                                                  convention="cas",
                                                  provenance=provenance)])
    item = json.loads(citation.to_csl_json(substance))
    assert "URL" not in item
    assert list(item) == ["id", "type", "title", "publisher",
                          "accessed", "note", "keyword"]


def test_writes_a_ris_data_record_with_the_documented_fields(cache):
    ris = citation.to_ris(pubchem_aspirin(cache))
    lines = ris.split("\n")
    assert lines[0] == "TY  - DATA"
    assert lines[1].startswith("TI  - 2-acetyloxybenzoic acid - ")
    assert lines[2] == "AU  - PubChem, U.S. National Library of Medicine"
    assert lines[3] == "PY  - 2026"
    assert lines[4] == "UR  - https://pubchem.ncbi.nlm.nih.gov/compound/2244"
    assert lines[5].startswith("N1  - PubChem CID 2244; source: pubchem;")
    assert lines[6] == "ID  - BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    assert "KW  - inchikey=BSYNRYMUTXBXSQ-UHFFFAOYSA-N" in lines
    assert lines[-1] == "ER  - "
    assert not ris.endswith("\n")


def test_ris_omits_the_url_field_when_the_source_has_no_link():
    provenance = Provenance(source="example",
                            retrieved_at="2026-01-05T09:30:00Z")
    substance = Substance(identifiers=[Identifier(value="50-78-2",
                                                  convention="cas",
                                                  provenance=provenance)])
    ris = citation.to_ris(substance)
    assert "UR  - " not in ris
    assert ris.endswith("\nER  - ")


def test_write_dispatches_with_relaton_as_the_default(cache):
    substance = pubchem_aspirin(cache)
    assert citation.write(substance) == citation.to_xml(substance)
    assert citation.write(substance, "relaton") == citation.to_xml(substance)
    assert citation.write(substance, "bibtex") == \
        citation.to_bibtex(substance)
    for alias in ("csl", "csl-json", "csl_json"):
        assert citation.write(substance, alias) == \
            citation.to_csl_json(substance)
    assert citation.write(substance, "ris") == citation.to_ris(substance)
    with pytest.raises(AsciiChemError, match="unknown citation format"):
        citation.write(substance, "endnote")
    with pytest.raises(AsciiChemError,
                       match="formats: relaton, bibtex, csl, ris"):
        citation.write(substance, "endnote")


@pytest.mark.parametrize("source,convention,value,publisher,link,identifier", [
    ("wikidata", "wikidata-qid", "Q18216",
     "Wikidata, Wikimedia Foundation",
     "https://www.wikidata.org/wiki/Q18216", "Wikidata Q18216"),
    ("chebi", "chebi", "CHEBI:15365",
     "ChEBI, European Bioinformatics Institute (EMBL-EBI)",
     "https://www.ebi.ac.uk/chebi/searchId.do?chebiId=CHEBI:15365",
     "ChEBI CHEBI:15365"),
    ("chembl", "chembl", "CHEMBL25",
     "ChEMBL, European Bioinformatics Institute (EMBL-EBI)",
     "https://www.ebi.ac.uk/chembl/compound_report_card/CHEMBL25/",
     "ChEMBL CHEMBL25"),
])
def test_profiles_for_the_new_sources(source, convention, value,
                                      publisher, link, identifier):
    provenance = Provenance(source=source,
                            retrieved_at="2026-01-05T09:30:00Z")
    substance = Substance(identifiers=[Identifier(value=value,
                                                  convention=convention,
                                                  provenance=provenance)])
    payload = citation.bibitem(substance)
    assert payload.publisher == publisher
    assert payload.link == link
    assert payload.docidentifier == identifier
    assert payload.docidentifier_type == source


@pytest.mark.parametrize("writer", [
    citation.to_bibtex, citation.to_csl_json, citation.to_ris,
    citation.write,
])
def test_format_writers_reject_substances_without_provenance(writer):
    bare = Substance(identifiers=[Identifier(value="50-78-2",
                                             convention="cas")])
    with pytest.raises(AsciiChemError, match="no provenance"):
        writer(bare)
