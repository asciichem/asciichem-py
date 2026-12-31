"""Unit coverage for the resolver (asciichem.resolver) - mirrors of
the reference gem's resolver specs: registry fan-out, first-answer
wins, per-source failure isolation, cross-check conflict, TTL cache
offline service, the canonical wire substance-record round trip, and
the Common Chemistry key chain (hermetic: no real key enters these
specs)."""
import hashlib
import json
import tempfile
from pathlib import Path

import pytest

from asciichem.model import AsciiChemError
from asciichem import resolver
from asciichem.resolver import common_chemistry
from asciichem.resolver.substance import Identifier, Provenance, Substance
from asciichem.wire import substance_from_wire, substance_to_wire

PUBCHEM_ASPIRIN = {
    "PropertyTable": {"Properties": [{
        "CID": 2244,
        "CanonicalSMILES": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "IsomericSMILES": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "MolecularFormula": "C9H8O4",
        "MolecularWeight": "180.16",
        "IUPACName": "2-acetyloxybenzoic acid",
        "InChI": "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)",
        "InChIKey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
    }]}}

CC_ASPIRIN = {
    "rn": "50-78-2", "name": "Aspirin", "formula": "C9H8O4",
    "molecularMass": 180.16,
    "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
    "inchi": "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)",
    "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
    "iupacName": "2-acetyloxybenzoic acid",
    "experimentalProperties": [],
}


class RecordedFetch:
    """Answers every request with the recorded body (the value fake,
    never a double - real injected transport)."""

    def __init__(self, body):
        self.body = body if body is None else \
            (json.dumps(body) if isinstance(body, dict) else body)
        self.calls = []

    def get(self, url, headers=None):
        self.calls.append((url, dict(headers or {})))
        return self.body


class OfflineFetch:
    @staticmethod
    def get(url, headers=None):
        raise AsciiChemError(f"network must not be touched: {url}")


@pytest.fixture(autouse=True)
def hermetic_key_chain(monkeypatch):
    monkeypatch.delenv("COMMON_CHEMISTRY_API_KEY", raising=False)
    monkeypatch.setattr(common_chemistry, "KEY_FILE",
                        Path("/nonexistent/cas-common-chemistry-api.key"))


@pytest.fixture
def cache():
    return resolver.Cache(dir=Path(tempfile.mkdtemp(prefix="asciichem-resolver-")))


PINNED = "2026-01-05T09:30:00Z"
FIXTURES = Path(__file__).parent / "fixtures" / "resolver"


def fixture_body(source: str) -> str:
    """A recorded source response from the resolver test fixtures."""
    return (FIXTURES / source / "aspirin.json").read_text(encoding="utf-8")


def test_registry_carries_the_shipped_sources_in_order():
    assert list(resolver.adapters) == [
        "pubchem", "opsin", "common_chemistry",
        "wikidata", "chebi", "chembl"]


def test_unknown_source_is_a_clear_error():
    with pytest.raises(AsciiChemError, match="unknown resolver source"):
        resolver.resolve_all(value="aspirin", convention="name",
                             sources=["nope"], fetch=OfflineFetch())


def test_pubchem_resolves_a_substance(cache):
    substance = resolver.resolve(
        value="aspirin", convention="name", sources=["pubchem"],
        fetch=RecordedFetch(PUBCHEM_ASPIRIN), cache=cache, now=PINNED)
    assert substance.preferred_name == "2-acetyloxybenzoic acid"
    assert substance.identifier_value("pubchem-cid") == "2244"
    assert substance.identifier_value("inchikey") == "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    assert substance.molecular_weight == 180.16
    assert substance.structure is not None
    provenance = substance.provenance
    assert provenance.source == "pubchem"
    assert provenance.retrieved_at == PINNED
    assert provenance.attribution == "PubChem, U.S. National Library of Medicine"


def test_pubchem_builds_the_pug_rest_url():
    adapter = resolver.PubChem()
    assert adapter.url_for("aspirin", "name") == (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/aspirin/"
        "property/CanonicalSMILES,IsomericSMILES,MolecularFormula,"
        "MolecularWeight,IUPACName,InChI,InChIKey/JSON")
    assert adapter.url_for("2244", "pubchem-cid") == (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/2244/"
        "property/CanonicalSMILES,IsomericSMILES,MolecularFormula,"
        "MolecularWeight,IUPACName,InChI,InChIKey/JSON")
    # CAS numbers are indexed as names (the Common Chemistry mirror).
    assert adapter.url_for("50-78-2", "cas") == adapter.url_for("50-78-2", "name")
    assert adapter.supports("canonical-smiles")
    assert not adapter.supports("iupac-name")


def test_pubchem_not_found_is_none(cache):
    substance = resolver.resolve(value="not-a-molecule", convention="name",
                                 sources=["pubchem"],
                                 fetch=RecordedFetch(None), cache=cache)
    assert substance is None


def test_pubchem_malformed_json_raises_a_source_error(cache):
    # Direct adapter call: the module-level resolve() isolates source
    # failures (skip, not raise) - this asserts the failure exists.
    with pytest.raises(AsciiChemError, match="malformed JSON"):
        resolver.PubChem().resolve(value="aspirin", convention="name",
                                   fetch=RecordedFetch("<html>nope</html>"),
                                   cache=cache)


def test_pubchem_keeps_unparseable_smiles_as_identifier(cache):
    payload = {"PropertyTable": {"Properties": [{
        "CID": 7, "CanonicalSMILES": "not a smiles at all",
        "MolecularFormula": "X", "MolecularWeight": "1"}]}}
    substance = resolver.resolve(value="x", convention="name",
                                 sources=["pubchem"],
                                 fetch=RecordedFetch(payload), cache=cache)
    assert substance.structure is None
    assert substance.identifier_value("canonical-smiles") == "not a smiles at all"


def test_common_chemistry_key_chain(monkeypatch, cache):
    # Explicit None = no key: the env/file lookup does not run.
    assert resolver.CommonChemistry(api_key=None).api_key is None
    # The env var feeds the default.
    monkeypatch.setenv("COMMON_CHEMISTRY_API_KEY", "env-key")
    assert resolver.CommonChemistry().api_key == "env-key"
    # The token file is the fallback.
    monkeypatch.delenv("COMMON_CHEMISTRY_API_KEY")
    key_file = Path(tempfile.mkdtemp()) / "token.key"
    key_file.write_text("file-key\n")
    monkeypatch.setattr(common_chemistry, "KEY_FILE", key_file)
    assert resolver.CommonChemistry().api_key == "file-key"
    # Neither: None.
    monkeypatch.setattr(common_chemistry, "KEY_FILE",
                        Path("/nonexistent/key"))
    assert resolver.CommonChemistry().api_key is None


def test_common_chemistry_sends_the_key_headers(cache):
    fetch = RecordedFetch(CC_ASPIRIN)
    resolver.CommonChemistry(api_key="secret").resolve(
        value="50-78-2", convention="cas", fetch=fetch, cache=cache)
    url, headers = fetch.calls[0]
    assert url == ("https://commonchemistry.cas.org/direct-api/"
                   "detail?cas_rn=50-78-2")
    assert headers == {"Accept": "application/json",
                       "x-origin": "https://commonchemistry.cas.org/api-overview",
                       "X-API-KEY": "secret"}


def test_common_chemistry_without_key_sends_no_api_header(cache):
    fetch = RecordedFetch(CC_ASPIRIN)
    resolver.CommonChemistry(api_key=None).resolve(
        value="50-78-2", convention="cas", fetch=fetch, cache=cache)
    _, headers = fetch.calls[0]
    assert "X-API-KEY" not in headers


def test_common_chemistry_carries_the_cc_by_nc_attribution(cache):
    substance = resolver.resolve(
        value="50-78-2", convention="cas", sources=["common_chemistry"],
        fetch=RecordedFetch(CC_ASPIRIN), cache=cache, now=PINNED)
    assert substance.preferred_name == "Aspirin"
    assert substance.provenance.attribution == "CAS Common Chemistry (CC BY-NC 4.0)"
    assert substance.identifier_value("iupac-name") == "2-acetyloxybenzoic acid"
    # Every identifier carries the provenance.
    assert all(i.provenance.source == "common_chemistry"
               for i in substance.identifiers)


def test_opsin_supports_only_iupac_names(cache):
    fetch = RecordedFetch("CC(C)C(C)\n")
    substance = resolver.resolve(
        value="2,3-dimethylbutane", convention="iupac-name",
        sources=["opsin"], fetch=fetch, cache=cache, now=PINNED)
    assert fetch.calls[0][0] == \
        "https://opsin.ch.cam.ac.uk/opsin/2%2C3-dimethylbutane.smiles"
    assert substance.identifier_value("canonical-smiles") == "CC(C)C(C)"
    assert substance.structure is not None
    assert substance.provenance.attribution == \
        "OPSIN, University of Cambridge Centre for Molecular Informatics"
    assert not resolver.Opsin().supports("name")


def test_resolve_all_answers_one_record_per_answering_source(cache):
    """Every answering source produces its own record; a source-level
    failure (HTTP error, rejected request) skips that source - one
    dead or key-gated endpoint must not poison the others."""
    def source(name, key=None, failing=False):
        class _Source(resolver.Adapter):
            source_name = name
            supported_conventions = ("cas",)

            def fetch_record(self, *, value, convention, fetch, now=None):
                if failing:
                    raise AsciiChemError("HTTP 401: Unauthorized")
                identifiers = [Identifier(value=value, convention="cas",
                                          provenance=self.default_provenance(now))]
                if key:
                    identifiers.append(Identifier(value=key,
                                                  convention="inchikey",
                                                  provenance=self.default_provenance(now)))
                return Substance(identifiers=identifiers)

        return _Source

    registry = {"healthy_a": source("healthy_a", key=None),
                "key_gated": source("key_gated", failing=True),
                "healthy_b": source("healthy_b", key=None)}
    results = resolver.resolve_all(value="50-78-2", convention="cas",
                                   sources=["healthy_a", "key_gated",
                                            "healthy_b"],
                                   fetch=OfflineFetch(), cache=cache,
                                   registry=registry)
    assert [s.provenance.source for s in results] == ["healthy_a", "healthy_b"]


def test_resolve_all_skips_sources_that_do_not_support_the_convention(cache):
    results = resolver.resolve_all(
        value="50-78-2", convention="cas",
        sources=["pubchem", "common_chemistry", "opsin"],
        fetch=RecordedFetch(CC_ASPIRIN), cache=cache)
    # PubChem parses the CC payload as PUG REST (no PropertyTable)
    # and answers none; OPSIN does not support "cas" at all; Common
    # Chemistry answers.
    assert [s.provenance.source for s in results] == ["common_chemistry"]


def test_resolve_checked_conflicts_on_inchikey_disagreement(cache):
    def source(name, key):
        class _Source(resolver.Adapter):
            source_name = name
            supported_conventions = ("cas",)

            def fetch_record(self, *, value, convention, fetch, now=None):
                identifiers = [Identifier(value=value, convention="cas",
                                          provenance=self.default_provenance(now))]
                if key:
                    identifiers.append(Identifier(value=key,
                                                  convention="inchikey",
                                                  provenance=self.default_provenance(now)))
                return Substance(identifiers=identifiers)

        return _Source

    registry = {"a": source("a", "AAAA-BBBB-C"),
                "b": source("b", "CCCC-DDDD-D")}
    with pytest.raises(resolver.ResolverConflict,
                       match="sources disagree on substance identity"):
        resolver.resolve_checked(value="50-78-2", convention="cas",
                                 sources=["a", "b"],
                                 fetch=RecordedFetch("x"), cache=cache,
                                 registry=registry)


def test_resolve_checked_passes_when_keys_agree(cache):
    def source(name):
        class _Source(resolver.Adapter):
            source_name = name
            supported_conventions = ("cas",)

            def fetch_record(self, *, value, convention, fetch, now=None):
                return Substance(identifiers=[
                    Identifier(value=value, convention="cas",
                               provenance=self.default_provenance(now)),
                    Identifier(value="SAME-KEY-C", convention="inchikey",
                               provenance=self.default_provenance(now))])

        return _Source

    registry = {"a": source("a"), "b": source("b")}
    winner = resolver.resolve_checked(value="50-78-2", convention="cas",
                                      sources=["a", "b"],
                                      fetch=RecordedFetch("x"),
                                      cache=cache, registry=registry)
    assert winner.identifier_value("inchikey") == "SAME-KEY-C"


def test_cache_round_trip_and_offline_service(cache):
    adapter = resolver.PubChem()
    fetch = RecordedFetch(PUBCHEM_ASPIRIN)
    first = adapter.resolve(value="aspirin", convention="name",
                            fetch=fetch, cache=cache, now=PINNED)
    assert len(fetch.calls) == 1
    # A seeded entry answers without re-fetching.
    again = adapter.resolve(value="aspirin", convention="name",
                            fetch=OfflineFetch(), cache=cache)
    assert substance_to_wire(again) == substance_to_wire(first)


def test_cache_key_formula(cache):
    assert cache.key_for("pubchem", "cas", "50-78-2") == \
        hashlib.sha256(b"pubchem:cas:50-78-2").hexdigest()
    assert cache.ttl == 604800


def test_cache_stale_entries_do_not_serve(cache, monkeypatch):
    adapter = resolver.PubChem()
    fetch = RecordedFetch(PUBCHEM_ASPIRIN)
    adapter.resolve(value="aspirin", convention="name", fetch=fetch,
                    cache=cache, now=PINNED)
    # Age the single entry past the TTL.
    entry_path = next(cache.dir.glob("*.json"))
    entry = json.loads(entry_path.read_text())
    entry["cached_at"] = "2020-01-01T00:00:00Z"
    entry_path.write_text(json.dumps(entry))
    with pytest.raises(AsciiChemError, match="network must not be touched"):
        adapter.resolve(value="aspirin", convention="name",
                        fetch=OfflineFetch(), cache=cache)


def test_refresh_bypasses_the_cache(cache):
    adapter = resolver.PubChem()
    adapter.resolve(value="aspirin", convention="name",
                    fetch=RecordedFetch(PUBCHEM_ASPIRIN), cache=cache)
    fetch = RecordedFetch(PUBCHEM_ASPIRIN)
    adapter.resolve(value="aspirin", convention="name", fetch=fetch,
                    cache=cache, refresh=True)
    assert len(fetch.calls) == 1


def test_substance_wire_round_trip():
    from asciichem.resolver.substance import Property

    provenance = Provenance(source="example", retrieved_at=PINNED,
                            source_version="2026.11",
                            attribution="Example Data Source")
    substance = Substance(
        preferred_name="Aspirin", synonyms=["acetylsalicylic acid"],
        formula="C9H8O4", molecular_weight=180.16,
        identifiers=[Identifier(value="50-78-2", convention="cas",
                                provenance=provenance),
                     Identifier(value="BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                                convention="inchikey",
                                provenance=provenance)],
        properties=[Property(name="molecular-weight", value="180.16",
                             units="g/mol", provenance=provenance)])
    wire = substance_to_wire(substance)
    assert wire["type"] == "substance-record"
    assert wire["preferredName"] == "Aspirin"
    assert wire["identifiers"][0]["provenance"]["retrievedAt"] == PINNED
    assert wire["properties"][0]["units"] == "g/mol"
    rebuilt = substance_from_wire(json.dumps(wire))
    assert substance_to_wire(rebuilt) == wire
    assert rebuilt.identifier_value("cas") == "50-78-2"
    assert rebuilt.provenance.source_version == "2026.11"


def test_provenance_note_text():
    assert Provenance(source="s").note_text() is None
    assert Provenance(source="s", retrieved_at=PINNED,
                      attribution="A").note_text() == "Retrieved from s; A"
    assert Provenance(source="s", retrieved_at=PINNED,
                      source_version="1.0").note_text() == \
        "Retrieved from s; version 1.0"
    assert Provenance(source="s", source_version="1.0",
                      attribution="A").note_text() == \
        "Retrieved from s; version 1.0; A"


def test_wikidata_registers_and_supports_the_documented_conventions():
    assert resolver.adapters["wikidata"] is resolver.Wikidata
    adapter = resolver.Wikidata()
    for convention in ("name", "cas", "inchi", "inchikey",
                       "smiles", "canonical-smiles"):
        assert adapter.supports(convention), convention


def test_wikidata_resolves_aspirin_from_the_recorded_sparql_response(cache):
    substance = resolver.Wikidata().resolve(
        value="BSYNRYMUTXBXSQ-UHFFFAOYSA-N", convention="inchikey",
        fetch=RecordedFetch(fixture_body("wikidata")), cache=cache,
        now=PINNED)
    assert substance.preferred_name == "aspirin"
    assert substance.identifier_value("wikidata-qid") == "Q18216"
    assert substance.identifier_value("cas") == "50-78-2"
    assert substance.identifier_value("inchikey") == \
        "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    assert substance.identifier_value("inchi") == (
        "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,"
        "1H3,(H,11,12)")
    assert substance.identifier_value("canonical-smiles") == \
        "CC(=O)OC1=CC=CC=C1C(=O)O"
    assert substance.structure is not None
    # Identifier order is load-bearing for citation keywords.
    assert [i.convention for i in substance.identifiers] == [
        "wikidata-qid", "cas", "inchikey", "inchi", "canonical-smiles"]
    provenance = substance.identifiers[0].provenance
    assert provenance.source == "wikidata"
    assert provenance.attribution == "Wikidata (CC0 1.0)"
    assert provenance.retrieved_at == PINNED


def test_wikidata_builds_a_sparql_url_per_convention(cache):
    fetch = RecordedFetch(None)
    adapter = resolver.Wikidata()
    for convention in ("name", "cas", "inchi", "inchikey", "smiles"):
        adapter.resolve(value="50-78-2", convention=convention,
                        fetch=fetch, cache=cache)
    urls = [url for url, _ in fetch.calls]
    assert len(urls) == 5
    assert all(url.startswith(
        "https://query.wikidata.org/sparql?format=json&query=")
        for url in urls)
    assert "wdt%3AP235" in urls[3]
    assert "rdfs%3Alabel" in urls[0]


def test_wikidata_escapes_sparql_literals():
    query = resolver.Wikidata().query_for('a"b\\c', "name")
    assert 'rdfs:label "a\\"b\\\\c"@en' in query


def test_wikidata_empty_result_is_none(cache):
    assert resolver.Wikidata().resolve(
        value="nonsense", convention="name",
        fetch=RecordedFetch('{"results":{"bindings":[]}}'),
        cache=cache) is None


def test_chebi_registers_and_supports_the_documented_conventions():
    assert resolver.adapters["chebi"] is resolver.Chebi
    adapter = resolver.Chebi()
    for convention in ("name", "cas", "inchi", "inchikey",
                       "smiles", "canonical-smiles"):
        assert adapter.supports(convention), convention


def test_chebi_resolves_aspirin_from_the_recorded_search_response(cache):
    substance = resolver.Chebi().resolve(
        value="BSYNRYMUTXBXSQ-UHFFFAOYSA-N", convention="inchikey",
        fetch=RecordedFetch(fixture_body("chebi")), cache=cache, now=PINNED)
    assert substance.preferred_name == "acetylsalicylic acid"
    assert substance.formula == "C9H8O4"
    assert substance.molecular_weight == 180.159
    assert substance.identifier_value("chebi") == "CHEBI:15365"
    assert substance.identifier_value("inchikey") == \
        "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    assert substance.identifier_value("canonical-smiles") == \
        "CC(=O)Oc1ccccc1C(=O)O"
    assert substance.structure is not None
    assert [i.convention for i in substance.identifiers] == [
        "chebi", "inchikey", "inchi", "canonical-smiles"]
    provenance = substance.identifiers[0].provenance
    assert provenance.source == "chebi"
    assert provenance.attribution == "ChEBI (CC BY 4.0)"
    assert provenance.retrieved_at == PINNED


def test_chebi_builds_the_es_search_url_with_the_escaped_term(cache):
    fetch = RecordedFetch(None)
    adapter = resolver.Chebi()
    adapter.resolve(value="50-78-2", convention="cas",
                    fetch=fetch, cache=cache)
    adapter.resolve(value="a b:c", convention="name",
                    fetch=fetch, cache=cache)
    assert [url for url, _ in fetch.calls] == [
        "https://www.ebi.ac.uk/chebi/backend/api/public/es_search/"
        "?term=50-78-2",
        "https://www.ebi.ac.uk/chebi/backend/api/public/es_search/"
        "?term=a+b%3Ac",
    ]
    assert all(headers == {} for _, headers in fetch.calls)


def test_chebi_empty_result_is_none(cache):
    assert resolver.Chebi().resolve(
        value="nonsense", convention="name",
        fetch=RecordedFetch('{"results":[]}'), cache=cache) is None


def test_chembl_registers_and_supports_the_documented_conventions():
    assert resolver.adapters["chembl"] is resolver.Chembl
    adapter = resolver.Chembl()
    for convention in ("name", "inchi", "inchikey", "smiles",
                       "canonical-smiles"):
        assert adapter.supports(convention), convention
    assert not adapter.supports("cas")


def test_chembl_resolves_aspirin_from_the_recorded_molecule_response(cache):
    substance = resolver.Chembl().resolve(
        value="BSYNRYMUTXBXSQ-UHFFFAOYSA-N", convention="inchikey",
        fetch=RecordedFetch(fixture_body("chembl")), cache=cache, now=PINNED)
    assert substance.preferred_name == "ASPIRIN"
    assert substance.formula == "C9H8O4"
    assert substance.molecular_weight == 180.16
    assert substance.identifier_value("chembl") == "CHEMBL25"
    assert substance.identifier_value("inchikey") == \
        "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    assert substance.identifier_value("canonical-smiles") == \
        "CC(=O)Oc1ccccc1C(=O)O"
    assert substance.structure is not None
    assert [i.convention for i in substance.identifiers] == [
        "chembl", "inchikey", "inchi", "canonical-smiles"]
    provenance = substance.identifiers[0].provenance
    assert provenance.source == "chembl"
    assert provenance.attribution == "ChEMBL (CC BY-SA 3.0)"
    assert provenance.retrieved_at == PINNED


def test_chembl_builds_the_filtered_molecule_url_per_convention(cache):
    fetch = RecordedFetch(None)
    adapter = resolver.Chembl()
    adapter.resolve(value="aspirin", convention="name",
                    fetch=fetch, cache=cache)
    adapter.resolve(value="CC(=O)O", convention="smiles",
                    fetch=fetch, cache=cache)
    assert fetch.calls[0][0] == (
        "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
        "?pref_name__iexact=aspirin")
    assert ("molecule_structures__canonical_smiles__flexmatch="
            "CC%28%3DO%29O") in fetch.calls[1][0]


def test_chembl_empty_molecule_list_is_none(cache):
    assert resolver.Chembl().resolve(
        value="nonsense", convention="name",
        fetch=RecordedFetch('{"molecules":[]}'), cache=cache) is None


@pytest.mark.parametrize("adapter_class,convention", [
    (resolver.Wikidata, "iupac-name"),
    (resolver.Chebi, "iupac-name"),
    (resolver.Chembl, "cas"),
])
def test_new_sources_reject_unsupported_conventions(adapter_class,
                                                    convention, cache):
    with pytest.raises(AsciiChemError, match="does not support"):
        adapter_class().resolve(value="x", convention=convention,
                                fetch=OfflineFetch(), cache=cache)


@pytest.mark.parametrize("adapter_class,source", [
    (resolver.Wikidata, "wikidata"),
    (resolver.Chebi, "chebi"),
    (resolver.Chembl, "chembl"),
])
def test_new_sources_surface_malformed_json(adapter_class, source, cache):
    with pytest.raises(AsciiChemError,
                       match=f"{source} returned malformed JSON"):
        adapter_class().resolve(value="x", convention="name",
                                fetch=RecordedFetch("<html>nope</html>"),
                                cache=cache)


def test_new_sources_keep_unparseable_smiles_as_identifier(cache):
    body = {"results": {"bindings": [{
        "item": {"value": "http://www.wikidata.org/entity/Q1"},
        "smiles": {"value": "not a smiles at all"},
    }]}}
    substance = resolver.Wikidata().resolve(
        value="x", convention="name", fetch=RecordedFetch(body), cache=cache)
    assert substance.structure is None
    assert substance.identifier_value("canonical-smiles") == \
        "not a smiles at all"


def test_resolve_short_circuits_on_the_first_answering_source(cache):
    """resolve() stops at the first hit in registration order, so a
    single-source lookup does not query the remaining sources."""
    calls = []

    class First(resolver.Adapter):
        source_name = "first"
        supported_conventions = ("cas",)

        def fetch_record(self, *, value, convention, fetch, now=None):
            calls.append("first")
            return Substance(identifiers=[Identifier(
                value=value, convention="cas",
                provenance=self.default_provenance(now))])

    class NeverCalled(resolver.Adapter):
        source_name = "never_called"
        supported_conventions = ("cas",)

        def fetch_record(self, *, value, convention, fetch, now=None):
            calls.append("never_called")
            return Substance(identifiers=[Identifier(
                value=value, convention="cas",
                provenance=self.default_provenance(now))])

    registry = {"first": First, "never_called": NeverCalled}
    substance = resolver.resolve(
        value="50-78-2", convention="cas", fetch=OfflineFetch(),
        cache=cache, now=PINNED, registry=registry)
    assert substance.provenance.source == "first"
    assert calls == ["first"]


def test_resolve_falls_through_a_failing_source_to_the_next(cache):
    calls = []

    class Failing(resolver.Adapter):
        source_name = "failing"
        supported_conventions = ("cas",)

        def fetch_record(self, *, value, convention, fetch, now=None):
            calls.append("failing")
            raise AsciiChemError("HTTP 401: Unauthorized")

    class Healthy(resolver.Adapter):
        source_name = "healthy"
        supported_conventions = ("cas",)

        def fetch_record(self, *, value, convention, fetch, now=None):
            calls.append("healthy")
            return Substance(identifiers=[Identifier(
                value=value, convention="cas",
                provenance=self.default_provenance(now))])

    registry = {"failing": Failing, "healthy": Healthy}
    substance = resolver.resolve(
        value="50-78-2", convention="cas", fetch=OfflineFetch(),
        cache=cache, now=PINNED, registry=registry)
    assert substance.provenance.source == "healthy"
    assert calls == ["failing", "healthy"]
