"""Resolver network caps (asciichem-rs#144): HTTPS-only transport,
redirect hop cap, response-size ceiling, and the cache ceiling."""
import urllib.error

import pytest

from asciichem.limits import MAX_REDIRECTS, MAX_RESPONSE_BYTES
from asciichem.model import AsciiChemError
from asciichem.resolver.adapter import NetFetch, read_capped
from asciichem.resolver.cache import Cache
from asciichem.resolver.substance import Substance


class FakeResponse:
    """The two surface pieces read_capped touches: headers + read(n)."""

    def __init__(self, data: bytes, content_length=None):
        self._data = data
        self.headers = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)

    def read(self, n=-1):
        return self._data if n < 0 else self._data[:n]


class FakeOpener:
    """Answers each open() with the next scripted outcome."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def open(self, request, timeout=None):
        self.calls.append(request.full_url)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def redirect_error(location):
    return urllib.error.HTTPError(
        "https://example.com/x", 302, "Found", {"Location": location}, None)


def test_constants():
    assert MAX_RESPONSE_BYTES == 1_048_576
    assert MAX_REDIRECTS == 3


def test_read_capped_accepts_body_at_the_limit():
    body = read_capped(FakeResponse(b"x" * MAX_RESPONSE_BYTES))
    assert len(body) == MAX_RESPONSE_BYTES


def test_read_capped_rejects_body_one_byte_over():
    with pytest.raises(AsciiChemError, match="exceeds the 1048576-byte limit"):
        read_capped(FakeResponse(b"x" * (MAX_RESPONSE_BYTES + 1)))


def test_read_capped_rejects_oversized_content_length_before_reading():
    response = FakeResponse(b"", content_length=MAX_RESPONSE_BYTES + 1)
    with pytest.raises(AsciiChemError, match="exceeds the 1048576-byte limit"):
        read_capped(response)


def test_net_fetch_rejects_non_https_before_any_request():
    opener = FakeOpener([])
    with pytest.raises(AsciiChemError, match="must be https"):
        NetFetch(opener).get("http://example.com/x")
    assert opener.calls == []


def test_net_fetch_rejects_too_many_redirects():
    opener = FakeOpener([redirect_error("https://example.com/next")] * (MAX_REDIRECTS + 1))
    with pytest.raises(AsciiChemError, match="too many redirects"):
        NetFetch(opener).get("https://example.com/start")
    assert len(opener.calls) == MAX_REDIRECTS + 1


def test_net_fetch_rejects_redirect_to_non_https():
    opener = FakeOpener([redirect_error("http://example.com/next")])
    with pytest.raises(AsciiChemError, match="must be https"):
        NetFetch(opener).get("https://example.com/start")


def test_cache_writes_and_reads_within_ceiling(tmp_path):
    cache = Cache(dir=tmp_path)
    key = cache.key_for("pubchem", "name", "water")
    cache.write(key, Substance(preferred_name="water"))
    assert cache.read(key).preferred_name == "water"


def test_cache_treats_oversized_file_as_miss(tmp_path):
    cache = Cache(dir=tmp_path)
    key = cache.key_for("pubchem", "name", "water")
    (tmp_path / f"{key}.json").write_text(" " * (MAX_RESPONSE_BYTES + 1), encoding="utf-8")
    assert cache.read(key) is None


def test_cache_skips_oversized_write(tmp_path):
    cache = Cache(dir=tmp_path)
    key = cache.key_for("pubchem", "name", "huge")
    cache.write(key, Substance(preferred_name="x" * (MAX_RESPONSE_BYTES + 1)))
    assert not (tmp_path / f"{key}.json").exists()
