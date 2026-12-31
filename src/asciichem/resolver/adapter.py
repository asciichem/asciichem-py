"""A resolver source adapter - the Python mirror of
`AsciiChem::Resolver::Adapter`. Subclasses declare `source_name` and
`supported_conventions` and implement `fetch_record`; `resolve`
handles caching around it. The transport (`fetch`) is injectable so
specs run offline; `NetFetch` (stdlib urllib - the zero-dependency
policy holds except the declared runtime deps) is the live default."""
from __future__ import annotations

import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional, Protocol

from ..limits import MAX_REDIRECTS, MAX_RESPONSE_BYTES
from ..model import AsciiChemError
from .cache import Cache
from .substance import Identifier, Provenance, Substance


def add_identifier(identifiers: list, value: Optional[str],
                   convention: str, provenance: Provenance) -> None:
    """Appends an Identifier when the source supplied a non-empty
    value (the adapters' shared presence filter: a missing or empty
    field contributes no identifier)."""
    if value:
        identifiers.append(Identifier(value=value, convention=convention,
                                      provenance=provenance))


def to_float(raw: Any) -> Optional[float]:
    """Numeric coercion for source fields that arrive as strings,
    numbers, or absent (None when it cannot be parsed)."""
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


class Fetch(Protocol):
    """The transport seam: answers `get(url, headers)` with the body
    String, None for not-found (HTTP 404), and raises AsciiChemError
    for other HTTP failures. Specs inject recorded responses."""

    def get(self, url: str, headers: Optional[dict] = None) -> Optional[str]:
        ...  # pragma: no cover


class Adapter:
    """Base class for source adapters. `resolve` handles caching
    around `fetch_record`; `now` is the injectable clock (a UTC
    timestamp callable) the recorded-fixture runs pin."""

    source_name: str = ""
    supported_conventions: tuple = ()

    def supports(self, convention) -> bool:
        return str(convention) in self.supported_conventions

    def resolve(self, *, value: str, convention: str,
                fetch: Optional[Fetch] = None,
                cache: Optional[Cache] = None,
                refresh: bool = False,
                now=None) -> Optional[Substance]:
        cache = cache if cache is not None else Cache()
        fetch = fetch if fetch is not None else NetFetch()
        key = cache.key_for(self.source_name, convention, value)

        if not refresh:
            cached = cache.read(key)
            if cached is not None:
                return cached

        substance = self.fetch_record(value=value, convention=convention,
                                      fetch=fetch, now=now)
        if substance is not None:
            for identifier in substance.identifiers:
                if identifier.provenance is None:
                    identifier.provenance = self.default_provenance(now)
            for prop in substance.properties:
                if prop.provenance is None:
                    prop.provenance = self.default_provenance(now)
            cache.write(key, substance)
        return substance

    def fetch_record(self, *, value: str, convention: str,
                     fetch: Fetch, now=None) -> Optional[Substance]:
        """Not-found is None, not an error - sources legitimately
        answer "unknown substance" during multi-source resolution."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement fetch_record")

    def default_provenance(self, now=None) -> Provenance:
        timestamp = now() if callable(now) else (
            now if isinstance(now, str) else _utcnow())
        return Provenance(source=self.source_name,
                          retrieved_at=timestamp,
                          attribution=self.attribution())

    def attribution(self) -> Optional[str]:
        return None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Return every 3xx response to the caller (as HTTPError) so the
    transport enforces its own redirect hop cap and HTTPS-only rule."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_capped(response: Any, limit: int = MAX_RESPONSE_BYTES) -> str:
    """Read a response body, raising when it exceeds the ceiling
    (asciichem-rs#144): the declared Content-Length is checked first,
    then the body is read at most limit + 1 bytes. Public so the
    boundary is testable without a live socket."""
    declared = response.headers.get("Content-Length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise AsciiChemError(
            f"resolver response exceeds the {limit}-byte limit")
    data = response.read(limit + 1)
    if len(data) > limit:
        raise AsciiChemError(
            f"resolver response exceeds the {limit}-byte limit")
    return data.decode("utf-8")


class NetFetch:
    """Minimal stdlib HTTP transport: GET with at most MAX_REDIRECTS
    redirects, 5s connect / 10s read timeouts, HTTPS only, and a
    MAX_RESPONSE_BYTES response ceiling (asciichem-rs#144). 404
    answers None (not-found); any other non-success raises
    AsciiChemError (the per-source isolation owns the skip)."""

    def __init__(self, opener: Any = None):
        self._opener = opener or urllib.request.build_opener(_NoRedirect)

    def get(self, url: str, headers: Optional[dict] = None,
            limit: int = MAX_REDIRECTS) -> Optional[str]:
        if urllib.parse.urlsplit(url).scheme != "https":
            raise AsciiChemError(f"resolver URLs must be https: {url}")
        merged = {"User-Agent": "asciichem-resolver"}
        if headers:
            merged.update(headers)
        request = urllib.request.Request(url, headers=merged)
        try:
            response = self._opener.open(request, timeout=10)
        except urllib.error.HTTPError as exc:
            return self._http_error(exc, url, headers, limit)
        except (urllib.error.URLError, OSError) as exc:
            raise AsciiChemError(f"request failed: {exc}") from exc
        with response:
            if 200 <= response.status < 300:
                return read_capped(response)
        raise AsciiChemError(f"HTTP {response.status}")

    def _http_error(self, exc: urllib.error.HTTPError, url: str,
                    headers: Optional[dict], limit: int) -> Optional[str]:
        if exc.code == 404:
            return None
        if 300 <= exc.code < 400:
            location = exc.headers.get("Location") if exc.headers else None
            if getattr(exc, "fp", None) is not None:
                exc.close()
            if limit == 0:
                raise AsciiChemError("too many redirects") from None
            if not location:
                raise AsciiChemError("redirect without a location") from None
            return self.get(urllib.parse.urljoin(url, location), headers, limit - 1)
        raise AsciiChemError(f"HTTP {exc.code}: {exc.reason}") from exc


def _utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
