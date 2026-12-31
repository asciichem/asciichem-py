"""Resource limits for untrusted input (asciichem-rs#144).

A hard ceiling on the input size and on bracket nesting depth, enforced
before the parser runs — an oversized or deeply nested source is
rejected with LimitError rather than exhausting memory or stack. The
ceiling sits far above every legitimate input (the shared corpus maxes
out around 3.5 KB and depth 10).
"""
from __future__ import annotations

from .model import LimitError

# 1 MiB of UTF-8 source.
MAX_INPUT_BYTES = 1_048_576
# 1 MiB ceiling on any resolver HTTP response body (and the cache
# entries written from one): the same ceiling as the parser input.
MAX_RESPONSE_BYTES = 1_048_576
# Resolver HTTP redirect hops (HTTPS only).
MAX_REDIRECTS = 3
# Nested `(` / `[` / `{` levels outside quoted text and backtick math.
# 32 is ~3x the corpus maximum (10) and below every runtime's recursion
# ceiling (Python ~52, Ruby ~64; Rust parses deeper than its inline
# depth on the deep-stack worker).
MAX_NESTING_DEPTH = 32

_QUOTES = ('"', "`")
_OPENERS = "([{"
_CLOSERS = ")]}"


def nesting_depth(text: str) -> int:
    """The deepest bracket nesting in *text* (quoted text and backtick
    math are skipped — their contents are not chemistry structure)."""
    depth = 0
    deepest = 0
    quote: str | None = None
    for char in text:
        if quote is not None:
            if char == quote:
                quote = None
        elif char in _QUOTES:
            quote = char
        elif char in _OPENERS:
            depth += 1
            if depth > deepest:
                deepest = depth
        elif char in _CLOSERS and depth > 0:
            depth -= 1
    return deepest


def check(text: str, *, nesting: bool = True) -> str:
    """Validate *text* against the limits; raises LimitError. Returns
    the source so callers can chain."""
    source = str(text)
    size = len(source.encode("utf-8"))
    if size > MAX_INPUT_BYTES:
        raise LimitError(
            f"input limit exceeded: {size} bytes exceeds the "
            f"{MAX_INPUT_BYTES}-byte limit")
    if nesting:
        depth = nesting_depth(source)
        if depth > MAX_NESTING_DEPTH:
            raise LimitError(
                f"input limit exceeded: nesting depth {depth} "
                f"exceeds the {MAX_NESTING_DEPTH} limit")
    return source
