"""Atheris fuzz target for the AsciiChem parser.

Exercises the parser and the canonical-text round-trip: malformed input
must raise an AsciiChemError (never a raw exception), and the canonical
text of any parse must reparse to the same canonical text.

    pip install atheris
    python fuzz/fuzz_parse.py -max_total_time=60
"""
import sys

import atheris

with atheris.instrument_imports():
    from asciichem import AsciiChemError, parse_text
    from asciichem.text import render


def TestOneInput(data: bytes) -> None:
    if len(data) > 4096:
        return
    try:
        source = data.decode("utf-8")
    except UnicodeDecodeError:
        return
    try:
        model = parse_text(source)
    except AsciiChemError:
        return
    canonical = render(model)
    try:
        reparsed = parse_text(canonical)
    except AsciiChemError as error:
        raise AssertionError(
            f"canonical text failed to reparse: {canonical!r}"
        ) from error
    rendered = render(reparsed)
    if rendered != canonical:
        raise AssertionError(
            f"canonical text is not idempotent: {canonical!r} -> {rendered!r}"
        )


def main() -> None:
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
