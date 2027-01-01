"""Parser crash-safety and canonical-text idempotence invariants over a
deterministic random sample of printable ASCII input. The same
properties are explored with coverage guidance by the Atheris harness
in fuzz/fuzz_parse.py."""
import random

from asciichem import AsciiChemError, parse_text
from asciichem.text import render

ALPHABET = "".join(chr(code) for code in range(0x20, 0x7F))


def random_source(seed: int, length: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(ALPHABET) for _ in range(length))


def test_malformed_input_raises_only_asciichem_errors():
    for index in range(300):
        source = random_source(20270101 + index, 1 + index % 24)
        try:
            parse_text(source)
        except AsciiChemError:
            continue


def test_canonical_text_is_idempotent_under_reparse():
    for index in range(200):
        source = random_source(20270201 + index, 1 + index % 24)
        try:
            model = parse_text(source)
        except AsciiChemError:
            continue
        canonical = render(model)
        assert render(parse_text(canonical)) == canonical
