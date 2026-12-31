"""mhchem (LaTeX \\ce{...} / \\pu{...}) import into the semantic model
(asciichem-ruby#345): the Python mirror of AsciiChem::Mhchem. The
importer translates the supported mhchem subset into canonical
AsciiChem text and parses that with the one parser.

    parse_mhchem(source)       # Formula
    translate_mhchem(source)   # AsciiChem text
"""
from __future__ import annotations

import json
import re
from typing import NoReturn, Optional

from .engine import parse_text
from .model import Formula, ParseError

_ARROWS = {
    "<=>>": "<=>",
    "<<=>": "<=>",
    "<=>": "<=>",
    "<->": "<->",
    "->": "->",
    "<-": "<-",
}
_ARROW_KEYS = list(_ARROWS)

_BONDS = {
    "~>": "~>",
    ">-": ">-",
    "-<": "-<",
    "~~": "~~",
    "-": "-",
    "=": "=",
    "#": "#",
}
_BOND_KEYS = list(_BONDS)

_BOND_COMMANDS = {
    "-": "-",
    "=": "=",
    "#": "#",
    "->": "~>",
    ">": ">-",
    "<": "-<",
    "~": "~~",
    "~~": "~~",
}

_STATE_MARKERS = [
    ("\\text{(aq)}", "(aq)"),
    ("\\text{(s)}", "(s)"),
    ("\\text{(l)}", "(l)"),
    ("\\text{(g)}", "(g)"),
    ("(aq)", "(aq)"),
    ("(s)", "(s)"),
    ("(l)", "(l)"),
    ("(g)", "(g)"),
]

_CHARGE = re.compile(r"^(?:\d*[+-]|[+-]\d*)$")


def _whitespace(char: Optional[str]) -> bool:
    return char in (" ", "\t", "\n", "\r")


class _Translator:
    def __init__(self, source: str) -> None:
        self._source = source
        self._position = 0

    def translate(self) -> str:
        chunks: list[str] = []
        while True:
            self._skip_whitespace()
            if self._eof():
                break
            chunks.append(self._read_macro())
        if not chunks:
            self._fail(0, "input is empty")
        return " ".join(chunks)

    def _read_macro(self) -> str:
        if self._starts_with("\\ce{"):
            start = self._position
            self._position += 4
            content = self._read_brace_content(start)
            return _CeReader(content, start + 4).translate()
        if self._starts_with("\\pu{"):
            start = self._position
            self._position += 4
            content = self._read_brace_content(start).strip()
            if content == "":
                self._fail(start, "empty \\pu{}")
            if "`" in content:
                self._fail(start, "backtick in \\pu{} is unsupported")
            return f"`{content}`"
        self._fail(self._position, "expected \\ce{...} or \\pu{...}")

    def _eof(self) -> bool:
        return self._position >= len(self._source)

    def _starts_with(self, text: str) -> bool:
        return self._source.startswith(text, self._position)

    def _skip_whitespace(self) -> None:
        while not self._eof() and _whitespace(self._source[self._position]):
            self._position += 1

    def _read_brace_content(self, start: int) -> str:
        depth = 1
        index = self._position
        content_start = index
        while index < len(self._source):
            char = self._source[index]
            if char == "\\":
                index += 2
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    self._position = index + 1
                    return self._source[content_start:index]
            index += 1
        self._fail(start, "unterminated macro group")

    def _fail(self, index: int, message: str) -> NoReturn:
        raise ParseError(f"mhchem: {message} at character {index + 1}")


class _Scanner:
    def __init__(self, content: str, base: int) -> None:
        self._content = content
        self._base = base
        self._position = 0

    def _eof(self) -> bool:
        return self._position >= len(self._content)

    def _current(self) -> Optional[str]:
        if self._position >= len(self._content):
            return None
        return self._content[self._position]

    def _peek(self, offset: int = 1) -> Optional[str]:
        index = self._position + offset
        if index >= len(self._content):
            return None
        return self._content[index]

    def _starts_with(self, text: str) -> bool:
        return self._content.startswith(text, self._position)

    def _skip_whitespace(self) -> None:
        while not self._eof() and _whitespace(self._current()):
            self._position += 1

    def _fail(self, index: int, message: str) -> NoReturn:
        raise ParseError(
            f"mhchem: {message} at character {self._base + index + 1}"
        )

    def _read_digits(self) -> Optional[str]:
        start = self._position
        while not self._eof():
            current = self._current()
            if current is None or not current.isdigit():
                break
            self._position += 1
        if self._position == start:
            return None
        return self._content[start:self._position]

    def _state_at(self) -> Optional[tuple[str, str]]:
        for spelling, canonical in _STATE_MARKERS:
            if self._starts_with(spelling):
                return spelling, canonical
        return None

    def _parse_state(self) -> Optional[str]:
        save = self._position
        self._skip_whitespace()
        marker = self._state_at()
        if marker is None:
            self._position = save
            return None
        spelling, canonical = marker
        self._position += len(spelling)
        self._after_state_boundary()
        return canonical

    def _after_state_boundary(self) -> None:
        current = self._current()
        if self._eof() or _whitespace(current):
            return
        if current in ("+", ".", "·"):
            return
        if self._starts_with("\\cdot") or self._arrow_at() is not None:
            return
        self._fail(self._position,
                   f"unexpected {json_dumps(current)} after state marker")

    def _arrow_at(self) -> Optional[str]:
        for arrow in _ARROW_KEYS:
            if self._starts_with(arrow):
                return arrow
        return None


class _CeReader(_Scanner):
    def translate(self) -> str:
        text = self._parse_chain()
        self._skip_whitespace()
        if not self._eof():
            self._fail(self._position, self._unexpected())
        return text

    def _unexpected(self) -> str:
        return f"unexpected {json_dumps(self._current())}"

    def _parse_chain(self) -> str:
        text = self._parse_side()
        while True:
            self._skip_whitespace()
            if self._eof():
                break
            arrow = self._arrow_at()
            if arrow is None:
                self._fail(self._position, self._unexpected())
            self._position += len(arrow)
            conditions = self._parse_conditions()
            text += f" {_ARROWS[arrow]}{conditions}"
            self._skip_whitespace()
            if self._eof():
                self._fail(self._position, "missing product after arrow")
            text += f" {self._parse_side()}"
        return text

    def _parse_side(self) -> str:
        terms: list[str] = []
        self._skip_whitespace()
        terms.append(self._parse_term())
        while True:
            self._skip_whitespace()
            if self._eof() or self._arrow_at() is not None:
                break
            if self._current() != "+":
                self._fail(self._position, self._unexpected())
            self._position += 1
            self._skip_whitespace()
            if self._eof() or self._arrow_at() is not None:
                self._fail(self._position, "missing term after '+'")
            terms.append(self._parse_term())
        return " + ".join(terms)

    def _parse_conditions(self) -> str:
        if self._current() != "[":
            return ""
        above = self._read_bracket()
        below: Optional[str] = None
        if self._current() == "[":
            below = self._read_bracket()
        above = above.strip()
        trimmed_below = below.strip() if below is not None else None
        if above != "" and trimmed_below is not None and trimmed_below != "":
            return f"[{above}][{trimmed_below}]"
        if above != "":
            return f"[{above}]"
        if trimmed_below is not None and trimmed_below != "":
            return f"[][{trimmed_below}]"
        return ""

    def _read_bracket(self) -> str:
        start = self._position
        self._position += 1
        content_start = self._position
        while not self._eof() and self._current() != "]":
            if self._current() == "[":
                self._fail(self._position,
                           "nested bracket in arrow conditions")
            if self._current() == "\\":
                self._fail(self._position,
                           "command in arrow conditions is unsupported")
            self._position += 1
        if self._eof():
            self._fail(start, "unterminated arrow conditions")
        content = self._content[content_start:self._position]
        self._position += 1
        return content

    def _parse_term(self) -> str:
        if self._current() == "$":
            return self._parse_math_term()
        components = [self._parse_component()]
        while True:
            save = self._position
            self._skip_whitespace()
            if self._adduct_separator_at():
                self._consume_adduct_separator()
                self._skip_whitespace()
                components.append(self._parse_component())
            else:
                self._position = save
                break
        return " . ".join(components)

    def _parse_math_term(self) -> str:
        start = self._position
        self._position += 1
        content_start = self._position
        while not self._eof() and self._current() != "$":
            self._position += 1
        if self._eof():
            self._fail(start, "unterminated $...$ math")
        content = self._content[content_start:self._position]
        self._position += 1
        if content.strip() == "":
            self._fail(start, "empty $...$ math")
        if "`" in content:
            self._fail(start, "backtick in $...$ math is unsupported")
        return f"`{content.strip()}`"

    def _adduct_separator_at(self) -> bool:
        return (self._current() in (".", "·")
                or self._starts_with("\\cdot"))

    def _consume_adduct_separator(self) -> None:
        if self._starts_with("\\cdot"):
            self._position += 5
            if self._current() == "{" and self._peek() == "}":
                self._position += 2
        else:
            self._position += 1

    def _parse_component(self) -> str:
        coefficient = self._read_digits()
        if coefficient is not None:
            self._skip_whitespace()
            if (self._eof() or self._adduct_separator_at()
                    or self._current() == "+"
                    or self._arrow_at() is not None):
                self._fail(self._position, "coefficient without a formula")
        body, state, next_position = _FormulaReader(
            self._content, self._base
        ).read(self._position)
        self._position = next_position
        if body == "":
            self._fail(self._position, "expected a chemical formula")
        normalized = ""
        if coefficient is not None:
            trimmed = coefficient.lstrip("0")
            normalized = trimmed if trimmed != "" else "0"
        return f"{normalized}{body}{state or ''}"


def json_dumps(value: Optional[str]) -> str:
    return json.dumps(value)


class _FormulaReader(_Scanner):
    def read(self, position: int) -> tuple[str, Optional[str], int]:
        self._position = position
        text, state = self._parse_formula()
        return text, state, self._position

    def _parse_formula(self, terminator: Optional[str] = None,
                       top_level: bool = True
                       ) -> tuple[str, Optional[str]]:
        parts: list[str] = []
        last_kind: Optional[str] = None
        while True:
            if self._eof():
                break
            if terminator is not None and self._current() == terminator:
                break
            if top_level and self._top_delimiter_at():
                break
            if _whitespace(self._current()):
                break
            current = self._current()
            if current in ("(", "["):
                parts.append(self._parse_group())
                last_kind = "group"
            elif current == "^":
                fragment, last_kind = self._parse_caret(last_kind)
                parts.append(fragment)
            elif current == "_":
                parts.append(self._parse_explicit_subscript())
            elif (self._starts_with("\\equiv")
                  and not re.match(r"[A-Za-z]", self._peek(6) or "")):
                parts.append(self._parse_equiv())
                last_kind = "bond"
            elif self._starts_with("\\bond"):
                parts.append(self._parse_bond_command(self._position))
                last_kind = "bond"
            elif current == "\\":
                self._parse_command()
            elif self._bond_at() is not None:
                bond = self._bond_at()
                assert bond is not None
                self._position += len(bond)
                parts.append(_BONDS[bond])
                last_kind = "bond"
            elif current is not None and re.match(r"[A-Z]", current):
                parts.append(self._parse_element())
                last_kind = "atom"
            else:
                self._fail(self._position,
                           f"unsupported construct {json_dumps(current)}")
        state = self._parse_state() if top_level else None
        return "".join(parts), state

    def _top_delimiter_at(self) -> bool:
        if self._current() == "+" and not self._charge_sign():
            return True
        return (self._current() in (".", "·")
                or self._starts_with("\\cdot")
                or self._arrow_at() is not None
                or self._state_at() is not None)

    def _parse_element(self) -> str:
        match = re.match(r"[A-Z][a-z]?", self._content[self._position:])
        assert match is not None
        symbol = match.group(0)
        self._position += len(symbol)
        return symbol + self._parse_suffix("atom")

    def _parse_group(self) -> str:
        open_char = self._current()
        assert open_char is not None
        close = ")" if open_char == "(" else "]"
        start = self._position
        self._position += 1
        inner, _ = self._parse_formula(close, top_level=False)
        if inner == "":
            self._fail(start, "empty group")
        if self._eof():
            self._fail(start, "unterminated group")
        self._position += 1
        return f"{open_char}{inner}{close}{self._parse_suffix('group')}"

    def _parse_suffix(self, kind: str) -> str:
        digits = self._read_digits()
        if digits is not None:
            if self._charge_sign():
                if kind == "group":
                    self._fail(self._position,
                               "charge on a group is unsupported")
                sign = self._current()
                assert sign is not None
                self._position += 1
                return f"^{digits}{sign}"
            return f"_{digits}"
        if not self._charge_sign():
            return ""
        if kind == "group":
            self._fail(self._position, "charge on a group is unsupported")
        sign = self._current()
        assert sign is not None
        self._position += 1
        return f"^{sign}"

    def _charge_sign(self) -> bool:
        current = self._current()
        if current not in ("+", "-"):
            return False
        after = self._peek()
        return after is None or _whitespace(after) or after in ("(", ".", "·")

    def _parse_caret(self, last_kind: Optional[str]
                     ) -> tuple[str, Optional[str]]:
        start = self._position
        raw = self._read_script_argument()
        if last_kind is None or last_kind == "bond":
            if not re.fullmatch(r"\d+", raw):
                self._fail(
                    start,
                    f"unsupported superscript {json_dumps(raw)} "
                    "before an element",
                )
            following = self._content[self._position:]
            if not re.match(r"(?:[A-Z][a-z]?|\^|_)", following):
                self._fail(start, "isotope prefix without a following element")
            return f"^{raw}", last_kind
        if last_kind == "group":
            self._fail(start, "charge on a group is unsupported")
        if not _CHARGE.match(raw):
            self._fail(start,
                       f"unsupported superscript {json_dumps(raw)}")
        return f"^{raw}", "atom"

    def _parse_explicit_subscript(self) -> str:
        start = self._position
        raw = self._read_script_argument()
        if not re.fullmatch(r"\d+", raw):
            self._fail(start, f"unsupported subscript {json_dumps(raw)}")
        return f"_{raw}"

    def _read_script_argument(self) -> str:
        self._position += 1
        if self._current() == "{":
            self._position += 1
            start = self._position
            while not self._eof() and self._current() != "}":
                self._position += 1
            if self._eof():
                self._fail(start - 2, "unterminated script group")
            raw = self._content[start:self._position]
            self._position += 1
            return raw
        start = self._position
        while not self._eof():
            current = self._current()
            if current is None or current not in "0123456789+-":
                break
            self._position += 1
        return self._content[start:self._position]

    def _parse_equiv(self) -> str:
        self._position += 6
        if self._current() == "{" and self._peek() == "}":
            self._position += 2
        return "#"

    def _bond_at(self) -> Optional[str]:
        for bond in _BOND_KEYS:
            if self._starts_with(bond):
                return bond
        return None

    def _parse_command(self) -> NoReturn:
        start = self._position
        match = re.match(r"\\([A-Za-z]+)", self._content[self._position:])
        if match is None:
            self._fail(start, "stray backslash")
        assert match is not None
        self._fail(start, f"unsupported command \\{match.group(1)}")

    def _parse_bond_command(self, start: int) -> str:
        self._position += 5
        if self._current() != "{":
            self._fail(start, "\\bond needs an argument")
        self._position += 1
        open_position = self._position
        while not self._eof() and self._current() != "}":
            self._position += 1
        if self._eof():
            self._fail(start, "unterminated \\bond{...}")
        argument = self._content[open_position:self._position]
        self._position += 1
        mapped = _BOND_COMMANDS.get(argument.strip())
        if mapped is None:
            self._fail(start, f"unsupported \\bond{{{argument}}}")
        return mapped


def translate_mhchem(source: str) -> str:
    """Translates mhchem source into canonical AsciiChem text."""
    return _Translator(source).translate()


def parse_mhchem(source: str) -> Formula:
    """Parses mhchem source into an AsciiChem Formula."""
    return parse_text(translate_mhchem(source))


__all__ = ["translate_mhchem", "parse_mhchem"]
