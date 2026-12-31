"""CIF (IUCr Crystallographic Information File) ingestion and emission
for the crystal model (asciichem-ruby#346): the Python mirror of
AsciiChem::Cif.

    parse_cif(source)   # Formula with one Crystal per data_ block
    write_cif(node)     # minimal deterministic CIF for a Crystal/Formula
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from .model import Atom, Crystal, Formula, ParseError

_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_SIMPLE_VALUE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+()/-]*$")

_CELL_TAGS = [
    ("a", "_cell_length_a"),
    ("b", "_cell_length_b"),
    ("c", "_cell_length_c"),
    ("alpha", "_cell_angle_alpha"),
    ("beta", "_cell_angle_beta"),
    ("gamma", "_cell_angle_gamma"),
]

_SPACE_GROUP_TAGS = [
    "_symmetry_space_group_name_h-m",
    "_space_group_name_h-m_alt",
    "_space_group_it_number",
    "_symmetry_int_tables_number",
]


@dataclass(frozen=True)
class _Token:
    value: str
    line: int


@dataclass
class _Loop:
    tags: list[str]
    rows: list[dict[str, _Token]]
    line: int


@dataclass
class _Block:
    name: str
    line: int
    tags: dict[str, _Token] = field(default_factory=dict)
    loops: list[_Loop] = field(default_factory=list)


def _format_number(value: float) -> str:
    if value == int(value):
        return str(int(value))
    return str(value)


def _strip_uncertainty(raw: str) -> str:
    return re.sub(r"\(\d+\)$", "", raw.strip())


def _is_whitespace(char: Optional[str]) -> bool:
    return char is None or char in " \t\r\n"


def _tokenize(source: str) -> list[_Token]:
    tokens: list[_Token] = []
    lines = source.split("\n")

    def read_quoted(line: str, start: int, line_number: int) -> tuple[str, int]:
        quote = line[start]
        position = start + 1
        while position < len(line):
            if line[position] == quote and _is_whitespace(
                line[position + 1] if position + 1 < len(line) else None
            ):
                return line[start + 1:position], position + 1
            position += 1
        raise ParseError(
            f"CIF unterminated quoted value at line {line_number}"
        )

    def scan_line(line: str, line_number: int) -> None:
        position = 0
        while position < len(line):
            char = line[position]
            if _is_whitespace(char):
                position += 1
            elif char == "#":
                break
            elif char in ("'", '"'):
                value, position = read_quoted(line, position, line_number)
                tokens.append(_Token(value, line_number))
            else:
                start = position
                position += 1
                while position < len(line) and not _is_whitespace(line[position]):
                    position += 1
                tokens.append(_Token(line[start:position], line_number))

    def read_text_field(start: int) -> tuple[str, int]:
        start_line = start + 1
        index = start + 1
        body: list[str] = []
        while index < len(lines) and not lines[index].startswith(";"):
            text = lines[index]
            body.append(text[:-1] if text.endswith("\r") else text)
            index += 1
        if index >= len(lines):
            raise ParseError(
                f"CIF unterminated text field starting at line {start_line}"
            )
        return "\n".join(body), index + 1

    index = 0
    while index < len(lines):
        line = lines[index]
        line_number = index + 1
        if line.startswith(";"):
            text, index = read_text_field(index)
            tokens.append(_Token(text, line_number))
            continue
        scan_line(line, line_number)
        index += 1
    return tokens


def _data_block(value: str) -> bool:
    return value.startswith("data_")


def _reserved(value: str) -> bool:
    return (value.startswith(("_", "data_", "save_"))
            or value in ("loop_", "stop_", "global_"))


class _Parser:
    def __init__(self, source: str):
        self._tokens = _tokenize(source)
        self._index = 0

    def parse(self) -> Formula:
        blocks: list[_Block] = []
        current: Optional[_Block] = None
        while True:
            token = self._take()
            if token is None:
                break
            value = token.value
            if _data_block(value):
                if current is not None:
                    blocks.append(current)
                current = _Block(name=value[5:], line=token.line)
            elif value == "loop_":
                self._require_block(current, token)
                assert current is not None
                self._parse_loop(current, token)
            elif value.startswith("_"):
                self._require_block(current, token)
                assert current is not None
                self._store_tag(current, token)
            elif value == "stop_":
                continue
            elif value.startswith("save_") or value == "global_":
                raise ParseError(
                    f"unsupported CIF construct {json.dumps(value)} "
                    f"(line {token.line})"
                )
            else:
                raise ParseError(
                    f"unexpected CIF token {json.dumps(value)} "
                    f"(line {token.line})"
                )
        if current is not None:
            blocks.append(current)
        if not blocks:
            raise ParseError("CIF has no data_ block")
        return Formula(nodes=[self._build_crystal(block) for block in blocks])

    def _take(self) -> Optional[_Token]:
        if self._index >= len(self._tokens):
            return None
        token = self._tokens[self._index]
        self._index += 1
        return token

    def _peek(self) -> Optional[_Token]:
        if self._index >= len(self._tokens):
            return None
        return self._tokens[self._index]

    def _require_block(self, block: Optional[_Block], token: _Token) -> None:
        if block is not None:
            return
        what = "loop_" if token.value == "loop_" else "tag"
        raise ParseError(
            f"CIF {what} outside a data_ block (line {token.line})"
        )

    def _store_tag(self, block: _Block, token: _Token) -> None:
        value_token = self._take()
        if value_token is None or _reserved(value_token.value):
            raise ParseError(
                f"CIF tag {token.value} has no value (line {token.line})"
            )
        block.tags[token.value.lower()] = value_token

    def _parse_loop(self, block: _Block, loop_token: _Token) -> None:
        columns: list[_Token] = []
        while True:
            token = self._peek()
            if token is None or not token.value.startswith("_"):
                break
            columns.append(token)
            self._index += 1
        if not columns:
            raise ParseError(
                f"CIF loop_ has no columns (line {loop_token.line})"
            )
        values: list[_Token] = []
        while True:
            token = self._peek()
            if token is None or _reserved(token.value):
                break
            values.append(token)
            self._index += 1
        if len(values) % len(columns) != 0:
            raise ParseError(
                f"CIF loop columns ({len(columns)}) do not divide "
                f"{len(values)} values (line {loop_token.line})"
            )
        rows: list[dict[str, _Token]] = []
        for start in range(0, len(values), len(columns)):
            row: dict[str, _Token] = {}
            for column_index, column in enumerate(columns):
                row[column.value.lower()] = values[start + column_index]
            rows.append(row)
        block.loops.append(_Loop(
            tags=[column.value.lower() for column in columns],
            rows=rows,
            line=loop_token.line,
        ))

    def _build_crystal(self, block: _Block) -> Crystal:
        cell: dict[str, str] = {}
        for attribute, tag in _CELL_TAGS:
            token = block.tags.get(tag)
            if token is not None:
                cell[attribute] = _format_number(
                    self._numeric(token, attribute)
                )
        spacegroup = self._spacegroup_value(block.tags)
        atoms: list[Atom] = []
        for information in block.loops:
            if not any(tag.startswith("_atom_site_")
                       for tag in information.tags):
                continue
            atoms.extend(self._parse_atom_loop(information))
        if not cell and spacegroup is None and not atoms:
            raise ParseError(
                f"CIF data block {json.dumps(block.name)} has no cell "
                f"parameters or atom sites (line {block.line})"
            )
        return Crystal(
            name=block.name if block.name != "" else None,
            a=cell.get("a"),
            b=cell.get("b"),
            c=cell.get("c"),
            alpha=cell.get("alpha"),
            beta=cell.get("beta"),
            gamma=cell.get("gamma"),
            spacegroup=spacegroup,
            atoms=atoms,
        )

    @staticmethod
    def _spacegroup_value(tags: dict[str, _Token]) -> Optional[str]:
        for tag in _SPACE_GROUP_TAGS:
            token = tags.get(tag)
            if token is not None:
                text = token.value.strip()
                return None if text == "" else text
        return None

    def _parse_atom_loop(self, information: _Loop) -> list[Atom]:
        tags = information.tags
        required = [
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
        ]
        missing = [tag for tag in required if tag not in tags]
        if missing:
            raise ParseError(
                f"CIF atom_site loop needs {', '.join(missing)} "
                f"(line {information.line})"
            )
        cartesian = [
            "_atom_site_cartn_x",
            "_atom_site_cartn_y",
            "_atom_site_cartn_z",
        ]
        if any(tag in tags for tag in cartesian):
            raise ParseError(
                "CIF atom_site loop: Cartesian coordinates are unsupported; "
                "provide _atom_site_fract_x/_y/_z"
            )
        atoms: list[Atom] = []
        for row in information.rows:
            element = self._atom_element(row)
            occupancy = row.get("_atom_site_occupancy")
            if occupancy is not None:
                self._numeric(occupancy, "_atom_site_occupancy")
            label = row.get("_atom_site_label")
            atoms.append(Atom(
                element=element,
                atom_title=label.value if label is not None else None,
                x_fract=self._numeric(row["_atom_site_fract_x"],
                                      "_atom_site_fract_x"),
                y_fract=self._numeric(row["_atom_site_fract_y"],
                                      "_atom_site_fract_y"),
                z_fract=self._numeric(row["_atom_site_fract_z"],
                                      "_atom_site_fract_z"),
            ))
        return atoms

    @staticmethod
    def _atom_element(row: dict[str, _Token]) -> str:
        symbol = row.get("_atom_site_type_symbol")
        label = row.get("_atom_site_label")
        source = symbol if symbol is not None else label
        if source is None:
            raise ParseError(
                "CIF atom_site loop has neither _atom_site_type_symbol "
                "nor _atom_site_label"
            )
        raw = source.value.strip()
        element: Optional[str] = None
        if symbol is not None:
            letters = re.match(r"^[A-Za-z]+", raw)
            if letters is not None and 1 <= len(letters.group(0)) <= 2:
                text = letters.group(0)
                element = text[0].upper() + text[1:].lower()
        else:
            match = re.match(r"^[A-Z][a-z]?", raw)
            element = match.group(0) if match is not None else None
        if element is not None and re.fullmatch(r"[A-Z][a-z]?", element):
            return element
        raise ParseError(
            f"CIF cannot derive an element symbol from {json.dumps(raw)} "
            f"(line {source.line})"
        )

    @staticmethod
    def _numeric(token: _Token, what: str) -> float:
        raw = token.value.strip()
        cleaned = _strip_uncertainty(raw)
        if not _NUMBER.match(cleaned):
            raise ParseError(
                f"CIF {what}: invalid number {json.dumps(raw)} "
                f"(line {token.line})"
            )
        return float(cleaned)


class _Writer:
    def __init__(self, crystal: Crystal):
        self._crystal = crystal

    def write(self) -> str:
        lines = [f"data_{self._block_name()}"]
        for attribute, tag in _CELL_TAGS:
            value = getattr(self._crystal, attribute)
            if value is not None:
                lines.append(f"{tag} {_cell_number(value)}")
        if self._crystal.spacegroup is not None:
            lines.append(
                "_symmetry_space_group_name_H-M "
                f"{_quote(self._crystal.spacegroup)}"
            )
        if self._crystal.atoms:
            self._write_atoms(lines)
        return "\n".join(lines) + "\n"

    def _block_name(self) -> str:
        name = (self._crystal.name or "").strip()
        if name == "":
            return "crystal"
        return re.sub(r"\s+", "_", name)

    def _write_atoms(self, lines: list[str]) -> None:
        lines.append("loop_")
        lines.extend([
            "_atom_site_label",
            "_atom_site_type_symbol",
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
        ])
        for index, atom in enumerate(self._crystal.atoms):
            label = (atom.atom_title if atom.atom_title
                     else f"{atom.element}{index + 1}")
            lines.append(" ".join([
                _quote(label),
                _quote(atom.element),
                _fraction(atom.x_fract, atom),
                _fraction(atom.y_fract, atom),
                _fraction(atom.z_fract, atom),
            ]))


def _cell_number(value: str) -> str:
    try:
        return _format_number(float(value))
    except (ValueError, TypeError):
        return str(value)


def _fraction(value: Optional[float], atom: Atom) -> str:
    if value is None:
        raise ParseError(
            f"CIF output needs fractional coordinates on atom {atom.element}"
        )
    return _format_number(float(value))


def _quote(value: str) -> str:
    text = str(value)
    if not text.startswith("_") and _SIMPLE_VALUE.match(text):
        return text
    if "'" not in text:
        return f"'{text}'"
    if '"' not in text:
        return f'"{text}"'
    raise ParseError(f"CIF cannot quote value {json.dumps(text)}")


def parse_cif(source: str) -> Formula:
    """Parses CIF text into a Formula with one Crystal per data_ block."""
    return _Parser(source).parse()


def write_cif(node: object) -> str:
    """Minimal deterministic CIF for a Crystal (or a Formula containing
    crystals); one data block per crystal."""
    crystals: list[Crystal] = []
    if isinstance(node, Crystal):
        crystals = [node]
    elif isinstance(node, Formula):
        crystals = [child for child in node.nodes
                    if isinstance(child, Crystal)]
    if not crystals:
        raise ParseError("CIF output needs a crystal")
    return "\n".join(_Writer(crystal).write() for crystal in crystals)


__all__ = ["parse_cif", "write_cif"]
