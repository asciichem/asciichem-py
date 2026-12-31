"""XYZ coordinate files - the Python mirror of AsciiChem::Xyz (#348).

A record is an atom-count line, a comment line, and one
`Element x y z` line per atom. Multiple records concatenate. The
reader carries the atoms (with x2/y2/z2 coordinates, no bonds) into a
Formula; the writer emits the model's coordinates, one record per
molecule.

The comment line is not part of the semantic model: the reader
consumes it, and the writer emits the caller's `comment` (empty by
default) so canonical output is deterministic."""
from __future__ import annotations

import math
import re

from .limits import check as check_limits
from .model import Atom, Formula, Group, Molecule, ParseError


def parse_xyz(source: str) -> list[Formula]:
    """Parses one or more XYZ records into a list of Formula (one per
    record; each holds a Molecule whose atoms carry x2/y2/z2
    coordinates)."""
    check_limits(source, nesting=False)
    lines = _split_lines(source.replace("\r\n", "\n"))
    records: list[Formula] = []
    index = 0
    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue
        index = _parse_record(lines, index, records)
    return records


def write_xyz(input, comment: str | None = None) -> str:
    """Emits XYZ for a Molecule, a Formula holding one Molecule, or a
    list of either. Atoms without coordinates write the origin; each
    coordinate is written with six decimals."""
    entries = input if isinstance(input, list) else [input]
    if not entries:
        raise ParseError("XYZ needs at least one structure")
    return "".join(_record(entry, comment) for entry in entries)


def _split_lines(text: str) -> list[str]:
    """Ruby's `String#split("\n")` drops trailing empty fields; the
    reader relies on that so a short final record raises the expected
    atom-lines error rather than parsing an empty trailing line."""
    lines = text.split("\n")
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def _parse_record(lines: list[str], start: int,
                  records: list[Formula]) -> int:
    count_line = lines[start].strip()
    if not re.fullmatch(r"\d+", count_line):
        raise ParseError(
            f"XYZ line {start + 1}: atom count must be an integer, "
            f"got {lines[start]!r}")
    count = int(count_line)
    if start + 1 >= len(lines):
        raise ParseError(
            f"XYZ record at line {start + 1} is missing its comment line")
    # The comment line is consumed, not stored: it is not part of the
    # semantic model (the writer emits the caller's comment instead).
    atoms: list[Atom] = []
    for offset in range(count):
        line_index = start + 2 + offset
        if line_index >= len(lines):
            raise ParseError(
                f"XYZ record at line {start + 1}: expected {count} atom "
                "lines")
        atoms.append(_parse_atom(lines[line_index], start + 3 + offset))
    records.append(Formula(nodes=[Molecule(nodes=atoms)]))
    return start + 2 + count


def _parse_atom(line: str, line_number: int) -> Atom:
    parts = line.split()
    if len(parts) < 4:
        raise ParseError(
            f"XYZ line {line_number}: expected 'Element x y z', "
            f"got {line!r}")
    element = parts[0]
    if not re.fullmatch(r"[A-Z][a-z]?", element):
        raise ParseError(
            f"XYZ line {line_number}: invalid element symbol {element!r}")
    coords = [_coordinate(token, line_number) for token in parts[1:4]]
    return Atom(element=element, x2=coords[0], y2=coords[1], z2=coords[2])


def _coordinate(token: str, line_number: int) -> float:
    try:
        if "_" in token:
            raise ValueError(token)
        value = float(token)
    except ValueError:
        raise ParseError(
            f"XYZ line {line_number}: {token!r} is not a number") from None
    if not math.isfinite(value):
        raise ParseError(
            f"XYZ line {line_number}: {token!r} is not a number")
    return value


def _record(entry, comment: str | None) -> str:
    if isinstance(entry, Formula):
        if len(entry.nodes) != 1 or not isinstance(entry.nodes[0], Molecule):
            raise ParseError("XYZ record must be a single molecule")
        molecule = entry.nodes[0]
    elif isinstance(entry, Molecule):
        molecule = entry
    else:
        raise ParseError(
            f"{type(entry).__name__} has no XYZ form "
            "(molecules and single-molecule formulas only)")
    atoms = _collect_atoms(molecule)
    if not atoms:
        raise ParseError("XYZ record has no atoms")
    lines = [str(len(atoms)), comment or ""]
    for atom in atoms:
        lines.append(
            f"{atom.element} {_coord(atom.x2):.6f} {_coord(atom.y2):.6f} "
            f"{_coord(atom.z2):.6f}")
    return "\n".join(lines) + "\n"


def _collect_atoms(node) -> list[Atom]:
    atoms: list[Atom] = []
    for child in node.nodes:
        if isinstance(child, Atom):
            atoms.append(child)
        elif isinstance(child, (Group, Molecule)):
            atoms.extend(_collect_atoms(child))
    return atoms


def _coord(value) -> float:
    number = 0.0 if value is None else float(value)
    return 0.0 if number == 0 else number
