"""Multi-record SDF (Structure-Data File) ingestion and emission - the
Python mirror of AsciiChem::Sdf (#348): `$$$$`-delimited V2000
molfile records. Each record parses through the molfile reader into
its own Formula holding one Molecule; the writer appends each record's
V2000 molblock and the `$$$$` delimiter."""
from __future__ import annotations

from .limits import check as check_limits
from .model import Formula, Molecule, ParseError
from .molfile import parse_molfile, write_molfile

DELIMITER = "$$$$"


def parse_sdf(source: str) -> list[Formula]:
    """Parses an SDF source into a list of Formula — one per
    `$$$$`-delimited record, each holding the record's Molecule.
    Blank records are skipped; a final record without a trailing
    delimiter is still parsed."""
    check_limits(source, nesting=False)
    return [Formula(nodes=[parse_molfile(record)])
            for record in _records(source)]


def write_sdf(input) -> str:
    """Emits SDF records for a Molecule, a Formula holding one
    Molecule, or a list of either. Each record is the molblock
    followed by the `$$$$` delimiter line."""
    entries = input if isinstance(input, list) else [input]
    if not entries:
        raise ParseError("SDF needs at least one structure")
    return "".join(_record(entry) for entry in entries)


def _records(source: str) -> list[str]:
    current: list[str] = []
    out: list[str] = []
    for line in source.replace("\r\n", "\n").split("\n"):
        if line.strip() == DELIMITER:
            _flush(current, out)
            current = []
        else:
            current.append(line)
    _flush(current, out)
    return out


def _flush(lines: list[str], out: list[str]) -> None:
    if all(not line.strip() for line in lines):
        return
    out.append("\n".join(lines) + "\n")


def _record(entry) -> str:
    if isinstance(entry, Formula):
        if not all(isinstance(node, Molecule) for node in entry.nodes):
            raise ParseError("SDF record must contain molecules only")
        if len(entry.nodes) != 1:
            raise ParseError("SDF record must contain one molecule")
        molecule = entry.nodes[0]
    elif isinstance(entry, Molecule):
        molecule = entry
    else:
        raise ParseError(
            f"{type(entry).__name__} has no SDF form "
            "(molecules and formulas of molecules only)")
    block = write_molfile(molecule, "")
    if block.endswith("\n"):
        return f"{block}{DELIMITER}\n"
    return f"{block}\n{DELIMITER}\n"
