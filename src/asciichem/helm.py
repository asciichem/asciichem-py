"""HELM (Hierarchical Editing Language for Macromolecules) ingest and
egress edge (asciichem-ruby#353). HELM is an exchange notation, not
a native AsciiChem syntax: `parse` maps a minimal supported subset to
the native Peptide / NucleicAcid nodes, and `write` emits the
canonical HELM back.

Supported subset:
- `PEPTIDE1{His.Ser.Gln}$$$$V2.0` - natural amino acids as
  three-letter codes or one-letter codes (`H.S.Q`), and `[dX]`
  D-residues (`[dA]` -> Ala with modification `D`), in N->C order.
- `DNA1{d(A)P.d(G)P.d(C)P.d(T)P}$$$$V2.0` or `DNA1{A.G.C.T}` -
  the optional `P` after each `d(B)`, or bare base letters.
- `RNA1{R(A)P.R(U)P}$$$$V2.0` or `RNA1{A.U}`.

Everything outside the native node (other chemistries, monomer
brackets, connections, caps, modifications) is rejected with a
positioned ParseError naming the offset.
"""
from __future__ import annotations

import re
from typing import NoReturn

from .model import (FormatError, Formula, NucleicAcid, NucleicBase,
                    ParseError, Peptide, PeptideResidue, ruby_inspect)

VERSION = "V2.0"
HEADER = "$$$$"

PEPTIDE_ONE_LETTER = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
    "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
    "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
    "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val",
}
PEPTIDE_THREE_TO_ONE = {code: letter
                        for letter, code in PEPTIDE_ONE_LETTER.items()}
SUPPORTED_SECTIONS = ("PEPTIDE1", "DNA1", "RNA1")

_NAME_PATTERN = re.compile(r"\A([A-Za-z][A-Za-z0-9]*)\{")
_D_RESIDUE_PATTERN = re.compile(r"\A\[d([A-Z])\]\Z")
_NUCLEIC_MONOMER_PATTERN = re.compile(r"\A([dR])\(([ACGTU])\)P?\Z")
_BARE_BASE_PATTERN = re.compile(r"\A[ACGTU]\Z")


def parse(source) -> Formula:
    """Parses a supported HELM string into a Formula holding one
    Peptide or NucleicAcid node."""
    text = str(source if source is not None else "")
    header_index = text.find(HEADER)
    if header_index == -1:
        _raise_parse_error(f"missing the {HEADER} version terminator", len(text))

    version = text[header_index + len(HEADER):].strip()
    if version != VERSION:
        _raise_parse_error(
            f"unsupported HELM version {ruby_inspect(version)} (expected {VERSION})",
            header_index + len(HEADER))

    return _parse_section(text[:header_index])


def write(input) -> str:
    """Emits canonical HELM for a Peptide or NucleicAcid node (or a
    Formula holding exactly one of them). Reversed direction,
    terminal caps, and modifications have no minimal-HELM form and
    raise FormatError; the model is never silently simplified."""
    node = _single_node(input)
    if isinstance(node, Peptide):
        return _write_peptide(node)
    if isinstance(node, NucleicAcid):
        return _write_nucleic(node)
    raise FormatError(
        "HELM output supports a peptide or nucleic-acid node, "
        f"got {type(node).__name__}")


# -- parsing -------------------------------------------------------------

def _parse_section(section: str) -> Formula:
    if "|" in section or "$" in section:
        offset = _first_index_of_any(section, "|$")
        _raise_parse_error("only a single HELM polymer section is supported", offset)
    name_match = _NAME_PATTERN.match(section)
    if not name_match:
        _raise_parse_error(
            f"malformed HELM polymer section {ruby_inspect(section)} "
            "(expected PEPTIDE1{...}, DNA1{...}, or RNA1{...})", 0)
    name = name_match.group(1)
    if name not in SUPPORTED_SECTIONS:
        _raise_parse_error(
            f"unsupported HELM polymer {ruby_inspect(name)} "
            f"(supported: {', '.join(SUPPORTED_SECTIONS)})", 0)
    body_offset = name_match.end(0)
    closing = section.find("}", body_offset)
    if closing == -1:
        _raise_parse_error("malformed HELM polymer section: missing '}'",
                           len(section))
    if closing != len(section) - 1:
        _raise_parse_error("unexpected content after the HELM polymer body",
                           closing + 1)

    payload = section[body_offset:len(section) - 1]
    if name == "PEPTIDE1":
        return _peptide_node(payload, body_offset)
    if name == "DNA1":
        return _nucleic_node("DNA", payload, body_offset)
    return _nucleic_node("RNA", payload, body_offset)


def _first_index_of_any(text: str, chars: str) -> int:
    positions = [text.index(char) for char in chars if char in text]
    return min(positions) if positions else -1


def _peptide_node(payload: str, body_offset: int) -> Formula:
    residues = [_parse_peptide_monomer(token, offset)
                for token, offset in _split_monomers(payload, body_offset, "peptide")]
    peptide = Peptide(direction=Peptide.DEFAULT_DIRECTION, residues=residues)
    return Formula(nodes=[peptide])


def _parse_peptide_monomer(token: str, offset: int) -> PeptideResidue:
    d_residue = _D_RESIDUE_PATTERN.match(token)
    if d_residue:
        code = PEPTIDE_ONE_LETTER.get(d_residue.group(1))
        if not code:
            _raise_parse_error(
                f"unknown D-residue {ruby_inspect(token)} in HELM peptide", offset)
        return PeptideResidue(code=code, modification="D")
    if token.startswith("["):
        _raise_parse_error(
            f"unsupported HELM peptide monomer {ruby_inspect(token)} "
            "(only natural residues and [dX] D-residues are supported)", offset)

    code = PEPTIDE_ONE_LETTER.get(token)
    if code is None:
        if token not in Peptide.RESIDUE_CODES:
            _raise_parse_error(
                f"unknown HELM peptide monomer {ruby_inspect(token)} "
                "(expected a one-letter or three-letter natural amino-acid code)",
                offset)
        code = token
    return PeptideResidue(code=code, modification=None)


def _nucleic_node(kind: str, payload: str, body_offset: int) -> Formula:
    bases = [_parse_nucleic_monomer(kind, token, offset)
             for token, offset in _split_monomers(payload, body_offset, "nucleic-acid")]
    node = NucleicAcid(kind=kind, direction=NucleicAcid.DEFAULT_DIRECTION, bases=bases)
    return Formula(nodes=[node])


def _parse_nucleic_monomer(kind: str, token: str, offset: int) -> NucleicBase:
    match = _NUCLEIC_MONOMER_PATTERN.match(token)
    if match:
        sugar = match.group(1)
        expected = "d" if kind == "DNA" else "R"
        if sugar != expected:
            _raise_parse_error(
                f"HELM {kind}1 monomer {ruby_inspect(token)} uses the wrong sugar "
                f"({kind} uses {expected}(BASE))", offset)
        return _nucleic_base(kind, match.group(2), token, offset)
    if _BARE_BASE_PATTERN.match(token):
        return _nucleic_base(kind, token, token, offset)
    _raise_parse_error(
        f"unsupported HELM {kind}1 monomer {ruby_inspect(token)}", offset)
    raise AssertionError("unreachable")


def _nucleic_base(kind: str, letter: str, token: str, offset: int) -> NucleicBase:
    allowed = NucleicAcid.BASES[kind]
    if letter in allowed:
        return NucleicBase(code=letter, modification=None)
    if letter == NucleicAcid.OTHER_BASE[kind]:
        _raise_parse_error(
            f"HELM {kind}1 does not accept base {letter} "
            f"(mixed alphabets: {kind} accepts {', '.join(allowed)})", offset)
    _raise_parse_error(
        f"HELM {kind}1 monomer {ruby_inspect(token)} is not allowed "
        f"(allowed bases: {', '.join(allowed)})", offset)
    raise AssertionError("unreachable")


def _split_monomers(payload: str, body_offset: int, kind: str):
    """Dot-separated monomer list with each token's absolute offset in
    the source (the body offset is the payload start)."""
    if payload == "":
        _raise_parse_error(f"HELM {kind} polymer contains no monomers", body_offset)
    tokens = []
    cursor = 0
    for raw in payload.split("."):
        offset = body_offset + cursor
        if raw == "":
            _raise_parse_error(f"empty HELM {kind} monomer", offset)
        if raw != raw.strip():
            _raise_parse_error(f"whitespace is not allowed in a HELM {kind} monomer",
                               offset)
        tokens.append((raw, offset))
        cursor += len(raw) + 1
    return tokens


def _raise_parse_error(message: str, offset: int) -> NoReturn:
    raise ParseError(f"HELM parse error at offset {offset}: {message}")


# -- writing -------------------------------------------------------------

def _single_node(input):
    if not isinstance(input, Formula):
        return input
    nodes = input.nodes
    if len(nodes) != 1:
        raise FormatError(
            "HELM output needs exactly one peptide or nucleic-acid node, "
            f"got {len(nodes)} node(s)")
    return nodes[0]


def _write_peptide(peptide: Peptide) -> str:
    if peptide.direction != Peptide.DEFAULT_DIRECTION:
        raise FormatError(
            "HELM output cannot express peptide direction "
            f"{ruby_inspect(peptide.direction)} (only N->C)")
    if peptide.n_cap is not None or peptide.c_cap is not None:
        raise FormatError(
            "HELM output cannot express peptide terminal caps "
            f"(N={ruby_inspect(peptide.n_cap)}, C={ruby_inspect(peptide.c_cap)})")
    if not peptide.residues:
        raise FormatError("HELM output needs at least one peptide residue")

    letters = [_peptide_letter(residue) for residue in peptide.residues]
    return f"PEPTIDE1{{{'.'.join(letters)}}}{HEADER}{VERSION}"


def _peptide_letter(residue: PeptideResidue) -> str:
    if residue.modification is not None:
        raise FormatError(
            "HELM output cannot express peptide modification "
            f"{ruby_inspect(residue.modification)} on {residue.code} "
            "(only unmodified natural residues)")
    letter = PEPTIDE_THREE_TO_ONE.get(residue.code)
    if not letter:
        raise FormatError(
            "HELM output has no one-letter code for peptide residue "
            f"{ruby_inspect(residue.code)}")
    return letter


def _write_nucleic(node: NucleicAcid) -> str:
    if node.direction != NucleicAcid.DEFAULT_DIRECTION:
        raise FormatError(
            "HELM output cannot express nucleic-acid direction "
            f"{ruby_inspect(node.direction)} (only 5->3)")
    if node.n_cap is not None or node.c_cap is not None:
        raise FormatError(
            "HELM output cannot express nucleic-acid terminal caps "
            f"(N={ruby_inspect(node.n_cap)}, C={ruby_inspect(node.c_cap)})")
    if node.kind not in NucleicAcid.KINDS:
        raise FormatError(
            f"HELM output has no nucleic-acid kind {ruby_inspect(node.kind)} "
            f"(allowed: {', '.join(NucleicAcid.KINDS)})")
    if not node.bases:
        raise FormatError("HELM output needs at least one nucleic-acid base")

    monomers = [_nucleic_monomer_text(node.kind, base) for base in node.bases]
    return f"{node.kind}1{{{'.'.join(monomers)}}}{HEADER}{VERSION}"


def _nucleic_monomer_text(kind: str, base: NucleicBase) -> str:
    if base.modification is not None:
        raise FormatError(
            "HELM output cannot express nucleic-acid modification "
            f"{ruby_inspect(base.modification)} on base {base.code}")
    allowed = NucleicAcid.BASES.get(kind, ())
    if base.code not in allowed:
        raise FormatError(
            f"HELM output cannot express base {ruby_inspect(base.code)} "
            f"in a {kind} sequence (allowed: {', '.join(allowed)})")
    return f"d({base.code})P" if kind == "DNA" else f"R({base.code})P"
