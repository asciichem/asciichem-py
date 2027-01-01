"""HELM (Hierarchical Editing Language for Macromolecules) ingest and
egress edge (asciichem-ruby#353, asciichem-ruby#374). HELM is an
exchange notation, not a native AsciiChem syntax: `parse` maps the
supported subset to the native Peptide / NucleicAcid nodes, and
`write` emits canonical HELM back.

Supported subset:
- `PEPTIDE1{His.Ser.Gln}$$$$V2.0` - natural amino acids as
  three-letter codes or one-letter codes (`H.S.Q`, including `U` for
  Sec and `O` for Pyl); `[dX]` D-residues (`[dA]` -> Ala with
  modification `D`); bracketed residue modifications
  `[Ac-Ala]`/`[Ala-NH2]` (prefix and suffix modifiers); and terminal
  caps `[N=Ac]`/`[C=NH2]` (plus the aliases `[ac]`/`[Ac]` at the
  N-terminus and `[am]`/`[NH2]` at the C-terminus).
- `DNA1{d(A)P.d(G)P.d(C)P.d(T)P}$$$$V2.0` or `DNA1{A.G.C.T}` - the
  optional `P` after each `d(B)`, or bare base letters; a modification
  is carried inside the sugar parentheses as `d(C(m6A))P` (bare
  `C(m6A)` also accepted); terminal caps as `[N=OH]` / `[C=OH]`.
- `RNA1{R(A)P.R(U)P}$$$$V2.0` or `RNA1{A.U}`.

Sequences are always written in chemical order (N->C for peptides,
5'->3' for nucleic acids): a reversed AsciiChem direction is emitted
in chemical order, and ingest always produces the default direction
(`N->C` / `5->3`). Everything outside the supported subset (other
chemistries, connection sections) is rejected with a positioned
ParseError naming the offset.
"""
from __future__ import annotations

import re
from typing import NoReturn

from .model import (FormatError, Formula, NucleicAcid, NucleicBase,
                    ParseError, Peptide, PeptideResidue, ruby_inspect)

VERSION = "V2.0"
HEADER = "$$$$"
SUPPORTED_SECTIONS = ("PEPTIDE1", "DNA1", "RNA1")
PEPTIDE_ONE_LETTER = dict(Peptide.ONE_LETTER_CODES)
PEPTIDE_THREE_TO_ONE = {code: letter
                        for letter, code in PEPTIDE_ONE_LETTER.items()}

CAP_PATTERN = re.compile(r"\A\[([NC])=([^\[\]\s]+)\]\Z")
BRACKET_MODIFICATION_PATTERN = re.compile(
    r"\A\[([A-Za-z0-9]+)-([A-Za-z0-9]+)\]\Z")
_NAME_PATTERN = re.compile(r"\A([A-Za-z][A-Za-z0-9]*)\{")
_D_RESIDUE_PATTERN = re.compile(r"\A\[d([A-Z])\]\Z")
_NUCLEIC_MONOMER_PATTERN = re.compile(
    r"\A([dR])\(([ACGTU])(?:\(([^()]+)\))?\)P?\Z")
_BARE_BASE_PATTERN = re.compile(
    r"\A([ACGTU])(?:\(([^()]+)\))?\Z")


def parse(source) -> Formula:
    """Parses a supported HELM string into a Formula holding one
    Peptide or NucleicAcid node."""
    text = str(source if source is not None else "")
    header_index = text.find(HEADER)
    if header_index == -1:
        _raise_parse_error(f"missing the {HEADER} version terminator", len(text))

    version_offset = header_index + len(HEADER)
    version = text[version_offset:].strip()
    if version != VERSION:
        _raise_parse_error(
            f"unsupported HELM version {ruby_inspect(version)} (expected {VERSION})",
            version_offset)

    return _parse_section(text[:header_index])


def write(input) -> str:
    """Emits canonical HELM for a Peptide or NucleicAcid node (or a
    Formula holding exactly one of them). Sequences are emitted in
    chemical order, so reversed directions are expressed by reversing
    the monomer order; modifications and terminal caps have a
    documented bracket form."""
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
    tokens = _split_monomers(payload, body_offset, "peptide")
    n_cap = None
    c_cap = None
    residues: list[PeptideResidue] = []
    for index, (token, offset) in enumerate(tokens):
        cap = (_generic_cap(token, offset, len(tokens), index, "peptide")
               or _alias_cap(token, offset, len(tokens), index))
        if cap:
            side, value = cap
            if side == "N":
                n_cap = value
            else:
                c_cap = value
        else:
            residues.append(_parse_peptide_monomer(token, offset))
    if not residues:
        _raise_parse_error("HELM peptide polymer contains no residues", body_offset)

    peptide = Peptide(
        direction=Peptide.DEFAULT_DIRECTION,
        n_cap=n_cap,
        c_cap=c_cap,
        residues=residues,
    )
    return Formula(nodes=[peptide])


def _generic_cap(token: str, offset: int, token_count: int, index: int, kind: str):
    """Generic terminal cap token `[N=...]` / `[C=...]`. Only the first
    token may be an N cap and only the last a C cap."""
    match = CAP_PATTERN.match(token)
    if not match:
        return None

    side = match.group(1)
    if side == "N" and index > 0:
        _raise_parse_error(
            f"HELM {kind} N-terminal cap {ruby_inspect(token)} "
            "must be the first monomer", offset)
    if side == "C" and index != token_count - 1:
        _raise_parse_error(
            f"HELM {kind} C-terminal cap {ruby_inspect(token)} "
            "must be the last monomer", offset)
    return (side, match.group(2))


def _alias_cap(token: str, offset: int, token_count: int, index: int):
    """Pistoia-style cap aliases: `[ac]`/`[Ac]` as the first monomer is
    an N-terminal Ac cap, `[am]`/`[NH2]` as the last is a C-terminal
    NH2 cap."""
    if token in ("[ac]", "[Ac]"):
        if index != 0:
            _raise_parse_error(
                f"HELM peptide N-terminal cap {ruby_inspect(token)} "
                "must be the first monomer", offset)
        return ("N", "Ac")
    if token in ("[am]", "[NH2]"):
        if index != token_count - 1:
            _raise_parse_error(
                f"HELM peptide C-terminal cap {ruby_inspect(token)} "
                "must be the last monomer", offset)
        return ("C", "NH2")
    return None


def _parse_peptide_monomer(token: str, offset: int) -> PeptideResidue:
    d_residue = _D_RESIDUE_PATTERN.match(token)
    if d_residue:
        code = PEPTIDE_ONE_LETTER.get(d_residue.group(1))
        if not code:
            _raise_parse_error(
                f"unknown D-residue {ruby_inspect(token)} in HELM peptide", offset)
        return PeptideResidue(code=code, modification="D")
    if token.startswith("["):
        return _bracket_modified_residue(token, offset)

    code = PEPTIDE_ONE_LETTER.get(token)
    if code is None:
        code = _three_letter_residue(token, offset)
    return PeptideResidue(code=code, modification=None)


def _bracket_modified_residue(token: str, offset: int) -> PeptideResidue:
    """Bracketed residue modifications in canonical label form:
    `[Ac-Ala]`, `[Boc-Gly]`, `[Ala-NH2]`, `[Ser-OH]`."""
    match = BRACKET_MODIFICATION_PATTERN.match(token)
    if match:
        first = match.group(1)
        second = match.group(2)
        if (first in Peptide.PREFIX_MODIFIERS
                and second in Peptide.RESIDUE_CODES):
            return PeptideResidue(code=second, modification=first)
        if (first in Peptide.RESIDUE_CODES
                and second in Peptide.SUFFIX_MODIFIERS):
            return PeptideResidue(code=first, modification=second)

    _raise_parse_error(
        f"unsupported HELM peptide monomer {ruby_inspect(token)} "
        "(only natural residues, [dX] D-residues, bracketed modifications "
        "such as [Ac-Ala] or [Ala-NH2], and terminal caps are supported)", offset)


def _three_letter_residue(token: str, offset: int) -> str:
    if token in Peptide.RESIDUE_CODES:
        return token
    _raise_parse_error(
        f"unknown HELM peptide monomer {ruby_inspect(token)} "
        "(expected a one-letter or three-letter natural amino-acid code)",
        offset)


def _nucleic_node(kind: str, payload: str, body_offset: int) -> Formula:
    tokens = _split_monomers(payload, body_offset, "nucleic-acid")
    n_cap = None
    c_cap = None
    bases: list[NucleicBase] = []
    for index, (token, offset) in enumerate(tokens):
        cap = _generic_cap(token, offset, len(tokens), index, "nucleic-acid")
        if cap:
            side, value = cap
            if side == "N":
                n_cap = value
            else:
                c_cap = value
        else:
            bases.append(_parse_nucleic_monomer(kind, token, offset))
    if not bases:
        _raise_parse_error("HELM nucleic-acid polymer contains no monomers",
                           body_offset)

    node = NucleicAcid(
        kind=kind,
        direction=NucleicAcid.DEFAULT_DIRECTION,
        n_cap=n_cap,
        c_cap=c_cap,
        bases=bases,
    )
    return Formula(nodes=[node])


def _parse_nucleic_monomer(kind: str, token: str, offset: int) -> NucleicBase:
    match = _NUCLEIC_MONOMER_PATTERN.match(token)
    if match:
        expected = "d" if kind == "DNA" else "R"
        if match.group(1) != expected:
            _raise_parse_error(
                f"HELM {kind}1 monomer {ruby_inspect(token)} uses the wrong sugar "
                f"({kind} uses {expected}(BASE))", offset)
        return _nucleic_base(kind, match.group(2), match.group(3), token, offset)
    bare = _BARE_BASE_PATTERN.match(token)
    if bare:
        return _nucleic_base(kind, bare.group(1), bare.group(2), token, offset)
    _raise_parse_error(
        f"unsupported HELM {kind}1 monomer {ruby_inspect(token)}", offset)
    raise AssertionError("unreachable")


def _nucleic_base(kind: str, letter: str, modification, token: str,
                  offset: int) -> NucleicBase:
    if modification is not None and re.search(r"\s", modification):
        _raise_parse_error(
            f"HELM {kind}1 base modification "
            f"{ruby_inspect(modification)} must not contain whitespace",
            offset)
    allowed = NucleicAcid.BASES[kind]
    if letter not in allowed:
        if letter == NucleicAcid.OTHER_BASE[kind]:
            _raise_parse_error(
                f"HELM {kind}1 does not accept base {letter} "
                f"(mixed alphabets: {kind} accepts {', '.join(allowed)})", offset)
        _raise_parse_error(
            f"HELM {kind}1 monomer {ruby_inspect(token)} is not allowed "
            f"(allowed bases: {', '.join(allowed)})", offset)

    return NucleicBase(code=letter, modification=modification)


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
    if not peptide.residues:
        raise FormatError("HELM output needs at least one peptide residue")

    tokens = []
    if peptide.n_cap is not None:
        tokens.append(_cap_token("N", peptide.n_cap))
    for residue in peptide.n_to_c_residues():
        tokens.append(_peptide_monomer_text(residue))
    if peptide.c_cap is not None:
        tokens.append(_cap_token("C", peptide.c_cap))
    return f"PEPTIDE1{{{'.'.join(tokens)}}}{HEADER}{VERSION}"


def _peptide_monomer_text(residue: PeptideResidue) -> str:
    modification = residue.modification
    letter = PEPTIDE_THREE_TO_ONE.get(residue.code)
    if modification is None or modification == "":
        if not letter:
            raise FormatError(
                "HELM output has no one-letter code for peptide residue "
                f"{ruby_inspect(residue.code)}")
        return letter

    if modification == "D":
        if not letter:
            raise FormatError(
                "HELM output has no one-letter code for peptide residue "
                f"{ruby_inspect(residue.code)}")
        return f"[d{letter}]"

    if modification in Peptide.PREFIX_MODIFIERS:
        return f"[{modification}-{residue.code}]"
    if modification in Peptide.SUFFIX_MODIFIERS:
        return f"[{residue.code}-{modification}]"

    raise FormatError(
        "HELM output cannot express peptide modification "
        f"{ruby_inspect(modification)} on {residue.code}")


def _write_nucleic(node: NucleicAcid) -> str:
    if node.kind not in NucleicAcid.KINDS:
        raise FormatError(
            f"HELM output has no nucleic-acid kind {ruby_inspect(node.kind)} "
            f"(allowed: {', '.join(NucleicAcid.KINDS)})")
    if not node.bases:
        raise FormatError("HELM output needs at least one nucleic-acid base")

    tokens = []
    if node.n_cap is not None:
        tokens.append(_cap_token("N", node.n_cap))
    for base in node.five_to_three_bases():
        tokens.append(_nucleic_monomer_text(node.kind, base))
    if node.c_cap is not None:
        tokens.append(_cap_token("C", node.c_cap))
    return f"{node.kind}1{{{'.'.join(tokens)}}}{HEADER}{VERSION}"


def _nucleic_monomer_text(kind: str, base: NucleicBase) -> str:
    allowed = NucleicAcid.BASES[kind]
    if base.code not in allowed:
        raise FormatError(
            f"HELM output cannot express base {ruby_inspect(base.code)} "
            f"in a {kind} sequence (allowed: {', '.join(allowed)})")
    modification = base.modification
    if modification and ("(" in modification or ")" in modification
                         or re.search(r"\s", modification)
                         or "." in modification):
        raise FormatError(
            "HELM output cannot express nucleic-acid modification "
            f"{ruby_inspect(modification)} on base {base.code}")

    monomer = (f"{base.code}({modification})"
               if modification and modification != "" else base.code)
    sugar = "d" if kind == "DNA" else "R"
    return f"{sugar}({monomer})P"


def _cap_token(side: str, value) -> str:
    if value is None or str(value) == "" or re.search(r"[\s\[\]]", str(value)):
        raise FormatError(
            f"HELM output cannot express terminal cap {ruby_inspect(value)}")
    return f"[{side}={value}]"
