"""Opt-in structure expansion for biologic nodes (asciichem-ruby#373):
turns a fixed-size polymer, peptide, or nucleic-acid node into a
discrete Molecule for InChI derivation. The canonical model is never
changed; expansion is only a derivation step bounded by a documented
atom cap.

- Polymer: a single plain repeat-unit block with a finite positive
  integer `n` is expanded by repeating the authored repeat unit `n`
  times between the head and tail fragments (default H).
- Peptide: residues are expanded to a stereochemical SMILES chain
  (L configuration by default; D flips the alpha centre); prefix
  modifiers become N-acyl or stereo groups; N/C caps and terminal
  OH/NH2 suffix modifiers are supported.
- Nucleic acid: unmodified DNA/RNA bases are expanded to a
  stereochemical phosphodiester SMILES chain in 5'->3' order with
  free terminal OH groups.
"""
from __future__ import annotations

import re
from typing import Optional

from .model import (AsciiChemError, Atom, Bond, Formula, Group, Molecule,
                    NucleicAcid, ParseError, Peptide, Polymer, ruby_inspect)

# Documented cap on the number of atoms in an expanded structure.
MAX_ATOMS = 256

# Side-chain SMILES attached at the alpha carbon, in the
# `N[C@@H](R)C(=O)` backbone order. L configuration (Ile/Thr carry
# their side-chain stereocentre).
PEPTIDE_SIDE_CHAINS = {
    "Ala": "C",
    "Arg": "CCCNC(=N)N",
    "Asn": "CC(N)=O",
    "Asp": "CC(=O)O",
    "Cys": "CS",
    "Gln": "CCC(N)=O",
    "Glu": "CCC(=O)O",
    "His": "Cc1c[nH]cn1",
    "Ile": "[C@@H](C)CC",
    "Leu": "CC(C)C",
    "Lys": "CCCCN",
    "Met": "CCSC",
    "Phe": "Cc1ccccc1",
    "Ser": "CO",
    "Sec": "C[SeH]",
    "Thr": "[C@H](O)C",
    "Trp": "Cc1c[nH]c2ccccc12",
    "Tyr": "Cc1ccc(O)cc1",
    "Val": "C(C)C",
    "Pyl": "CCCCNC(=O)[C@@H]1N=CC[C@H]1C",
}

# N-acyl protecting groups, written as a branch starting at the
# carbonyl carbon bonded to the residue nitrogen.
PEPTIDE_ACYL = {
    "Ac": "C(=O)C",
    "Boc": "C(=O)OC(C)(C)C",
    "Fmoc": "C(=O)OCC1c2ccccc2-c2ccccc21",
}

# Nucleoside SMILES ordered from the 5'-O (leading atom) through
# C5' and the sugar ring to the 3'-O (trailing atom). Concatenating
# units with `P(=O)(O)` links the 3'-O of one unit to the 5'-O of
# the next as a phosphodiester.
NUCLEIC_UNITS = {
    "DNA": {
        "A": "OC[C@H]1O[C@@H](n2c3c(c(N)ncn3)nc2)C[C@@H]1O",
        "C": "OC[C@H]1O[C@@H](n2c(=O)nc(N)cc2)C[C@@H]1O",
        "G": "OC[C@H]1O[C@@H](n2c3nc(N)[nH]c(=O)c3nc2)C[C@@H]1O",
        "T": "OC[C@H]1O[C@@H](n2c(=O)[nH]c(=O)c(C)c2)C[C@@H]1O",
    },
    "RNA": {
        "A": "OC[C@H]1O[C@@H](n2cnc3c2ncnc3N)[C@H](O)[C@@H]1O",
        "C": "OC[C@H]1O[C@@H](n2c(=O)nc(N)cc2)[C@H](O)[C@@H]1O",
        "G": "OC[C@H]1O[C@@H](n2cnc3c(=O)[nH]c(N)nc23)[C@H](O)[C@@H]1O",
        "U": "OC[C@H]1O[C@@H](n2c(=O)[nH]c(=O)cc2)[C@H](O)[C@@H]1O",
    },
}


def expand(node):
    """Expands a Polymer, Peptide, or NucleicAcid node into one
    discrete Molecule, or raises AsciiChemError naming why the node
    cannot be expanded."""
    if isinstance(node, Peptide):
        return _expand_peptide(node)
    if isinstance(node, NucleicAcid):
        return _expand_nucleic(node)
    if isinstance(node, Polymer):
        return _expand_polymer(node)
    raise AsciiChemError(f"cannot expand {type(node).__name__}")


def atom_count(node) -> int:
    if isinstance(node, Atom):
        return 1
    if isinstance(node, (Molecule, Group, Formula)):
        return sum(atom_count(child) for child in node.nodes)
    return 0


# -- peptide -------------------------------------------------------------

def _expand_peptide(peptide: Peptide) -> Molecule:
    residues = peptide.n_to_c_residues()
    if not residues:
        raise AsciiChemError("cannot expand peptide: sequence is empty")

    _validate_peptide_caps(peptide)
    if len(residues) > MAX_ATOMS:
        raise AsciiChemError(
            f"cannot expand peptide: {len(residues)} residues exceed "
            f"the atom cap ({MAX_ATOMS})")

    smiles = _peptide_smiles(residues, peptide.n_cap, peptide.c_cap)
    return _molecule_from_smiles(smiles, "peptide")


def _validate_peptide_caps(peptide: Peptide) -> None:
    n_cap = peptide.n_cap
    if not (n_cap is None or n_cap == "H" or n_cap in PEPTIDE_ACYL):
        raise AsciiChemError(
            f"cannot expand peptide: unsupported N-terminal cap "
            f"{ruby_inspect(n_cap)}")
    if not (peptide.c_cap is None or peptide.c_cap in ("OH", "NH2")):
        raise AsciiChemError(
            f"cannot expand peptide: unsupported C-terminal cap "
            f"{ruby_inspect(peptide.c_cap)}")


def _peptide_smiles(residues, n_cap, c_cap) -> str:
    parts = []
    last_index = len(residues) - 1
    for index, residue in enumerate(residues):
        parts.append(_peptide_residue_smiles(
            residue, index == 0, index == last_index, n_cap, c_cap))
    return "".join(parts)


def _peptide_residue_smiles(residue, first: bool, last: bool,
                            n_cap, c_cap) -> str:
    code = residue.code
    modification = residue.modification
    if not (code == "Gly" or code == "Pro" or code in PEPTIDE_SIDE_CHAINS):
        raise AsciiChemError(
            f"cannot expand peptide: unknown residue {ruby_inspect(code)}")

    prefix_acyl = _peptide_prefix_acyl(modification)
    if first and n_cap in PEPTIDE_ACYL:
        if prefix_acyl:
            raise AsciiChemError(
                "cannot expand peptide: two N-terminal acyl groups "
                f"({n_cap} and {modification})")
        prefix_acyl = PEPTIDE_ACYL[n_cap]
    terminal = _peptide_terminal_atom(modification, last, c_cap)
    if code == "Pro" and prefix_acyl and not first:
        raise AsciiChemError(
            "cannot expand peptide: N-acylation of internal proline "
            "is not supported")

    body = _peptide_backbone_smiles(code, modification, prefix_acyl)
    return f"{body}{terminal}" if last else body


def _peptide_prefix_acyl(modification) -> Optional[str]:
    if modification is None:
        return None
    if modification in ("D", "L"):
        return None
    if modification in PEPTIDE_ACYL:
        return PEPTIDE_ACYL[modification]
    if modification in ("OH", "NH2"):
        return None
    raise AsciiChemError(
        f"cannot expand peptide: unsupported modification "
        f"{ruby_inspect(modification)}")


def _peptide_terminal_atom(modification, last: bool, c_cap) -> Optional[str]:
    if modification in ("OH", "NH2"):
        if not last:
            raise AsciiChemError(
                "cannot expand peptide: suffix modifier "
                f"{ruby_inspect(modification)} on a non-terminal residue")
        return "O" if modification == "OH" else "N"
    if not last:
        return None

    cap = c_cap if c_cap is not None else "OH"
    if cap == "OH":
        return "O"
    if cap == "NH2":
        return "N"
    raise AsciiChemError(
        f"cannot expand peptide: unsupported C-terminal cap {ruby_inspect(cap)}")


def _peptide_backbone_smiles(code: str, modification, prefix_acyl) -> str:
    d_config = modification == "D"
    if code == "Gly":
        if prefix_acyl:
            return f"N({prefix_acyl})CC(=O)"
        return "NCC(=O)"
    if code == "Pro":
        stereo = "@@" if d_config else "@"
        if prefix_acyl:
            return f"N1({prefix_acyl})CCC[C{stereo}H]1C(=O)"
        return f"N1CCC[C{stereo}H]1C(=O)"
    stereo = "@" if d_config else "@@"
    acyl = f"({prefix_acyl})" if prefix_acyl else ""
    return (f"N{acyl}[C{stereo}H]({PEPTIDE_SIDE_CHAINS[code]})C(=O)")


# -- nucleic acid --------------------------------------------------------

def _expand_nucleic(node: NucleicAcid) -> Molecule:
    bases = node.five_to_three_bases()
    if not bases:
        raise AsciiChemError("cannot expand nucleic acid: sequence is empty")

    _validate_nucleic_caps(node)
    if node.kind not in NucleicAcid.KINDS:
        raise AsciiChemError(
            f"cannot expand nucleic acid: unknown kind "
            f"{ruby_inspect(node.kind)}")
    if len(bases) * 15 > MAX_ATOMS:
        raise AsciiChemError(
            f"cannot expand nucleic acid: {len(bases)} bases exceed "
            f"the atom cap ({MAX_ATOMS})")

    units = NUCLEIC_UNITS[node.kind]
    parts = []
    for base in bases:
        if base.modification is not None and base.modification != "":
            raise AsciiChemError(
                "cannot expand nucleic acid: modified base "
                f"{base.code}({base.modification}) is not supported")
        unit = units.get(base.code)
        if unit is None:
            raise AsciiChemError(
                "cannot expand nucleic acid: base "
                f"{ruby_inspect(base.code)} is not allowed in {node.kind}")
        parts.append(unit)
    return _molecule_from_smiles("P(=O)(O)".join(parts), "nucleic acid")


def _validate_nucleic_caps(node: NucleicAcid) -> None:
    if not (node.n_cap is None or node.n_cap == "OH"):
        raise AsciiChemError(
            f"cannot expand nucleic acid: unsupported N-terminal cap "
            f"{ruby_inspect(node.n_cap)}")
    if not (node.c_cap is None or node.c_cap == "OH"):
        raise AsciiChemError(
            f"cannot expand nucleic acid: unsupported C-terminal cap "
            f"{ruby_inspect(node.c_cap)}")


# -- polymer -------------------------------------------------------------

def _expand_polymer(node: Polymer) -> Molecule:
    params = node.params or {}
    n = params.get("n")
    if not (isinstance(n, str) and re.fullmatch(r"[1-9][0-9]*", n)):
        raise AsciiChemError(
            "cannot expand polymer: degree of polymerization "
            f"n={ruby_inspect(n)} is not a fixed positive integer")

    blocks = node.blocks or []
    if not (len(blocks) == 1 and blocks[0].name is None
            and blocks[0].count is None):
        raise AsciiChemError(
            "cannot expand polymer: only a single plain repeat-unit "
            "block is expandable")
    block = blocks[0]
    if not block.nodes:
        raise AsciiChemError("cannot expand polymer: repeat unit is empty")

    count = int(n)
    if count > MAX_ATOMS:
        raise AsciiChemError(
            f"cannot expand polymer: n={count} exceeds the atom cap "
            f"({MAX_ATOMS})")

    body = _smiles_for_biologic_nodes(block.nodes)
    head_text = params.get("head")
    if head_text is None:
        head_text = "H"
    tail_text = params.get("tail")
    if tail_text is None:
        tail_text = "H"
    head = _cap_smiles(head_text, "head")
    tail = _cap_smiles(tail_text, "tail")
    from .smiles import parse_smiles
    body_atoms = atom_count(parse_smiles(body))
    if count * body_atoms > MAX_ATOMS:
        raise AsciiChemError(
            "cannot expand polymer: expanded structure has at least "
            f"{count * body_atoms} atoms, exceeding the atom cap "
            f"({MAX_ATOMS})")

    smiles = f"{head}{body * count}{tail}"
    molecule = _molecule_from_smiles(smiles, "polymer")
    if atom_count(molecule) > MAX_ATOMS:
        raise AsciiChemError(
            "cannot expand polymer: expanded structure exceeds the atom "
            f"cap ({MAX_ATOMS})")
    return molecule


def _cap_smiles(text, label: str) -> str:
    stripped = ("" if text is None else str(text)).strip()
    if stripped == "H":
        return ""

    from .engine import parse_text
    try:
        formula = parse_text(stripped)
    except ParseError as exc:
        raise AsciiChemError(
            f"cannot expand polymer: {label} fragment {ruby_inspect(text)} "
            f"is not supported ({exc})") from exc
    if not (len(formula.nodes) == 1
            and isinstance(formula.nodes[0], Molecule)):
        raise AsciiChemError(
            f"cannot expand polymer: {label} fragment {ruby_inspect(text)} "
            "is not a single fragment")
    return _smiles_for_biologic_nodes(formula.nodes[0].nodes)


def _smiles_for_biologic_nodes(nodes) -> str:
    """Converts an AsciiChem formula-style node list (explicit bonds,
    hydrogens as attached H markers, parenthesised branches) into a
    SMILES fragment. Formula-compressed groups such as `C_6H_5`
    (subscripted heavy atoms) do not define a unique structure and
    are rejected."""
    out: list[str] = []
    pending = None
    have_atom = False

    for node in nodes:
        if isinstance(node, Atom):
            fragment, pending, have_atom = _smiles_atom_fragment(
                node, pending, have_atom)
            out.append(fragment)
        elif isinstance(node, Bond):
            if pending:
                raise AsciiChemError(
                    "cannot expand polymer: two bond tokens in a row")
            pending = node.kind
        elif isinstance(node, Group):
            fragment, pending = _smiles_group_fragment(node, pending)
            out.append(fragment)
        elif isinstance(node, Molecule):
            out.append(_smiles_for_biologic_nodes(node.nodes))
        else:
            raise AsciiChemError(
                "cannot expand polymer: unsupported node "
                f"{type(node).__name__} in repeat unit")
    if pending:
        raise AsciiChemError("cannot expand polymer: dangling bond token")
    result = "".join(out)
    if not result:
        raise AsciiChemError("cannot expand polymer: empty fragment")
    return result


def _smiles_atom_fragment(node: Atom, pending, have_atom: bool):
    if node.element == "H":
        if pending:
            return f"{_bond_symbol(pending)}[H]", None, True
        if have_atom:
            return "", None, have_atom
        raise AsciiChemError(
            "cannot expand polymer: hydrogen fragment has no attachment atom")

    _validate_smiles_atom(node)
    fragment = []
    if pending:
        fragment.append(_bond_symbol(pending))
        pending = None
    elif have_atom:
        raise AsciiChemError(
            "cannot expand polymer: adjacent atoms without an explicit "
            "bond token")
    fragment.append(node.element)
    return "".join(fragment), pending, True


def _smiles_group_fragment(node: Group, pending):
    if node.multiplicity:
        raise AsciiChemError(
            "cannot expand polymer: grouped multiplicity is not supported")
    if node.bracket != "paren":
        raise AsciiChemError(
            "cannot expand polymer: only parenthesised branches are supported")

    inner_nodes = []
    for child in node.nodes:
        if isinstance(child, Molecule):
            inner_nodes.extend(child.nodes)
        else:
            inner_nodes.append(child)
    inner = _smiles_for_biologic_nodes(inner_nodes)
    branch_bond = _bond_symbol(pending) if pending else ""
    return f"({branch_bond}{inner})", None


def _validate_smiles_atom(node: Atom) -> None:
    if node.subscript:
        raise AsciiChemError(
            "cannot expand polymer: formula-compressed atom "
            f"{node.element}_{node.subscript} does not define a unique "
            "structure")
    unsupported = (node.isotope, node.atomic_number, node.superscript,
                   node.charge, node.oxidation_state, node.lone_pairs,
                   node.radical_electrons, node.ring_closures, node.aromatic,
                   node.hydrogens, node.atom_parity, node.chirality,
                   node.atom_map)
    if any(value is not None and value is not False for value in unsupported):
        raise AsciiChemError(
            f"cannot expand polymer: annotated atom {node.element} is not "
            "supported")


def _bond_symbol(kind) -> str:
    if kind in ("single", "-"):
        return "-"
    if kind in ("double", "="):
        return "="
    if kind in ("triple", "#"):
        return "#"
    if kind in ("aromatic", ":"):
        return ":"
    raise AsciiChemError(
        f"cannot expand polymer: unsupported bond kind :{kind}")


def _molecule_from_smiles(smiles: str, kind: str) -> Molecule:
    from .smiles import parse_smiles
    formula = parse_smiles(smiles)
    molecules = [node for node in formula.nodes if isinstance(node, Molecule)]
    if not (len(formula.nodes) == 1 and len(molecules) == 1):
        raise AsciiChemError(
            f"cannot expand {kind}: expanded structure is not a single "
            "molecule")
    molecule = molecules[0]
    atoms = atom_count(molecule)
    if atoms > MAX_ATOMS:
        raise AsciiChemError(
            f"cannot expand {kind}: expanded structure has {atoms} atoms, "
            f"exceeding the atom cap ({MAX_ATOMS})")
    return molecule
