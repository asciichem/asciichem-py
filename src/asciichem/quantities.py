"""Quantitative tools on the semantic model (asciichem-ruby#352): the
Python mirror of AsciiChem::Quantities.

    balance("C_3H_8 + O_2 -> CO_2 + H_2O")  # balanced Formula
    mass("H_2O")                             # MassResult
    oxidation("H_2SO_4")                     # OxidationResult

Every entry point accepts AsciiChem source text or a parsed Formula.
Failures raise QuantitiesError (an AsciiChemError).
"""
from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional, Union

from . import periodic_table, text as text_renderer
from .engine import parse_text
from .model import (Adduct, AsciiChemError, Atom, Bond, Electron,
                    ElectronConfiguration, EmbeddedMath, Formula, Group,
                    Molecule, Reaction, ReactionCascade, Text)


class QuantitiesError(AsciiChemError):
    """A quantitative-tool failure: unbalanceable reaction, missing
    data, fractional or ambiguous oxidation states."""


# -- composition ---------------------------------------------------------

@dataclass(frozen=True)
class CompositionResult:
    elements: dict[str, int]
    isotopes: dict[str, dict[str, int]]
    charge: int


def species_composition(node) -> CompositionResult:
    """The composition of one species (a reaction term): the species'
    own stoichiometric coefficient is NOT applied - it is the unknown
    the balancer solves for. Coefficients of nested molecules, adduct
    components and group multiplicities are applied."""
    return _tally(node, top=True)


def formula_composition(node) -> CompositionResult:
    """The composition of a whole formula: every stoichiometric
    coefficient is applied (`2H_2O` counts two waters; the `5` of
    `CuSO4 . 5H2O` counts five)."""
    return _tally(node, top=False)


def _tally(node, top: bool) -> CompositionResult:
    elements: dict[str, int] = {}
    isotopes: dict[str, dict[str, int]] = {}
    acc = {"charge": 0}
    _walk(node, elements, isotopes, acc, 1, top)
    return CompositionResult(elements=elements, isotopes=isotopes,
                             charge=acc["charge"])


def _walk(node, elements: dict[str, int],
          isotopes: dict[str, dict[str, int]], acc: dict[str, int],
          mult: int, top: bool) -> None:
    if isinstance(node, Formula):
        for child in node.nodes:
            _walk(child, elements, isotopes, acc, mult, False)
    elif isinstance(node, Molecule):
        coefficient = 1 if top else node.stoichiometric_coefficient()
        for child in node.nodes:
            _walk(child, elements, isotopes, acc, mult * coefficient, False)
    elif isinstance(node, Group):
        for child in node.nodes:
            _walk(child, elements, isotopes, acc,
                  mult * _group_multiplier(node), False)
    elif isinstance(node, Adduct):
        for component in node.components:
            _walk(component, elements, isotopes, acc, mult, False)
    elif isinstance(node, Electron):
        coefficient = 1 if top else node.stoichiometric_coefficient()
        acc["charge"] += node.charge_value() * mult * coefficient
    elif isinstance(node, Atom):
        _walk_atom(node, elements, isotopes, acc, mult)
    elif isinstance(node, (Bond, EmbeddedMath, Text, ElectronConfiguration)):
        pass
    else:
        raise QuantitiesError(
            f"cannot compose {type(node).__name__}: unsupported node kind")


def _walk_atom(atom: Atom, elements: dict[str, int],
               isotopes: dict[str, dict[str, int]], acc: dict[str, int],
               mult: int) -> None:
    count = _subscript_count(atom)
    if count is None:
        raise QuantitiesError(
            f"cannot compose variable-subscript atom {atom.element}")
    total = (1 if count == 0 else count) * mult
    elements[atom.element] = elements.get(atom.element, 0) + total
    by_isotope = isotopes.setdefault(atom.element, {})
    key = atom.isotope or ""
    by_isotope[key] = by_isotope.get(key, 0) + total
    # A formal charge on an atom is the species charge as authored
    # (`SO_4^2-` carries 2- on the O atom) - not multiplied by the
    # atom's subscript count.
    acc["charge"] += _charge_value(atom.charge) * mult


def _subscript_count(atom: Atom) -> Optional[int]:
    if atom.subscript is None:
        return 1
    digits = atom.subscript.removeprefix("{").removesuffix("}")
    return int(digits) if re.fullmatch(r"[0-9]+", digits) else None


def _group_multiplier(group: Group) -> int:
    raw = group.multiplicity
    if raw is None or not re.fullmatch(r"[0-9]+", raw):
        return 1
    value = int(raw)
    return value if value > 0 else 1


def _charge_value(charge: Optional[str]) -> int:
    """Integer formal charge from a canonical charge string ("2+", "+",
    "-", "3-", and the legacy prefix forms "+2", "-1")."""
    if not charge:
        return 0
    match = re.fullmatch(r"([0-9]+)([+-])", charge)
    if match:
        value, sign = int(match.group(1)), match.group(2)
    else:
        match = re.fullmatch(r"([+-])([0-9]+)", charge)
        if match:
            sign, value = match.group(1), int(match.group(2))
        elif charge in ("+", "-"):
            sign, value = charge, 1
        else:
            raise QuantitiesError(f"unrecognised charge {charge!r}")
    return value if sign == "+" else -value


# -- balancer ------------------------------------------------------------

def balance(input_: Union[str, Formula]) -> Formula:
    """Solves the smallest positive integer stoichiometric coefficients
    over element and charge conservation by exact rational Gaussian
    elimination; returns the balanced Formula (a coefficient of 1 is
    omitted)."""
    formula = _as_formula(input_)
    reaction = next((node for node in formula.nodes
                     if isinstance(node, Reaction)), None)
    if reaction is None:
        raise QuantitiesError(
            "cannot balance: the input is not a reaction (expected ->)")
    species = list(reaction.reactants) + list(reaction.products)
    coefficients = _solve(species, len(reaction.reactants))
    _apply_coefficients(species, coefficients)
    return formula


def _as_formula(input_: Union[str, Formula]) -> Formula:
    return parse_text(input_) if isinstance(input_, str) else input_


def _solve(species: list, reactant_count: int) -> list[int]:
    compositions = [species_composition(node) for node in species]
    rows = _constraint_rows(compositions, reactant_count)
    basis = _nullspace(rows, len(species))
    if not basis:
        raise QuantitiesError(
            f"cannot balance: no combination of these {len(species)} "
            "species conserves every element and charge")
    if len(basis) > 1:
        raise QuantitiesError(
            f"cannot balance: underdetermined — {len(basis)} independent "
            "balances exist")
    return _positive_integers(basis[0], species)


def _constraint_rows(compositions: list[CompositionResult],
                     reactant_count: int) -> list[list[int]]:
    """One row per element (sorted) plus the charge row when any species
    is charged. Reactants are positive columns, products negative."""
    elements = sorted({element for comp in compositions
                       for element in comp.elements})
    signs = [1 if index < reactant_count else -1
             for index in range(len(compositions))]
    rows = [[comp.elements.get(element, 0) * signs[index]
             for index, comp in enumerate(compositions)]
            for element in elements]
    if any(comp.charge != 0 for comp in compositions):
        rows.append([comp.charge * signs[index]
                     for index, comp in enumerate(compositions)])
    return rows


def _nullspace(rows: list[list[int]], ncols: int) -> list[list[Fraction]]:
    matrix = [[Fraction(value) for value in row] for row in rows]
    pivot_cols = _row_reduce(matrix, ncols)
    basis: list[list[Fraction]] = []
    for free in range(ncols):
        if free in pivot_cols:
            continue
        vector = [Fraction(0)] * ncols
        vector[free] = Fraction(1)
        for row, col in enumerate(pivot_cols):
            vector[col] = -matrix[row][free]
        basis.append(vector)
    return basis


def _row_reduce(matrix: list[list[Fraction]], ncols: int) -> list[int]:
    pivot_cols: list[int] = []
    row = 0
    for col in range(ncols):
        pivot = next((r for r in range(row, len(matrix))
                      if matrix[r][col] != 0), None)
        if pivot is None:
            continue
        matrix[row], matrix[pivot] = matrix[pivot], matrix[row]
        divisor = matrix[row][col]
        matrix[row] = [value / divisor for value in matrix[row]]
        for r in range(len(matrix)):
            if r == row or matrix[r][col] == 0:
                continue
            factor = matrix[r][col]
            matrix[r] = [value - factor * matrix[row][c]
                         for c, value in enumerate(matrix[r])]
        pivot_cols.append(col)
        row += 1
        if row == len(matrix):
            break
    return pivot_cols


def _positive_integers(vector: list[Fraction], species: list) -> list[int]:
    integers = _to_integers(vector)
    if all(value <= 0 for value in integers):
        integers = [abs(value) for value in integers]
    if not all(value > 0 for value in integers):
        zero = [index for index, value in enumerate(integers) if value <= 0]
        names = ", ".join(text_renderer.render(species[index])
                          for index in zero)
        raise QuantitiesError(
            f"cannot balance: no positive integer solution ({names})")
    divisor = 0
    for value in integers:
        divisor = math.gcd(divisor, value)
    return [value // divisor for value in integers]


def _to_integers(vector: list[Fraction]) -> list[int]:
    denominator = 1
    for value in vector:
        denominator = math.lcm(denominator, value.denominator)
    return [int(value * denominator) for value in vector]


def _apply_coefficients(species: list, coefficients: list[int]) -> None:
    for node, coefficient in zip(species, coefficients):
        if coefficient > 1 and not isinstance(node, Molecule):
            raise QuantitiesError(
                "cannot balance: only molecules can carry a coefficient")
        node.coefficient = str(coefficient) if coefficient > 1 else None


# -- mass ----------------------------------------------------------------

MOLAR_DECIMALS = 4
EXACT_DECIMALS = 6
FRACTION_DECIMALS = 6


@dataclass(frozen=True)
class CompositionRow:
    element: str
    count: int
    mass_fraction: Optional[float]


@dataclass(frozen=True)
class MassResult:
    formula: str
    molar_mass: Optional[float]
    exact_mass: Optional[float]
    composition: list[CompositionRow]


def mass(input_: Union[str, Formula]) -> MassResult:
    """Molar mass (standard atomic weights) and exact mass (isotope-aware
    monoisotopic) with the element composition in Hill order."""
    formula = _as_formula(input_)
    if any(isinstance(node, (Reaction, ReactionCascade))
           for node in formula.nodes):
        raise QuantitiesError("mass needs a formula, not a reaction")
    composition = formula_composition(formula)
    if not composition.elements:
        raise QuantitiesError("mass needs a chemical formula")
    molar = _molar_mass(composition.elements)
    exact = _exact_mass(composition.isotopes)
    return MassResult(
        formula=text_renderer.render(formula),
        molar_mass=None if molar is None
        else _round(molar, MOLAR_DECIMALS),
        exact_mass=None if exact is None
        else _round(exact, EXACT_DECIMALS),
        composition=_composition_rows(composition.elements, molar),
    )


def _molar_mass(elements: dict[str, int]) -> Optional[float]:
    total = 0.0
    for element, count in elements.items():
        weight = periodic_table.atomic_mass(element)
        if weight is None:
            return None
        total += weight * count
    return total


def _exact_mass(isotopes: dict[str, dict[str, int]]) -> Optional[float]:
    total = 0.0
    for element, by_isotope in isotopes.items():
        for isotope, count in by_isotope.items():
            value = _isotope_mass(element, isotope)
            if value is None:
                return None
            total += value * count
    return total


def _isotope_mass(element: str, isotope: str) -> Optional[float]:
    """A labelled isotope uses its nuclide mass (an isotope outside the
    table falls back to its nominal mass number); an unlabelled atom
    uses the element's most abundant (monoisotopic) mass."""
    if isotope == "":
        return periodic_table.monoisotopic_mass(element)
    exact = periodic_table.nuclide_mass(element, isotope)
    return exact if exact is not None else float(isotope)


def _composition_rows(elements: dict[str, int],
                      molar: Optional[float]) -> list[CompositionRow]:
    rows: list[CompositionRow] = []
    for element, count in _hill_order(elements):
        weight = periodic_table.atomic_mass(element)
        fraction = (None if weight is None or molar is None or molar <= 0
                    else _round(weight * count / molar, FRACTION_DECIMALS))
        rows.append(CompositionRow(element=element, count=count,
                                   mass_fraction=fraction))
    return rows


def _hill_order(elements: dict[str, int]) -> list[tuple[str, int]]:
    """Hill order: with carbon - C, then H, then the rest alphabetically;
    without carbon - everything alphabetically."""
    present = [(element, count) for element, count in elements.items()
               if count != 0]
    if not any(element == "C" for element, _ in present):
        return sorted(present)
    carbon = [("C", elements["C"])]
    hydrogen = [("H", elements["H"])] if elements.get("H") else []
    others = sorted((element, count) for element, count in present
                    if element not in ("C", "H"))
    return carbon + hydrogen + others


def _round(value: float, digits: int) -> float:
    """Ruby Float#round semantics (half away from zero)."""
    factor = 10 ** digits
    scaled = value * factor
    rounded = (math.floor(scaled + 0.5) if scaled >= 0
               else math.ceil(scaled - 0.5))
    return rounded / factor


def format_mass(result: MassResult) -> str:
    """Human line: `H_2O: 18.015 g/mol (exact 18.0106)`."""
    molar = ("unknown" if result.molar_mass is None
             else f"{result.molar_mass:.3f}")
    line = f"{result.formula}: {molar} g/mol"
    if result.exact_mass is not None:
        line += f" (exact {result.exact_mass:.4f})"
    return line


# -- oxidation states ----------------------------------------------------

# Elements with a single standard oxidation state in common compounds.
_FIXED = {
    "F": -1,
    "Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1,
    "Be": 2, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2,
    "Al": 3, "Sc": 3, "Zn": 2, "Ag": 1,
}
_METALS = ("Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba", "Al",
           "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ag",
           "Sn", "Pb", "Bi", "U")
_NONMETALS = ("B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br",
              "I")
_HALOGENS = ("Cl", "Br", "I")
# Partners that make oxygen a variable element (peroxides and
# superoxides: H2O2, Na2O2, KO2) - transition-metal oxoanions keep the
# standard O = -2.
_ALKALI_LIKE = ("H", "Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr",
                "Ba")
# Candidate states for elements solved by charge conservation when more
# than one element type is unassigned (bounded search; no guessing -
# zero or multiple hits raise).
_CANDIDATES = {
    "S": [-2, 0, 2, 4, 6],
    "N": [-3, 0, 1, 2, 3, 4, 5],
    "P": [-3, 0, 3, 5],
    "Cl": [-1, 1, 3, 5, 7],
    "Br": [-1, 1, 3, 5, 7],
    "I": [-1, 1, 3, 5, 7],
    "C": [-4, -3, -2, -1, 0, 1, 2, 3, 4],
    "Fe": [2, 3],
    "Cu": [1, 2],
    "Mn": [2, 3, 4, 6, 7],
    "Cr": [2, 3, 6],
    "O": [-2, -1, 1, 2],
}


@dataclass(frozen=True)
class OxidationAtom:
    index: int
    element: str
    oxidation_state: int


@dataclass(frozen=True)
class OxidationElement:
    element: str
    oxidation_state: int


@dataclass(frozen=True)
class OxidationResult:
    formula: str
    atoms: list[OxidationAtom]
    by_element: list[OxidationElement]


def oxidation(input_: Union[str, Formula]) -> OxidationResult:
    """Assigns oxidation states from standard rules (F, alkali and
    alkaline-earth metals, Zn/Ag/Sc/Al, H, O, halogens) and charge
    conservation; a single unassigned element is solved exactly, several
    are searched over bounded candidate states. A fractional state or an
    ambiguous assignment raises explicitly instead of guessing."""
    formula = _as_formula(input_)
    if any(isinstance(node, (Reaction, ReactionCascade))
           for node in formula.nodes):
        raise QuantitiesError("oxidation needs a formula, not a reaction")
    composition = formula_composition(formula)
    elements = {element: count for element, count in
                composition.elements.items() if count != 0}
    if not elements:
        raise QuantitiesError("oxidation needs a chemical formula")
    states = _assign(elements, composition.charge)
    return _build_oxidation(formula, elements, states)


def _assign(elements: dict[str, int], charge: int) -> dict[str, int]:
    if len(elements) == 1 and charge == 0:
        return {element: 0 for element in elements}
    states: dict[str, int] = {}
    for element, state in _FIXED.items():
        if element in elements:
            states[element] = state
    _assign_hydrogen(elements, states)
    _assign_oxygen(elements, states)
    _assign_halogens(elements, states)
    _solve_remaining(elements, charge, states)
    return states


def _assign_hydrogen(elements: dict[str, int],
                     states: dict[str, int]) -> None:
    if "H" not in elements or "H" in states:
        return
    partners = [element for element in elements if element != "H"]
    if not partners:
        states["H"] = 0
    elif any(partner in _NONMETALS for partner in partners):
        states["H"] = 1
    elif all(partner in _METALS for partner in partners):
        states["H"] = -1
    # Otherwise hydrogen stays unassigned for charge conservation.


def _assign_oxygen(elements: dict[str, int],
                   states: dict[str, int]) -> None:
    """Oxygen is -2 except where F or peroxide/superoxide chemistry makes
    it a variable element - then charge conservation decides (H2O2 ->
    -1, OF2 -> +2, HOF -> 0)."""
    if "O" not in elements or "O" in states:
        return
    if "F" in elements:
        return
    if _oxygen_variable(elements):
        return
    states["O"] = -2


def _oxygen_variable(elements: dict[str, int]) -> bool:
    if elements.get("O", 0) < 2:
        return False
    others = [element for element in elements if element != "O"]
    return not others or all(element in _ALKALI_LIKE for element in others)


def _assign_halogens(elements: dict[str, int],
                     states: dict[str, int]) -> None:
    if "O" in elements or "F" in elements:
        return
    for element in _HALOGENS:
        if element in elements and element not in states:
            states[element] = -1


def _solve_remaining(elements: dict[str, int], charge: int,
                     states: dict[str, int]) -> None:
    known = sum(state * elements[element] for element, state in states.items())
    remaining = charge - known
    unknown = [element for element in elements if element not in states]
    if not unknown:
        if remaining != 0:
            raise QuantitiesError(
                "cannot assign oxidation states: the assigned states sum "
                f"to {known}, not the overall charge {charge}")
        return
    if len(unknown) == 1:
        _solve_single(unknown[0], elements, remaining, states)
    else:
        _solve_multiple(unknown, elements, remaining, states)


def _solve_single(element: str, elements: dict[str, int], remaining: int,
                  states: dict[str, int]) -> None:
    count = elements[element]
    if remaining % count != 0:
        raise QuantitiesError(
            "cannot assign oxidation states: "
            f"{element} would need the fractional state "
            f"{Fraction(remaining, count)}")
    states[element] = remaining // count


def _solve_multiple(unknown: list[str], elements: dict[str, int],
                    remaining: int, states: dict[str, int]) -> None:
    candidates: list[list[int]] = []
    for element in unknown:
        if element not in _CANDIDATES:
            raise QuantitiesError(
                "cannot assign oxidation states: "
                f"no candidate states for {element}")
        candidates.append(_CANDIDATES[element])
    solutions = [
        combo for combo in itertools.product(*candidates)
        if sum(state * elements[element]
               for state, element in zip(combo, unknown)) == remaining
    ]
    if not solutions:
        raise QuantitiesError(
            "cannot assign oxidation states: no consistent assignment for "
            + ", ".join(unknown))
    if len(solutions) > 1:
        raise QuantitiesError(
            "cannot assign oxidation states: ambiguous assignment for "
            + ", ".join(unknown))
    for element, state in zip(unknown, solutions[0]):
        states[element] = state


def _build_oxidation(formula: Formula, elements: dict[str, int],
                     states: dict[str, int]) -> OxidationResult:
    by_element = [OxidationElement(element=element,
                                   oxidation_state=states[element])
                  for element, _ in _hill_order(elements)]
    atoms: list[Atom] = []
    _walk_atoms(formula, atoms)
    return OxidationResult(
        formula=text_renderer.render(formula),
        atoms=[OxidationAtom(index=index, element=atom.element,
                             oxidation_state=states[atom.element])
               for index, atom in enumerate(atoms)],
        by_element=by_element,
    )


def _walk_atoms(node, atoms: list[Atom]) -> None:
    if isinstance(node, (Formula, Molecule, Group)):
        for child in node.nodes:
            _walk_atoms(child, atoms)
    elif isinstance(node, Adduct):
        for child in node.components:
            _walk_atoms(child, atoms)
    elif isinstance(node, Atom):
        atoms.append(node)


def format_oxidation(result: OxidationResult) -> str:
    """Human line: `H_2SO_4: H +1, O -2, S +6`."""
    parts = [f"{row.element} "
             f"{'+' if row.oxidation_state > 0 else ''}{row.oxidation_state}"
             for row in result.by_element]
    return f"{result.formula}: {', '.join(parts)}"
