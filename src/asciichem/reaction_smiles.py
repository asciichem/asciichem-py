"""Reaction SMILES ingestion and emission - the Python mirror of
AsciiChem::Smiles::ReactionParser / ReactionWriter (#348).

Reaction SMILES is `reactants>agents>products`: each side is an
ordinary SMILES (dot-disconnected components become separate
species). The agents section maps to the reaction's above-arrow
condition text as the canonical AsciiChem spelling of the agent
molecules joined by the adduct connective ` . `, so `CCO>O>C=O`
gives an above condition `O` that round-trips through the model.
"""
from __future__ import annotations

from .limits import check as check_limits
from .model import (Adduct, Formula, Molecule, ParseError, Reaction,
                    ReactionConditions)
from .smiles import parse_smiles, write_smiles
from .text import render


def parse_reaction_smiles(source: str) -> Reaction:
    """Parses a reaction SMILES (`reactants>agents>products`) into a
    forward Reaction. Agents land in the reaction's above-arrow
    condition text as the canonical AsciiChem spelling of the agent
    molecules joined by ` . ` (the adduct connective)."""
    check_limits(source, nesting=False)
    parts = source.split(">")
    if len(parts) != 3:
        raise ParseError(
            f"reaction SMILES needs two '>' separators "
            f"(reactants>agents>products): {source!r}")
    reactants = _side(parts[0], "reactant")
    agents = _side(parts[1], "agent")
    products = _side(parts[2], "product")
    if not reactants or not products:
        raise ParseError(
            f"reaction SMILES needs at least one reactant and one product: "
            f"{source!r}")
    conditions = None
    if agents:
        conditions = ReactionConditions(
            above=" . ".join(render(molecule) for molecule in agents))
    return Reaction(reactants, products, arrow="forward",
                    conditions=conditions)


def _side(segment: str, label: str) -> list[Molecule]:
    text = segment.strip()
    if not text:
        return []
    formula = parse_smiles(text)
    molecules: list[Molecule] = []
    for node in formula.nodes:
        if not isinstance(node, Molecule):
            raise ParseError(
                f"reaction SMILES {label} {text!r} did not parse to a "
                "molecule")
        molecules.append(node)
    return molecules


def write_reaction_smiles(node) -> str:
    """Emits reaction SMILES for a forward Reaction (or a Formula
    holding one). The above-arrow condition is read back as molecules
    (the agent molecules); below-arrow conditions, non-forward arrows,
    stoichiometric coefficients, and phase or state marks have no
    reaction SMILES form and raise."""
    reaction = node
    if isinstance(node, Formula):
        if len(node.nodes) != 1:
            raise ParseError("formula is not a single reaction")
        reaction = node.nodes[0]
    if not isinstance(reaction, Reaction):
        raise ParseError(
            f"{type(reaction).__name__} has no reaction SMILES form")
    return _ReactionWriter(reaction).write()


class _ReactionWriter:
    def __init__(self, reaction: Reaction):
        self.reaction = reaction

    def write(self) -> str:
        reaction = self.reaction
        if reaction.arrow != "forward":
            raise ParseError(
                f"{reaction.arrow} arrows have no reaction SMILES form "
                "(forward only)")
        conditions = reaction.conditions
        below = conditions.below if conditions is not None else None
        if below is not None and below.strip():
            raise ParseError(
                "conditions below the arrow have no reaction SMILES form")
        above = conditions.above if conditions is not None else None
        agents = self._agent_smiles(above)
        return (f"{self._side(reaction.reactants, 'reactant')}>"
                f"{agents}>"
                f"{self._side(reaction.products, 'product')}")

    def _side(self, terms, label: str) -> str:
        return ".".join(self._term_smiles(term, label) for term in terms)

    def _term_smiles(self, term, label: str) -> str:
        if not isinstance(term, Molecule):
            raise ParseError(
                f"{type(term).__name__} has no reaction SMILES form as a "
                f"{label} (molecules only)")
        if term.stoichiometric_coefficient() != 1:
            raise ParseError(
                f"stoichiometric coefficient {term.coefficient} has no "
                "reaction SMILES form")
        if term.state or term.phase or term.stereo or term.coefficient:
            raise ParseError(
                f"{label} {render(term)!r} carries a coefficient, stereo, "
                "phase, or state mark with no reaction SMILES form")
        return write_smiles(term)

    def _agent_smiles(self, above) -> str:
        text = (above or "").strip()
        if not text:
            return ""
        formula = self._parse_condition(text)
        molecules: list[Molecule] = []
        for node in formula.nodes:
            molecules.extend(self._condition_molecules(node, text))
        if not molecules:
            raise ParseError(f"agent condition {text!r} names no molecule")
        return ".".join(self._term_smiles(molecule, "agent")
                        for molecule in molecules)

    def _parse_condition(self, text: str) -> Formula:
        from .engine import parse_text
        try:
            return parse_text(text)
        except ParseError as exc:
            raise ParseError(
                f"agent condition {text!r} has no reaction SMILES form "
                f"({exc})") from None

    def _condition_molecules(self, node, text: str) -> list[Molecule]:
        if isinstance(node, Molecule):
            return [node]
        if isinstance(node, Adduct):
            molecules: list[Molecule] = []
            for component in node.components:
                molecules.extend(self._condition_molecules(component, text))
            return molecules
        raise ParseError(
            f"agent condition {text!r} contains {type(node).__name__}, "
            "which has no reaction SMILES form")
