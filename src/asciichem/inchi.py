"""Local identity derivation (TODO.v2 10; TODO.impl 48).

The InChI algorithm is never reimplemented: engines wrap an InChI
implementation — RDKit's (which uses the IUPAC library underneath)
via the `asciichem[inchi]` extra, or the native Rust chemomer engine
via the `asciichem[rinchi]` extra. Engines are opt-in: without one,
derivation raises EngineMissingError with guidance; no silent
fallback.

    from asciichem.inchi import RdkitEngine, set_engine
    set_engine(RdkitEngine())           # or ChemomerEngine()
    identity_for(molecule)              # Identity(inchi=..., inchikey=...)
    identity_of_molfile_for(molfile)    # the molfile leg: a written molfile
"""
from __future__ import annotations

import hashlib
from typing import Optional

from .model import (AsciiChemError, Molecule, NucleicAcid, Peptide,
                    Polymer)

INSTALL_GUIDE = ("install an InChI engine extra — pip install "
                 "'asciichem[inchi]' (RDKit) or 'asciichem[rinchi]' "
                 "(chemomer, precompiled wheels) — and register it via "
                 "asciichem.inchi.set_engine(RdkitEngine()) or "
                 "set_engine(ChemomerEngine())")


class EngineMissingError(AsciiChemError):
    pass


# Node kinds with no InChI form (asciichem-ruby#353): a polymer
# (unspecified degree of polymerization, block copolymers) has no
# InChI layer; peptides and nucleic acids derive identity from the
# sequence digest, not a forged InChI. Rejection is by explicit
# error, never a silent nil or a fabricated string.
NOT_INCHI_ABLE = {
    Polymer: "polymer",
    Peptide: "peptide",
    NucleicAcid: "nucleic-acid",
}


def not_inchi_able_kind(node):
    """The documented kind name when the node has no InChI form
    ("polymer", "peptide", "nucleic-acid"), else None."""
    return NOT_INCHI_ABLE.get(type(node))


def reject_not_inchi_able(node) -> None:
    """Raises the `not InChI-able: <kind>` error for nodes that have
    no InChI form; a no-op for InChI-able nodes."""
    kind = not_inchi_able_kind(node)
    if kind:
        raise AsciiChemError(f"not InChI-able: {kind}")


class Identity:
    """Derived identity of a structure: the standard InChI string and
    its InChIKey. Biologic nodes (polymer, peptide, nucleic-acid)
    carry a sequence-level identity instead (asciichem-ruby#373): the
    SHA-256 of the canonical text (`sequence_sha256`) and, where the
    HELM exchange edge can express the node, the canonical HELM
    string (`helm`). With expansion opted in, the expanded structure's
    InChI/InChIKey are also populated."""

    def __init__(self, inchi: Optional[str] = None,
                 inchikey: Optional[str] = None,
                 sequence_sha256: Optional[str] = None,
                 helm: Optional[str] = None):
        self.inchi = inchi
        self.inchikey = inchikey
        self.sequence_sha256 = sequence_sha256
        self.helm = helm

    def __eq__(self, other):
        return (isinstance(other, Identity) and
                self.inchi == other.inchi and self.inchikey == other.inchikey and
                self.sequence_sha256 == other.sequence_sha256 and
                self.helm == other.helm)

    def __repr__(self):
        return (f"Identity(inchi={self.inchi!r}, inchikey={self.inchikey!r}, "
                f"sequence_sha256={self.sequence_sha256!r}, helm={self.helm!r})")


_engine = None


def set_engine(engine) -> None:
    global _engine
    _engine = engine


def get_engine():
    return _engine


def identity_for(node, engine=None, expand: bool = False) -> Identity:
    """Derives the identity of one structure. Molecules derive
    InChI/InChIKey through the configured engine (falling back to the
    engine passed in; raises EngineMissingError when neither exists).
    Biologic nodes return a sequence-level identity: the SHA-256 of the
    canonical text (`sequence_sha256`) plus `helm` for peptides and
    nucleic acids. With `expand=True`, the node is first expanded to a
    discrete molecule (biologic_expansion) and its InChI/InChIKey are
    added to the identity."""
    kind = not_inchi_able_kind(node)
    if kind:
        return biologic_identity(node, engine=engine, expand=expand)

    chosen = engine if engine is not None else _engine
    if chosen is None:
        raise EngineMissingError(f"no InChI engine configured - {INSTALL_GUIDE}")
    return chosen.identity(node)


def biologic_identity(node, engine=None, expand: bool = False) -> Identity:
    """The sequence-level identity of a biologic node (polymer,
    peptide, or nucleic-acid): `sequence_sha256` is the SHA-256 of the
    node's canonical Text form, and `helm` is the canonical HELM for
    peptides and nucleic acids (None for a polymer). Works without an
    InChI engine; with `expand=True` the node is expanded to a
    discrete molecule and InChI/InChIKey are derived through the
    engine."""
    from .text import render
    canonical = render(node)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    helm_text: Optional[str] = None
    if isinstance(node, (Peptide, NucleicAcid)):
        from .helm import write as write_helm
        helm_text = write_helm(node)
    if not expand:
        return Identity(sequence_sha256=digest, helm=helm_text)

    from .biologic_expansion import expand as expand_biologic
    molecule = expand_biologic(node)
    derived = identity_for(molecule, engine=engine)
    return Identity(inchi=derived.inchi, inchikey=derived.inchikey,
                    sequence_sha256=digest, helm=helm_text)


def identity_of_molfile_for(molfile: str, engine=None) -> Identity:
    """The identity of a WRITTEN molfile - the molfile leg of the pipe.

    The conformance truth gate reads a runtime's own written bytes
    through this (asciichem-tests#54): a writer's stereo hand lives or
    dies on what the engine reads back, never on the bytes alone."""
    chosen = engine if engine is not None else _engine
    if chosen is None:
        raise EngineMissingError(f"no InChI engine configured - {INSTALL_GUIDE}")
    return chosen.identity_of_molfile(molfile)


class RdkitEngine:
    """Engine over RDKit's InChI support (asciichem[inchi] extra).
    Pipe: molecule -> molfile -> rdkit -> standard InChI/InChIKey."""

    def identity(self, molecule: Molecule) -> Identity:
        reject_not_inchi_able(molecule)
        from .molfile import write_molfile

        return self.identity_of_molfile(write_molfile(molecule))

    def identity_of_molfile(self, molfile: str) -> Identity:
        try:
            from rdkit import Chem
        except ImportError as e:
            raise EngineMissingError(f"rdkit is not installed - {INSTALL_GUIDE}") from e

        mol = Chem.MolFromMolBlock(self._rdkit_dialect(molfile), sanitize=True, removeHs=False)
        if mol is None:
            raise AsciiChemError("rdkit could not parse the molfile")
        inchi = Chem.MolToInchi(mol)
        inchikey = Chem.MolToInchiKey(mol)
        return Identity(inchi=inchi, inchikey=inchikey or None)

    @staticmethod
    def _rdkit_dialect(molblock: str) -> str:
        """Zero the atom-line parity and H-count columns. RDKit's
        molblock reader mishandles a non-zero H-count (the atom loses
        the implicit hydrogens its valence owes, and tetrahedral
        stereo with it); both columns are oracle-ignored for 2D input
        — the wedge code carries the layer — and stated hydrogens ride
        the valence derivation or the explicit carrier atoms, so the
        columns are the writer's dialect, not the engine's."""
        out = []
        for line in molblock.split("\n"):
            if len(line) >= 45 and line[31:34].strip() in (
                "H", "B", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I",
            ):
                line = line[:39] + "  0  0" + line[45:]
            out.append(line)
        return "\n".join(out)


class ChemomerEngine:
    """Engine over the chemomer package (the precompiled native Rust
    InChI engine, pip install 'asciichem[rinchi]').
    Pipe: molecule -> molfile -> chemomer -> standard InChI/InChIKey."""

    def identity(self, molecule: Molecule) -> Identity:
        reject_not_inchi_able(molecule)
        from .molfile import write_molfile

        return self.identity_of_molfile(write_molfile(molecule))

    def identity_of_molfile(self, molfile: str) -> Identity:
        try:
            import chemomer
        except ImportError as e:
            raise EngineMissingError(f"chemomer is not installed - {INSTALL_GUIDE}") from e

        inchi, inchikey = chemomer.from_molfile(molfile)
        return Identity(inchi=inchi, inchikey=inchikey or None)
