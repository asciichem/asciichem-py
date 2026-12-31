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
    def __init__(self, inchi: str, inchikey: Optional[str] = None):
        self.inchi = inchi
        self.inchikey = inchikey

    def __eq__(self, other):
        return (isinstance(other, Identity) and
                self.inchi == other.inchi and self.inchikey == other.inchikey)

    def __repr__(self):
        return f"Identity(inchi={self.inchi!r}, inchikey={self.inchikey!r})"


_engine = None


def set_engine(engine) -> None:
    global _engine
    _engine = engine


def get_engine():
    return _engine


def identity_for(molecule: Molecule, engine=None) -> Identity:
    reject_not_inchi_able(molecule)
    chosen = engine if engine is not None else _engine
    if chosen is None:
        raise EngineMissingError(f"no InChI engine configured - {INSTALL_GUIDE}")
    return chosen.identity(molecule)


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
