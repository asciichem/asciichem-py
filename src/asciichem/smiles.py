"""SMILES ingestion and emission - the Python mirror of
AsciiChem::Smiles. Supported: chirality `@`/`@@`, E/Z bond directions
`/` `\\`, reaction atom maps (`[C:1]` → `Atom.atom_map`), rings,
branches, and reaction SMILES (`reactants>agents>products`, #348).
SMARTS query features (wildcards `*`, `[#6]`, `[NX3]`, `!`, `&`, `|`,
`,`/`;`, `$`, `~` bond, unknown element symbols, lowercase query
letters like `[h]`) reject with an explicit ParseError containing
`SMARTS` — never silently mis-handled as SMILES. The writer is
deterministic (DFS tree, single-bond continuations, order-independent
token tie-breaks). Aromatic rings perceived from Kekule input are
written in the canonical lowercase form."""
from __future__ import annotations

import re

from .model import Atom, Bond, Formula, Molecule, ParseError
from .limits import check as check_limits
from .periodic_table import known as known_element
from .structure import Edge, build_graph, linearize
from .perception import aromatic_rings, hydrogen_valence_sum, implicit_hydrogens

ORGANIC = ("Cl", "Br", "B", "C", "N", "O", "P", "S", "F", "I")
AROMATIC_TWO = ("se", "as")
AROMATIC_ONE = "bcnops"
BOND_KINDS = {"-": "single", "=": "double", "#": "triple", "$": "quadruple",
              ":": "aromatic"}
LOWERABLE_AROMATIC = {"C", "N", "O", "S", "P", "B", "Se", "As"}
WRITER_ORGANIC = {"B", "C", "N", "O", "P", "S", "F", "Cl", "Br", "I"}
CONTINUATION_BONDS = {"single", "aromatic"}
HETERO_IMPLICIT_H = ("N", "O", "S", "P", "Se", "As")


class SmilesParser:
    def __init__(self, source: str):
        self.s = source
        self.pos = 0
        self.atoms: list[Atom] = []
        self.adjacency: list[dict[int, tuple[str, bool, str]]] = []
        self.edge_directions: dict[tuple[int, int], str] = {}
        self.open_rings: dict[str, int] = {}
        self.parent: int | None = None
        self.pending_kind: str | None = None
        self.pending_direction: str | None = None
        self.pending_shape: str | None = None
        # Each atom's heavy ligands in SMILES semantic order (previous
        # atom, ring digits in order, branches in order, continuation).
        # Ring openings record the slot they opened at; the closure
        # inserts the partner there.
        self.ligand_orders: dict[int, list[int]] = {}
        self.pending_ring_slots: dict[str, tuple[int, int]] = {}

    def parse(self) -> Formula:
        molecules = [self.component()]
        while self._eat("."):
            molecules.append(self.component())
        if self.pos != len(self.s):
            raise ParseError(
                f"unexpected character {self.s[self.pos]!r} at position "
                f"{self.pos} in {self.s!r}")
        return Formula(molecules)

    # -- component -----------------------------------------------------

    def component(self) -> Molecule:
        self.atoms = []
        self.adjacency = []
        self.edge_directions = {}
        self.open_rings = {}
        self.parent = None
        self.pending_kind = None
        self.pending_direction = None
        self.pending_shape = None
        self.ligand_orders = {}
        self.pending_ring_slots = {}

        self.chain()

        if self.open_rings:
            digits = ", ".join(sorted(self.open_rings))
            raise ParseError(
                f"unclosed ring bond digit(s): {digits} in {self.s!r}")

        # The chirality marks are defined over the SMILES semantic
        # ligand order; the model's bond list cannot carry a
        # per-centre order, so marked centres carry it explicitly
        # (Atom.ligand_order) and the stereo writers fold the
        # reordering parity against the bond order from it.
        for index, order in self.ligand_orders.items():
            atom = self.atoms[index]
            if atom.chirality:
                atom.ligand_order = order

        edges = [
            Edge(a, b, entry[0], self.edge_directions.get((min(a, b), max(a, b))), entry[2])
            for a, neighbors in enumerate(self.adjacency)
            for b, entry in neighbors.items()
            if b > a
        ]
        return Molecule(nodes=linearize(self.atoms, edges))

    def chain(self):
        self.atom_token()
        while not self._eoc():
            ch = self._peek()
            if ch == "(":
                self.branch(None)
            elif self._bond_start():
                kind, direction = self.bond_token()
                if self._peek() == "(":
                    self.branch(kind, direction)
                elif self._digit_start():
                    self.ringbond(kind, direction)
                else:
                    self.pending_kind = kind
                    self.pending_direction = direction
                    self.atom_token()
            elif self._digit_start():
                self.ringbond(None)
            else:
                self.pending_kind = None
                self.pending_direction = None
                self.atom_token()

    def branch(self, kind: str | None, direction: str | None = None):
        self._expect("(")
        if kind is None and self._bond_start():
            kind, direction = self.bond_token()
        saved_parent, saved_pending = self.parent, self.pending_kind
        saved_direction = self.pending_direction
        self.pending_kind = kind
        self.pending_direction = direction
        # The branch's FIRST edge is branch-shaped; the tree's inner
        # chain stays chain-shaped (the linearizer groups only the
        # branch edge's subtree).
        self.pending_shape = "branch"
        self.chain()
        self._expect(")")
        self.parent, self.pending_kind = saved_parent, saved_pending
        self.pending_direction = saved_direction
        self.pending_shape = None

    def ringbond(self, kind: str | None, direction: str | None = None):
        if direction:
            raise ParseError(
                "directional ring closures are not representable "
                "in the model's ring-closure form")
        parent = self.parent
        if parent is None:
            raise ParseError(
                "ring bond digit without a preceding atom")
        digit = self.ring_digit()
        opener = self.open_rings.pop(digit, None)
        if opener is not None:
            if kind and kind != self._default_kind(opener, parent):
                raise ParseError(
                    f"bonded ring closures ({kind}) are not representable "
                    "in the model's ring-closure form")
            self._add_edge(opener, parent, kind, shape="ring")
            # The closing digit sits in its own token (append); the
            # opening digit sat in the opener's - insert the partner
            # at the recorded slot.
            self.ligand_orders.setdefault(parent, []).append(opener)
            opened = self.pending_ring_slots.pop(digit, None)
            if opened is not None:
                open_atom, slot = opened
                order = self.ligand_orders.setdefault(open_atom, [])
                order.insert(min(slot, len(order)), parent)
        else:
            self.open_rings[digit] = parent
            slot = len(self.ligand_orders.setdefault(parent, []))
            self.pending_ring_slots[digit] = (parent, slot)

    def atom_token(self):
        atom = self.read_atom()
        index = len(self.atoms)
        self.atoms.append(atom)
        self.adjacency.append({})
        if self.parent is not None:
            self._add_edge(self.parent, index, self.pending_kind,
                           shape=self.pending_shape or "chain")
            if self.pending_direction:
                self.edge_directions[(min(self.parent, index), max(self.parent, index))] = self.pending_direction
            self.ligand_orders.setdefault(index, []).append(self.parent)
            self.ligand_orders.setdefault(self.parent, []).append(index)
        self.parent = index
        self.pending_kind = None
        self.pending_direction = None
        self.pending_shape = None

    def _add_edge(self, a: int, b: int, explicit: str | None,
                  direction: str | None = None,
                  shape: str = "chain"):
        kind = explicit or self._default_kind(a, b)
        self.adjacency[a][b] = (kind, False, shape)
        self.adjacency[b][a] = (kind, False, shape)

    def _default_kind(self, a: int, b: int) -> str:
        both = self.atoms[a].aromatic and self.atoms[b].aromatic
        return "aromatic" if both else "single"

    # -- tokens ----------------------------------------------------------

    def read_atom(self) -> Atom:
        if self._peek() == "[":
            return self.bracket_atom()
        if self._peek() == "*":
            raise ParseError(
                f"SMARTS query feature '*' (wildcard atom) is not supported "
                f"at position {self.pos} in {self.s!r}")
        two = self.s[self.pos:self.pos + 2]
        for symbol in ORGANIC:
            if two.startswith(symbol):
                self.pos += len(symbol)
                return Atom(element=symbol)
        for symbol in AROMATIC_TWO:
            if two.startswith(symbol):
                self.pos += 2
                return Atom(element=_capitalize(symbol), aromatic=True)
        peeked = self._peek()
        if peeked is not None and peeked in AROMATIC_ONE:
            symbol = self._peek()
            self.pos += 1
            return Atom(element=_capitalize(symbol), aromatic=True)
        raise ParseError(
            f"unexpected character {self._peek()!r} at position {self.pos} "
            f"in {self.s!r}")

    def bracket_atom(self) -> Atom:
        self._expect("[")
        isotope = self._digits()
        symbol = self.bracket_symbol()
        chirality = self.read_chirality()
        hydrogens = self.hcount()
        charge = self.bracket_charge()
        atom_map = self.read_atom_map()
        if self._peek() != "]":
            raise ParseError(
                f"SMARTS query feature {self._peek()!r} in bracket atom is "
                f"not supported at position {self.pos} in {self.s!r}")
        self._expect("]")
        return Atom(element=_capitalize(symbol), isotope=isotope,
                    charge=charge, chirality=chirality,
                    aromatic=True if re.match(r"[a-z]", symbol) else None,
                    hydrogens=hydrogens, atom_map=atom_map)

    def bracket_symbol(self) -> str:
        two = self.s[self.pos:self.pos + 2]
        if two in AROMATIC_TWO:
            self.pos += 2
            return two
        current = self._peek()
        if current is not None and current in AROMATIC_ONE:
            self.pos += 1
            return current
        if current is not None and current.isupper():
            symbol = current
            if self.pos + 1 < len(self.s) and self.s[self.pos + 1].islower():
                symbol += self.s[self.pos + 1]
            if not known_element(symbol):
                raise ParseError(
                    f"SMARTS query feature or unknown element {symbol!r} in "
                    f"bracket atom is not supported at position {self.pos} "
                    f"in {self.s!r}")
            self.pos += len(symbol)
            return symbol
        if current is not None and current in "#*!&|~;,$":
            raise ParseError(
                f"SMARTS query feature {current!r} in bracket atom is not "
                f"supported at position {self.pos} in {self.s!r}")
        if current is not None and re.match(r"[a-z]", current):
            raise ParseError(
                f"SMARTS query feature {current!r} in bracket atom is not "
                f"supported at position {self.pos} in {self.s!r}")
        raise ParseError(
            f"expected an element symbol at position {self.pos} in {self.s!r}")

    # `@' (TH1) / `@@' (TH2): SMILES ordered-neighbour tetrahedral
    # parity, stored verbatim on the atom.
    def read_chirality(self):
        if self._peek() != "@":
            return None
        if self.s[self.pos:self.pos + 2] == "@@":
            self.pos += 2
            return "TH2"
        self.pos += 1
        return "TH1"

    def hcount(self):
        if self._peek() != "H":
            return None
        self.pos += 1
        count = self._digits()
        return int(count) if count else 1

    def bracket_charge(self):
        sign = self._peek()
        if sign is None or sign not in "+-":
            return None
        self.pos += 1
        second = self._peek() or ""
        if second == sign:
            self.pos += 1
            count = 2
        elif second.isdigit():
            count = int(self._digits())
        else:
            count = None
        return f"{count}{sign}" if count and count > 0 else sign

    # `:n` — the reaction atom-map number (the SMILES atom class),
    # carried on the model's Atom.atom_map and spelled `@map(n)` in
    # the canonical AsciiChem text (#348).
    def read_atom_map(self):
        if self._peek() != ":":
            return None
        self.pos += 1
        atom_map = self._digits()
        if not atom_map:
            raise ParseError(
                f"expected an atom-map number after ':' at position "
                f"{self.pos} in {self.s!r}")
        return atom_map

    # Returns (kind, direction): `/' and `\\' are DIRECTIONAL SINGLE
    # bonds (SMILES E/Z stereo).
    def bond_token(self):
        ch = self._peek()
        if ch in "/\\":
            self.pos += 1
            return ("single", "up" if ch == "/" else "down")
        kind = BOND_KINDS.get(ch)
        if not kind:
            if ch == "~":
                raise ParseError(
                    f"SMARTS query feature '~' (any bond) is not supported "
                    f"at position {self.pos} in {self.s!r}")
            raise ParseError(
                f"expected a bond or atom at position {self.pos} in {self.s!r}")
        self.pos += 1
        return (kind, None)

    def ring_digit(self) -> str:
        if self._peek() == "%":
            self.pos += 1
            digit = self.s[self.pos:self.pos + 2]
            if not re.fullmatch(r"\d\d", digit):
                raise ParseError("malformed %nn ring closure")
            self.pos += 2
            return digit
        d = self._peek()
        if not (d and d.isdigit()):
            raise ParseError(f"expected ring digit at position {self.pos}")
        self.pos += 1
        return d

    # -- helpers -----------------------------------------------------------

    def _peek(self):
        return self.s[self.pos] if self.pos < len(self.s) else None

    def _digits(self):
        m = re.match(r"\d+", self.s[self.pos:])
        if not m:
            return None
        self.pos += m.end()
        return m.group()

    def _bond_start(self) -> bool:
        ch = self._peek()
        return ch is not None and ch in "-=#$:/\\~"

    def _digit_start(self) -> bool:
        ch = self._peek()
        return ch is not None and (ch.isdigit() or ch == "%")

    def _eoc(self) -> bool:
        ch = self._peek()
        return ch is None or ch in ".)"

    def _eat(self, token: str) -> bool:
        if self.s.startswith(token, self.pos):
            self.pos += len(token)
            return True
        return False

    def _expect(self, token: str):
        if not self._eat(token):
            raise ParseError(
                f"expected {token!r} at position {self.pos} in {self.s!r}")


def _capitalize(s: str) -> str:
    return s[0].upper() + s[1:]


def parse_smiles(smiles: str) -> Formula:
    check_limits(smiles, nesting=False)
    return SmilesParser(smiles).parse()


def parse_smarts(source: str) -> Formula:
    """Parses the SMILES-compatible SMARTS subset. Every SMILES form
    parses identically; a SMARTS query feature raises ParseError
    naming the feature (the v1 decision: reject explicitly, never
    treat a query atom as a SMILES atom)."""
    check_limits(source, nesting=False)
    return SmilesParser(source).parse()


# -- deterministic writer ---------------------------------------------------

BOND_TOKENS = {"single": "-", "double": "=", "triple": "#",
               "quadruple": "$", "aromatic": ":"}


def write_smiles(node) -> str:
    if isinstance(node, Formula):
        return ".".join(_write_molecule(m) for m in node.nodes
                        if isinstance(m, Molecule))
    return _write_molecule(node)


def _write_molecule(molecule: Molecule) -> str:
    atoms, edges = build_graph(molecule)
    if not edges and len(atoms) > 1:
        raise ParseError("molecule has no bonds - a formula is not a structure")

    adjacency: list[dict[int, str]] = [{} for _ in atoms]
    for edge in edges:
        adjacency[edge.from_][edge.to] = edge.kind
        adjacency[edge.to][edge.from_] = edge.kind
    # The canonicalizer consumes the perception pass: atoms in
    # perceived aromatic rings are written lowercase and the ring
    # bonds between them carry no bond symbol, so Kekule benzene
    # canonicalizes to `c1ccccc1`.
    perceived_aromatic: set[int] = set()
    perceived_ring_edges: set[tuple[int, int]] = set()
    perceived_hydrogens: dict[int, int | None] = {}
    for ring in aromatic_rings(atoms, edges):
        perceived_aromatic.update(ring)
        for atom in ring:
            # Only rings perceived from Kekule bond orders get an
            # inferred count; source-aromatic atoms already state
            # hydrogens the way SMILES does ([nH]), and aromatic 1.5
            # bond orders do not map onto heteroatom valences.
            if atoms[atom].aromatic is not True:
                perceived_hydrogens[atom] = implicit_hydrogens(
                    atoms[atom], hydrogen_valence_sum(atom, edges, ring, atoms))
        for i, atom in enumerate(ring):
            other = ring[(i + 1) % len(ring)]
            perceived_ring_edges.add((min(atom, other), max(atom, other)))
    return _DeterministicWriter(
        atoms, adjacency, perceived_aromatic, perceived_ring_edges,
        perceived_hydrogens).write()


class _DeterministicWriter:
    def __init__(self, atoms, adjacency, perceived_aromatic=None,
                 perceived_ring_edges=None, perceived_hydrogens=None):
        self.atoms = atoms
        self.adjacency = adjacency
        self.perceived_aromatic = perceived_aromatic or set()
        self.perceived_ring_edges = perceived_ring_edges or set()
        self.perceived_hydrogens = perceived_hydrogens or {}
        self.visited: set[int] = set()
        self.digits: list[list[str]] = [[] for _ in atoms]
        self.digit_by_edge: dict[tuple[int, int], str] = {}
        self.next_digit = 1
        self.tree_children: list[list[int]] = [[] for _ in atoms]
        self.closures: list[list[int]] = [[] for _ in atoms]
        self.tree_size: list[int] = [1] * len(atoms)

    def write(self) -> str:
        if not self.atoms:
            return ""
        self._build_tree(0, None)
        self._compute_tree_size(0)
        return "".join(self._emit(0, None, None))

    def _build_tree(self, index: int, parent):
        self.visited.add(index)
        for nb in sorted(self.adjacency[index]):
            if nb != parent and nb in self.visited:
                self.closures[index].append(nb)
            elif nb not in self.visited:
                self.tree_children[index].append(nb)
                self._build_tree(nb, index)

    def _compute_tree_size(self, index: int):
        size = 1
        for child in self.tree_children[index]:
            self._compute_tree_size(child)
            size += self.tree_size[child]
        self.tree_size[index] = size

    def _emit(self, index, parent, incoming_kind):
        out = []
        if parent is not None:
            out.append(("literal", self._bond_token(incoming_kind, parent, index)))
        out.append(("atom", index))
        # Ring digits attach to per-atom lists (both endpoints); no
        # literal units - they would render twice.
        for nb in self.closures[index]:
            self._ring_digit_for(index, nb)

        children = self.tree_children[index]
        if not children:
            return self._render(out)
        ordered = sorted(children,
                         key=lambda c: self._continuation_rank(index, c))
        continuation, branches = ordered[0], ordered[1:]
        rendered = self._render(out)
        for child in branches:
            rendered += "(" + self._render(self._emit(
                child, index, self.adjacency[index][child])) + ")"
        return rendered + self._render(
            self._emit(continuation, index, self.adjacency[index][continuation]))

    def _render(self, parts) -> str:
        out = ""
        for part in parts:
            if isinstance(part, str):
                out += part
            else:
                kind, value = part
                if kind == "atom":
                    out += self._atom_token(value) + "".join(self.digits[value])
                else:
                    out += value
        return out

    def _continuation_rank(self, index: int, child: int):
        # A closure-bearing child continues the chain (ring-closure
        # digits belong at the end of a traversal, and the written
        # atom order then matches the model's), then single/aromatic
        # bonds, then larger subtrees, then the order-independent
        # atom token (#103).
        kind = self.adjacency[index][child]
        return (0 if self.closures[child] else 1,
                0 if kind in CONTINUATION_BONDS else 1,
                -self.tree_size[child], self._atom_token(child))

    def _ring_digit_for(self, a: int, b: int) -> str:
        key = (min(a, b), max(a, b))
        digit = self.digit_by_edge.get(key)
        if digit:
            return digit
        if self.next_digit > 9:
            raise ParseError("too many ring closures for SMILES output")
        digit = str(self.next_digit)
        self.next_digit += 1
        self.digit_by_edge[key] = digit
        self.digits[key[0]].append(digit)
        self.digits[key[1]].append(digit)
        return digit

    def _bond_token(self, kind, from_, to):
        token = BOND_TOKENS.get(kind)
        if not token:
            raise ParseError(f"{kind} bonds have no SMILES form (v1 subset)")
        # A bond inside a perceived aromatic ring is implied by the
        # lowercase atoms: writing `=`/`-` there would state Kekule
        # alternation the canonical form does not carry.
        ring_key = (min(from_, to), max(from_, to))
        if (ring_key in self.perceived_ring_edges
                and self._aromatic(from_) and self._aromatic(to)):
            return ""
        if kind not in ("single", "aromatic"):
            return token
        if kind == "single":
            return token if self._aromatic(from_) and self._aromatic(to) else ""
        return "" if self._aromatic(from_) and self._aromatic(to) else token

    def _atom_token(self, index: int) -> str:
        atom = self.atoms[index]
        aromatic = self._aromatic(index)
        lowercase = aromatic and atom.element in LOWERABLE_AROMATIC
        hyd = (atom.hydrogens if atom.hydrogens is not None
               else self.perceived_hydrogens.get(index))
        # Bare `n`/`o`/`s` imply no hydrogen: a perceived pyrrole N
        # must be written [nH].
        hetero_needs_h = (aromatic and lowercase and hyd is not None
                          and hyd > 0 and atom.element in HETERO_IMPLICIT_H)
        needs_bracket = (atom.charge is not None or atom.isotope is not None
                         or atom.hydrogens is not None or hetero_needs_h
                         or atom.atom_map is not None
                         or (atom.element not in WRITER_ORGANIC and not lowercase)
                         or (aromatic and not lowercase))
        if not needs_bracket:
            return atom.element.lower() if lowercase else atom.element
        symbol = atom.element.lower() if lowercase else atom.element
        token = "["
        if atom.isotope is not None:
            token += atom.isotope
        token += symbol
        if atom.hydrogens is not None or hetero_needs_h:
            token += "H" + (str(hyd) if hyd != 1 else "")
        if atom.charge is not None:
            token += _charge_suffix(atom.charge)
        if atom.atom_map is not None:
            token += f":{atom.atom_map}"
        return token + "]"

    def _aromatic(self, index: int) -> bool:
        return (self.atoms[index].aromatic is True
                or index in self.perceived_aromatic)


def _charge_suffix(charge: str) -> str:
    m = re.match(r"\d+", charge)
    count = int(m.group()) if m else 1
    sign = charge[-1]
    return f"{sign}{count}" if count > 1 else sign
