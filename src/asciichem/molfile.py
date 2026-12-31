"""Molfile (CTfile V2000) parser + writer - the Python mirror of
AsciiChem::Molfile: coordinates preserved (x2/y2/z2), charges via
M  CHG, isotopes via M  ISO, bond type 4 is aromatic and marks its
atoms, stereo codes 1/6 become wedge/hash."""
from __future__ import annotations

import math

from .model import Atom, Bond, Molecule, ParseError
from .limits import check as check_limits
from .structure import Edge, build_graph, linearize
from .svg import _synthesize_stereo_wedges, _synthesize_stereo_wedges_mirrored

_BOND_KINDS = {1: "single", 2: "double", 3: "triple", 4: "aromatic"}
_BOND_TYPES = {"single": 1, "double": 2, "triple": 3, "aromatic": 4,
               "wedge": 1, "hash": 1}
_BOND_STEREO = {"wedge": 1, "hash": 6}


def parse_molfile(text: str) -> Molecule:
    check_limits(text, nesting=False)
    lines = text.replace("\r\n", "\n").split("\n")
    if len(lines) < 5:
        raise ParseError("molfile too short")

    def field(line_index, start, length):
        return lines[line_index][start:start + length].strip() if line_index < len(lines) else ""

    atom_field, bond_field = field(3, 0, 3), field(3, 3, 3)
    if not (atom_field.isdigit() and bond_field.isdigit()):
        raise ParseError(f"malformed counts line: {lines[3]!r}")
    atom_count, bond_count = int(atom_field), int(bond_field)

    atoms: list[Atom] = []
    for i in range(1, atom_count + 1):
        line = lines[3 + i] if 3 + i < len(lines) else None
        if line is None:
            raise ParseError(f"truncated atom block (expected {atom_count} atoms)")
        element = line[31:34].strip()
        if not element:
            raise ParseError(f"atom {i} has no element symbol")
        atoms.append(Atom(element=element,
                          x2=float(line[0:10]), y2=float(line[10:20]),
                          z2=float(line[20:30])))

    bonds = []
    for i in range(1, bond_count + 1):
        line = lines[3 + atom_count + i] if 3 + atom_count + i < len(lines) else None
        if line is None:
            raise ParseError(f"truncated bond block (expected {bond_count} bonds)")
        a, b = int(line[0:3]) - 1, int(line[3:6]) - 1
        bond_type, stereo = int(line[6:9]), int(line[9:12])
        if not (0 <= a < atom_count and 0 <= b < atom_count):
            raise ParseError(f"bond {i} has out-of-range atom indexes")
        if stereo == 1:
            kind = "wedge"
        elif stereo == 6:
            kind = "hash"
        elif bond_type in _BOND_KINDS:
            kind = _BOND_KINDS[bond_type]
        else:
            raise ParseError(f"unsupported molfile bond type {bond_type}")
        bonds.append((a, b, kind))

    _apply_properties(lines, atoms)

    # V2000 carries aromaticity on bonds; the model carries it on
    # atoms and bonds, so atoms touching an aromatic bond are marked.
    for a, b, kind in bonds:
        if kind == "aromatic":
            atoms[a].aromatic = True
            atoms[b].aromatic = True

    edges = [Edge(min(a, b), max(a, b), kind) for a, b, kind in bonds]
    return Molecule(nodes=linearize(atoms, edges))


def _apply_properties(lines, atoms):
    for line in lines:
        if line.startswith("M  CHG") or line.startswith("M  ISO"):
            is_charge = line.startswith("M  CHG")
            parts = line[6:].split()
            for i in range(1, len(parts) - 1, 2):
                index, value = int(parts[i]) - 1, int(parts[i + 1])
                if is_charge:
                    sign = "-" if value < 0 else "+"
                    magnitude = abs(value)
                    atoms[index].charge = (sign if magnitude == 1
                                           else f"{magnitude}{sign}")
                else:
                    atoms[index].isotope = str(value)


def write_molfile(molecule: Molecule, name: str = "") -> str:
    model_atoms, model_edges = build_graph(molecule)
    if not model_edges and len(model_atoms) > 1:
        raise ParseError("molecule has no bonds - a formula is not a structure")

    # The deterministic layout backs authored coordinates: achiral
    # identities are coordinate-blind, but a chiral model's wedge only
    # reads as stereo against non-degenerate drawn positions, so the
    # emission lays the graph out (the same shape the recording
    # pipeline writes).
    from .layout import place_graph, walk_molecule

    positions = place_graph(walk_molecule(molecule))

    # Aromatic carriers lose their bracket H in the identity pipe: the
    # V2000 H-count column is oracle-ignored (the release engine never
    # reads it) and the valence derivation does not hand aromatic atoms
    # their H - a pyrrole's [nH] reads one hydrogen short (the Ruby
    # transport loss, asciichem-ruby#181). The explicit H atom is the
    # transport that survives, the same posture as [2H]. Non-aromatic
    # carriers are untouched: their H derive by valence everywhere, and
    # the recorded corpus molfiles pin their bytes.
    atoms = list(model_atoms)
    edges = list(model_edges)
    h_carriers: dict[int, tuple[int, int]] = {}
    base_atoms = len(model_atoms)
    for index, atom in enumerate(model_atoms):
        if not atom.aromatic or not atom.hydrogens:
            continue
        for nth in range(atom.hydrogens):
            target = len(atoms)
            h_carriers[target] = (index, nth)
            atoms.append(Atom(element="H"))
            edges.append(Edge(from_=index, to=target, kind="single"))

    lines = [name, "  AsciiChem", "",
             f"{len(atoms):3d}{len(edges):3d}  0  0  0  0  0  0  0  0999 V2000"]

    coords: list[tuple[float, float]] = []
    for index, atom in enumerate(atoms):
        carrier = h_carriers.get(index)
        if carrier is not None:
            source = model_atoms[carrier[0]]
            x = (source.x2 or 0.0) + 0.75
            y = (source.y2 or 0.0) + 0.75 * carrier[1]
        else:
            placed = positions[index] if index < len(positions) else None
            # Authored coordinates win, including an exact 0.0 (a
            # truthiness check would discard it and shift the atom to
            # the layout position - the SDF round-trip caught this).
            x = (atom.x2 if atom.x2 is not None
                 else (placed.x if placed else 0.0))
            y = (atom.y2 if atom.y2 is not None
                 else (placed.y if placed else 0.0))
        coords.append((x, y))

    # One wedge per chiral atom, on its first bond, oriented
    # centre -> neighbour: TH1 rises (stereo 1), TH2 falls (6). The
    # V2000 atom-parity field is oracle-ignored for 2D input - the
    # wedge is what carries the tetrahedral layer.
    # Directional bonds draw the E/Z layer: a direction rides a single
    # bond adjacent to a double bond, and the substituent's SIDE of that
    # double bond is the drawn information. The layout's arbitrary
    # placement carries no side semantics (the zigzag draws chains
    # near-collinear), so each directional substituent is placed
    # perpendicular to the double-bond axis, anchored at its bond
    # partner, with the side read against the STRING-ORDERED axis (a to
    # b) - the chemomer lift's invariant, so ``C/C=C/C`` draws trans
    # and ``C/C=C\\C`` cis regardless of which end the axis runs from.
    for edge in edges:
        if edge.direction is None:
            continue
        resolved = _double_bond_axis(edges, edge)
        if resolved is None:
            continue
        axis, p_index, u_index = resolved
        q_index = axis.to if axis.from_ == p_index else axis.from_
        a_index, b_index = min(p_index, q_index), max(p_index, q_index)
        ax, ay = coords[a_index]
        bx, by = coords[b_index]
        px, py = coords[p_index]
        dx, dy = bx - ax, by - ay
        length = math.sqrt(dx * dx + dy * dy)
        if length < 1e-9:
            continue
        nx, ny = -dy / length, dx / length
        side = (1.0 if edge.direction == "up" else -1.0) * \
            (1.0 if u_index > a_index else -1.0)
        coords[u_index] = (px + nx * length * side, py + ny * length * side)

    # The drawing convention decides the wedge claim (asciichem-rs#86):
    # a pure-laid drawing is computed in SVG orientation (y falls) and
    # EMITTED in the molfile's y-rising convention — emitting the
    # layout's y verbatim would describe the mirror drawing, and the
    # engine would read the opposite enantiomer of whatever the wedge
    # claims. Its claim runs the geometry-aware core the structural SVG
    # renderer uses. An all-authored drawing keeps its coordinates
    # verbatim and claims through the mirrored variant, which keeps
    # write∘parse∘write a byte fixed point for chiral molecules. A
    # mixed drawing keeps the zero-coordinate template (TH1 rises, TH2
    # falls): no coherent geometry exists to reason against.
    layout_aligned = len(positions) == base_atoms
    pure_laid = layout_aligned and all(
        a.x2 is None and a.y2 is None for a in model_atoms
    )
    all_authored = layout_aligned and all(
        a.x2 is not None and a.y2 is not None for a in model_atoms
    )

    # The stereo construction (chemomer#159's writer-class fix): a
    # chiral drawing in layout mode claims its wedges through the
    # construction - the fitted hands (TH1 up, TH2 down) over the
    # drawn geometry, flipped when the drawn triangle deviates from
    # the canonical one (the deviation evaluation is geometry-exact,
    # so authored drawings claim correctly too). A pure-laid drawing
    # also REPLACES its coordinates with the chemomer synthesis's
    # oracle-anchored geometry (the string-order axis, each marked
    # centre's heavy ligands in a trigonal triangle) - the flat wedge
    # rule on an arbitrary layout drew the enantiomer on the whole
    # PubChem-anchored stereo tranche. The construction coordinates
    # emit verbatim (already in the molfile convention), which keeps
    # write∘parse∘write a byte fixed point: the re-parsed drawing
    # re-claims through the same construction over the same geometry.
    chiral = any(a.chirality in ("TH1", "TH2") for a in model_atoms)
    construction = layout_aligned and chiral
    construction_positions = None
    if construction and pure_laid:
        construction_positions = _synthesize_stereo_positions(
            atoms, edges, base_atoms
        )
        coords[:base_atoms] = construction_positions[:base_atoms]
    elif construction:
        construction_positions = list(coords)

    wedges: dict[int, tuple[int, int, int]] = {}
    if construction_positions is not None:
        wedges = _construction_wedges(
            atoms, edges, construction_positions, base_atoms
        )
    elif pure_laid or all_authored:
        from .layout import LayoutBond, LayoutGraph, Point

        graph_view = LayoutGraph(
            atoms=model_atoms,
            bonds=[
                LayoutBond(e.from_, e.to, Bond(e.kind)) for e in model_edges
            ],
        )
        points = [Point(x, y) for x, y in coords[:base_atoms]]
        claims = (
            _synthesize_stereo_wedges(graph_view, points)
            if pure_laid
            else _synthesize_stereo_wedges_mirrored(graph_view, points)
        )
        for bond_index, claim in claims.items():
            wedges[bond_index] = (
                claim.center,
                claim.neighbor,
                6 if claim.hash else 1,
            )
    else:
        for index, atom in enumerate(atoms):
            if atom.chirality not in ("TH1", "TH2"):
                continue
            first = next(
                (i for i, e in enumerate(edges)
                 if e.from_ == index or e.to == index),
                None,
            )
            if first is None:
                continue
            edge = edges[first]
            wedges[first] = (
                index,
                edge.to if edge.from_ == index else edge.from_,
                1 if atom.chirality == "TH1" else 6,
            )

    chirality_parity = {"TH1": 1, "TH2": 2}
    for index, atom in enumerate(atoms):
        x, y = coords[index]
        # Pure-laid drawings speak SVG orientation; the molfile drawing
        # convention is y rising (the flip is pure-laid only — the
        # construction coordinates already speak the molfile
        # convention — and -0 normalizes to 0).
        flipped = -y if (pure_laid and construction_positions is None) else y
        y = 0.0 if flipped == 0 else flipped
        z = atom.z2 or 0.0
        # The parity field rides every atom line (0 when achiral) and
        # the H-count column carries the stated hydrogens (+1 code) —
        # the oracle ignores both for 2D input, the wedge carries the
        # layer.
        parity = chirality_parity.get(atom.chirality or "", 0)
        hcount = (atom.hydrogens if atom.hydrogens is not None else -1) + 1
        lines.append(f"{x:10.4f}{y:10.4f}"
                     f"{z:10.4f} {atom.element:<3}"
                     f" 0  0{parity:3d}{hcount:3d}  0  0  0  0  0  0  0  0")

    for bond_index, edge in enumerate(edges):
        bond_type = _BOND_TYPES.get(edge.kind)
        if bond_type is None:
            raise ParseError(f"{edge.kind} bonds have no molfile V2000 type")
        stereo = _BOND_STEREO.get(edge.kind, 0)
        wedge = wedges.get(bond_index)
        if wedge is not None:
            from_, to, stereo = wedge
        else:
            from_, to = edge.from_, edge.to
        lines.append(f"{from_ + 1:3d}{to + 1:3d}{bond_type:3d}"
                     f"{stereo:3d}  0  0  0  0  0  0  0")

    charges = [(i + 1, _charge_value(a.charge))
               for i, a in enumerate(atoms) if a.charge is not None]
    isotopes = [(i + 1, int(a.isotope))
                for i, a in enumerate(atoms) if a.isotope is not None]
    lines.append(_property_line("M  CHG", charges))
    lines.append(_property_line("M  ISO", isotopes))
    lines.append("M  END")
    return "\n".join(l for l in lines if l is not None) + "\n"


_SCALE = 60.0
_SLOTS = (90.0, 210.0, 330.0)


def _synthesize_stereo_positions(atoms, edges, base_atoms):
    """The stereo construction's positions (the chemomer synthesis's
    oracle-anchored convention, chemomer#159): the string-order axis,
    then each marked centre's heavy ligands in a trigonal triangle. A
    ligand another centre's triangle placed - or a marked centre
    itself (ring-adjacent centres bond each other) - is never moved."""
    positions = [(index * _SCALE, 0.0) for index in range(len(atoms))]
    chiral = [index for index in range(base_atoms)
              if atoms[index].chirality in ("TH1", "TH2")]
    placed: set[int] = set()
    for center in chiral:
        neighbors = [e.to if e.from_ == center else e.from_
                     for e in edges if center in (e.from_, e.to)]
        if len(neighbors) < 2:
            continue
        for slot, neighbor in enumerate(neighbors[:3]):
            if neighbor in chiral or neighbor in placed:
                continue
            radians = math.radians(_SLOTS[slot])
            positions[neighbor] = (positions[center][0] + _SCALE * math.cos(radians),
                                   _SCALE * math.sin(radians))
            placed.add(neighbor)
    return positions


def _construction_atom_parity(positions, edges, wedge_index, ligands, code):
    """The 3D parity lift (the chemomer canonical/stereo atom_parity):
    the heavy ligands lift to normalized 3D - the wedge bond's target
    carries z = +/- its drawn length - the implicit hydrogen closes the
    tetrahedron at -(sum), and the bit is the triple product's sign
    (negative = odd), inverted once because the H was appended last.
    None for degenerate geometry."""
    wedge = edges[wedge_index]
    cx, cy = positions[wedge.from_]
    sign = -1.0 if code == 1 else 1.0
    coord = []
    for atom in ligands[:3]:
        x, y = positions[atom]
        dx, dy = x - cx, y - cy
        length = math.sqrt(dx * dx + dy * dy)
        if length < 1e-9:
            return None
        z = sign * length if atom == wedge.to else 0.0
        coord.append((dx / length, dy / length, z / length))
    hydrogen = tuple(-sum(coord[slot][axis] for slot in range(3))
                     for axis in range(3))
    v1 = tuple(coord[1][axis] - coord[0][axis] for axis in range(3))
    v2 = tuple(coord[2][axis] - coord[0][axis] for axis in range(3))
    v3 = tuple(hydrogen[axis] - coord[0][axis] for axis in range(3))
    cross = (v1[1] * v2[2] - v1[2] * v2[1],
             v1[2] * v2[0] - v1[0] * v2[2],
             v1[0] * v2[1] - v1[1] * v2[0])
    triple = sum(cross[axis] * v3[axis] for axis in range(3))
    if abs(triple) < 1e-12:
        return None
    return (1 if triple < 0.0 else 0) ^ 1


def _construction_four_ligand_parity(positions, wedge, code, atom, neighbors):
    """The four-heavy-ligand lift: the reference-ordered triple product
    over the drawn coordinates. The wedge target lifts by the drawn
    code's sign (1 = -z, 6 = +z, the construction's own convention);
    the other three stay in-plane. True when the realized bit is
    positive - TH1's requirement over the SMILES reference order
    (Atom.ligand_order, bond order as the fallback). None for
    degenerate geometry or an order that misses the drawn ligands."""
    order = list(atom.ligand_order) if atom.ligand_order else list(neighbors)
    if len(order) != 4 or any(index not in neighbors for index in order):
        return None
    cx, cy = positions[wedge.from_]
    coords = []
    for atom_index in order:
        x, y = positions[atom_index]
        dx, dy = x - cx, y - cy
        length = math.sqrt(dx * dx + dy * dy)
        if length < 1e-9:
            return None
        if atom_index == wedge.to:
            z = -length if code == 1 else length
        else:
            z = 0.0
        coords.append((dx / length, dy / length, z / length))
    v1 = tuple(coords[1][axis] - coords[0][axis] for axis in range(3))
    v2 = tuple(coords[2][axis] - coords[0][axis] for axis in range(3))
    v3 = tuple(coords[3][axis] - coords[0][axis] for axis in range(3))
    cross = (v1[1] * v2[2] - v1[2] * v2[1],
             v1[2] * v2[0] - v1[0] * v2[2],
             v1[0] * v2[1] - v1[1] * v2[0])
    triple = sum(cross[axis] * v3[axis] for axis in range(3))
    if abs(triple) < 1e-12:
        return None
    return triple > 0.0


def _construction_wedges(atoms, edges, positions, base_atoms):
    """The construction's wedge claims: one per chiral atom on its
    first bond to a LATER atom, oriented centre-first, TH1 up / TH2
    down - flipped when the drawn triangle deviates from the canonical
    one (both deviation evaluations read the same provisional code, so
    the difference is purely geometric). A centre whose ligand set
    cannot complete a tetrahedron is not drawable - the laid path
    declines."""
    wedges: dict[int, tuple[int, int, int]] = {}
    chiral = [index for index in range(base_atoms)
              if atoms[index].chirality in ("TH1", "TH2")]
    for center in chiral:
        neighbors = [e.to if e.from_ == center else e.from_
                     for e in edges if center in (e.from_, e.to)]
        stated_h = bool(atoms[center].hydrogens)
        if len(set(neighbors)) != len(neighbors) or \
                len(neighbors) + int(stated_h) != 4:
            continue
        bonds = [(index, e.to if e.from_ == center else e.from_)
                 for index, e in enumerate(edges)
                 if center in (e.from_, e.to)]
        wedge = next(((index, n) for index, n in bonds if n > center), None)
        if wedge is None:
            continue
        wedge_index = wedge[0]
        if edges[wedge_index].from_ != center:
            other = edges[wedge_index].from_
            edges[wedge_index].from_ = center
            edges[wedge_index].to = other
        scratch = list(positions)
        cx = positions[center][0]
        for slot, neighbor in enumerate(neighbors[:3]):
            radians = math.radians(_SLOTS[slot])
            scratch[neighbor] = (cx + _SCALE * math.cos(radians),
                                 _SCALE * math.sin(radians))
        fitted = 1 if atoms[center].chirality == "TH1" else 6
        if stated_h:
            canonical = _construction_atom_parity(scratch, edges, wedge_index,
                                                  neighbors, 1)
            actual = _construction_atom_parity(positions, edges, wedge_index,
                                               neighbors, 1)
            # The marks are defined over the SMILES semantic ligand order
            # (Atom.ligand_order, set by the SMILES parser at marked
            # centres); the recipe's slots and the perception's
            # composition run in bond order. The reordering's parity
            # flips the hand the mark asks for exactly when a ring bond
            # closed late - fold it into the code with the geometric
            # deviation (the chemomer#159 ring-closure class).
            deviates = (canonical is not None and actual is not None
                        and canonical != actual)
            order_delta = _order_delta_for(atoms[center], neighbors)
            flip = deviates != (order_delta == 1)
        else:
            # Four heavy ligands: the tetrahedron closes on the FOURTH
            # REAL LIGAND, not on a phantom hydrogen - the H-closing
            # lift describes a different tetrahedron and never detects
            # the hand this class draws (the bromochlorofluoromethane
            # golden class). The realized bit is the reference-ordered
            # triple product over the drawn coordinates; the SMILES
            # mark demands TH1 = positive.
            realized = _construction_four_ligand_parity(
                positions, edges[wedge_index], fitted,
                atoms[center], neighbors)
            flip = (realized is not None
                    and realized != (fitted == 1))
        if flip:
            fitted = 6 if fitted == 1 else 1
        wedges[wedge_index] = (center, edges[wedge_index].to, fitted)
    return wedges


def _order_delta_for(atom, neighbors):
    """The permutation parity between the centre's semantic ligand
    order (Atom.ligand_order) and the bond order the construction
    realizes; 0 when the model carries no semantic order (every
    non-SMILES path - the identity convention) or the two orders
    agree."""
    semantic = atom.ligand_order
    if not semantic:
        return 0
    positions = []
    for ligand in neighbors:
        if ligand not in semantic:
            return 0
        positions.append(semantic.index(ligand))
    inversions = sum(
        1
        for i in range(len(positions))
        for later in positions[i + 1:]
        if positions[i] > later
    )
    return inversions % 2


def _charge_value(charge: str) -> int:
    magnitude = int(charge[:-1]) if charge[:-1].isdigit() else 1
    return -magnitude if charge.endswith("-") else magnitude


def _property_line(prefix, pairs):
    if not pairs:
        return None
    line = f"{prefix}{len(pairs):3d}"
    for index, value in pairs:
        line += f"{index:4d}{value:4d}"
    return line


def _double_bond_axis(edges, single):
    """The double-bond axis a directional bond borders: which end of
    the single bond touches a kind-2 bond's atom, with that endpoint,
    the substituent (the other end), and the double-bond edge."""
    for atom, other in ((single.from_, single.to), (single.to, single.from_)):
        for candidate in edges:
            if candidate.kind == "double" and (
                (candidate.from_ == atom and candidate.to != other)
                or (candidate.to == atom and candidate.from_ != other)
            ):
                substituent = single.to if single.from_ == atom else single.from_
                return candidate, atom, substituent
    return None
