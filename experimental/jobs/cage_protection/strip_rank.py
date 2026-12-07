"""Width-four transfer enumeration and exact all-output-row shell ranks.

Bit i always denotes native qlinks link i. A column transfer fixes every link
originating in that column. Its two interface masks describe dimers crossing
the longitudinal cuts. The last interface closes onto the first. Caching the
number of completions prunes dead prefixes and permits a memory preflight.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import defaultdict
from collections.abc import Iterator
from fractions import Fraction
from functools import cache, lru_cache

import numpy as np

from qlinks.lattice import HoneycombLattice, SquareLattice


@lru_cache(maxsize=16)
def face_masks(geometry: str, length: int) -> tuple[tuple[int, int], ...]:
    lattice = {"square": SquareLattice, "honeycomb": HoneycombLattice}[geometry](
        length, 4, "periodic"
    )
    return tuple(
        tuple(sum(1 << int(i) for i in face.links[k::2]) for k in range(2))
        for face in lattice.plaquettes
    )


def flip_rows(state: int, masks: tuple[tuple[int, int], ...]) -> Iterator[int]:
    """Every output basis row reached by one real unit flip."""
    for a, b in masks:
        if state & (a | b) in (a, b):
            yield state ^ a ^ b


def _square_transfers():
    # Vertical bonds cannot share a site. All remaining sites leave along x.
    for incoming, vertical in itertools.product(range(16), repeat=2):
        higher = ((vertical << 1) & 15) | (vertical >> 3)
        if vertical & higher or incoming & (vertical | higher):
            continue
        outgoing = 15 ^ (incoming | vertical | higher)
        bits = sum((((outgoing >> y) & 1) + 2 * ((vertical >> y) & 1)) << (2 * y) for y in range(4))
        yield incoming, outgoing, bits, vertical >> 3


def _honeycomb_transfers():
    # For A(x,y) the x bond reaches B(x-1,y). The internal z/y
    # assignments must leave exactly the next column's x mask unfilled.
    for choices in itertools.product(range(3), repeat=4):
        incoming = sum(1 << y for y, kind in enumerate(choices) if kind == 1)
        occupied = {((y - (kind == 2)) % 4) for y, kind in enumerate(choices) if kind != 1}
        if len(occupied) + incoming.bit_count() != 4:
            continue
        outgoing = 15 ^ sum(1 << y for y in occupied)
        bits = sum(1 << (3 * y + kind) for y, kind in enumerate(choices))
        yield incoming, outgoing, bits, int(choices[0] == 2)


class Transfer:
    """Count and enumerate the periodic winding sector in native binary order."""

    def __init__(self, geometry: str, length: int, winding: tuple[int, int] | None = None):
        if geometry not in ("square", "honeycomb") or length < 4 or length % 4:
            raise ValueError("expected a square or honeycomb strip of length 4N")
        self.square = geometry == "square"
        self.length = length
        self.width_bits = 8 if self.square else 12
        self.winding = winding or ((0, 0) if self.square else (-2, 0))
        self.steps = defaultdict(list)
        for left, right, word, cut in (
            _square_transfers() if self.square else _honeycomb_transfers()
        ):
            self.steps[left].append((right, word, cut))

        def flux(mask):
            if self.square:
                # On the x=length-1 seam the staggered sign is + for odd y.
                return 2 * ((mask & 10).bit_count() - (mask & 5).bit_count())
            return 2 * mask.bit_count() - 4

        self.seams = tuple(m for m in range(16) if flux(m) == self.winding[0])
        self.start_y = 0 if self.square else -length

        @cache
        def suffix(x, left, seam, wy):
            if x == self.length:
                return int(left == seam and wy == self.winding[1])
            return sum(
                suffix(x + 1, right, seam, wy + self.delta(x, cut))
                for right, _, cut in self.steps[left]
            )

        self.suffix = suffix
        self.size = sum(suffix(0, seam, seam, self.start_y) for seam in self.seams)

    def delta(self, x, cut):
        return -2 * cut if self.square and not x % 2 else 2 * cut

    def __iter__(self):
        def extend(x, left, seam, wy, prefix):
            if x == self.length:
                yield prefix
                return
            for right, word, cut in self.steps[left]:
                value = wy + self.delta(x, cut)
                if self.suffix(x + 1, right, seam, value):
                    yield from extend(
                        x + 1, right, seam, value, prefix | (word << (x * self.width_bits))
                    )

        for seam in self.seams:
            yield from extend(0, seam, seam, self.start_y, 0)


def coverings(geometry: str, length: int, winding=None) -> Iterator[int]:
    yield from Transfer(geometry, length, winding)


def integer_pivots(rows):
    """Fraction-free row echelon form over Q, normalizing by integer content."""
    pivots = {}
    for sparse in rows:
        row = {int(k): int(v) for k, v in sparse.items() if v}
        while row:
            j = min(row)
            if j not in pivots:
                pivots[j] = row
                break
            pivot = pivots[j]
            left, right = pivot[j], row[j]
            row = {
                k: left * row.get(k, 0) - right * pivot.get(k, 0) for k in row.keys() | pivot.keys()
            }
            divisor = math.gcd(*row.values()) or 1
            row = {k: v // divisor for k, v in row.items() if v}
    return pivots


def integer_nullspace(columns, pivots):
    """Back-substitute rationally and clear denominators once per free column."""
    for free in sorted(set(map(int, columns)) - pivots.keys()):
        vector = {free: Fraction(1)}
        for j in sorted(pivots, reverse=True):
            row = pivots[j]
            value = -sum((v * vector.get(k, 0) for k, v in row.items()), Fraction(0)) / row[j]
            if value:
                vector[j] = value
        scale = math.lcm(*(x.denominator for x in vector.values()))
        yield {j: int(value * scale) for j, value in vector.items()}


def shell_rank(targets: np.ndarray, sector_size: int, witnesses=None) -> dict:
    """Rank of K[:, shell] from the Z output row IDs for each input column.

    For each row store its degree and XOR of incident column IDs. Degree one
    reveals the forced column exactly. Batch deletion works even if several
    output rows force the same column. Retain all nonsingleton rows at the end.
    """
    n, z = targets.shape
    degree = np.bincount(targets.ravel(), minlength=sector_size).astype(np.int32)
    xor = np.zeros(sector_size, dtype=np.int32)
    np.bitwise_xor.at(xor, targets, np.arange(n, dtype=np.int32)[:, None])
    alive = np.ones(n, dtype=bool)
    rounds = []
    digest = hashlib.sha256(targets.astype("<i4", copy=False).tobytes())
    while True:
        removed = np.unique(xor[degree == 1])
        if not removed.size:
            break
        rounds.append(len(removed))
        digest.update(removed.astype("<i4", copy=False).tobytes())
        alive[removed] = False
        incident = targets[removed]
        np.subtract.at(degree, incident, 1)
        np.bitwise_xor.at(xor, incident, removed[:, None])
    remaining = np.flatnonzero(alive)
    core = defaultdict(dict)
    for j in remaining:
        for row in targets[j]:
            core[int(row)][int(j)] = 1
    pivots = integer_pivots(core.values())
    rank = n - len(remaining) + len(pivots)
    if witnesses is not None:
        witnesses.extend(integer_nullspace(remaining, pivots))
    return dict(
        shell_size=n,
        shell=z,
        rank=rank,
        nullity=n - rank,
        forced_per_round=rounds,
        core_rows=len(core),
        core_columns=len(remaining),
        core_rank=len(pivots),
        elimination_sha256=digest.hexdigest(),
        method="singleton_then_fraction_free_Q",
    )


def ranks(geometry: str, transfer: Transfer, shells=None, witnesses=None) -> Iterator[dict]:
    """Materialize the input sector once and rank one shell at a time."""
    masks = face_masks(geometry, transfer.length)
    sector = {}
    groups = defaultdict(list)
    for i, state in enumerate(transfer):
        sector[state] = i
        z = sum(1 for _ in flip_rows(state, masks))
        if shells is None or z in shells:
            groups[z].append(state)
    if len(sector) != transfer.size:
        raise ArithmeticError("duplicate or missing covering in the winding sector")
    for z in sorted(groups):
        states = groups.pop(z)
        ids = (sector[row] for state in states for row in flip_rows(state, masks))
        targets = np.fromiter(ids, dtype=np.int32, count=z * len(states)).reshape(len(states), z)
        vectors = None if witnesses is None else []
        report = shell_rank(targets, len(sector), vectors)
        if vectors:
            witnesses[z] = [{states[j]: v for j, v in vector.items()} for vector in vectors]
        yield report
        del targets, states
