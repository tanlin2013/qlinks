"""Native periodic 4×4 dimer sectors and exact paired-cancellation kernels."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np

from qlinks.basis.configs import basis_configs_from_build_result
from qlinks.models.base import ModelBuildResult

from ..jump_bridge_p0 import _model
from .strip_rank import integer_nullspace, integer_pivots


def integer_kernel(rows: np.ndarray) -> np.ndarray:
    """A primitive integer basis of the rational nullspace (columns).

    Sparse echelon elimination here is intended only for small integer tables.
    The unnormalized columns can be checked directly against the input.
    """
    if rows.ndim != 2 or not np.issubdtype(rows.dtype, np.integer):
        raise ValueError("Expected an integer coefficient matrix.")
    pivots = integer_pivots(
        {int(j): int(row[j]) for j in np.flatnonzero(row)} for row in np.unique(rows, axis=0)
    )
    n = rows.shape[1]
    basis = np.zeros((n, n - len(pivots)), dtype=np.int64)
    for j, vector in enumerate(integer_nullspace(range(n), pivots)):
        for k, value in vector.items():
            basis[k, j] = value
    return basis


@dataclass(frozen=True)
class Dimer:
    geometry: str
    build_result: ModelBuildResult
    configs: np.ndarray
    h: np.ndarray
    faces: tuple[tuple[int, ...], ...]
    flips: tuple[np.ndarray, ...]
    shell: np.ndarray
    pairs: tuple[tuple[int, int], ...]
    integer_target: np.ndarray
    target: np.ndarray
    cancellation_rows: np.ndarray

    @property
    def basis(self):
        return self.build_result.basis

    @property
    def model(self):
        return self.build_result.model


def _flip_table(configs, faces):
    """Construct the individual exchanges from occupations, checking sector closure."""
    lookup = {tuple(x): i for i, x in enumerate(configs)}
    for face in faces:
        patterns = configs[:, face]
        active = np.all(patterns != np.roll(patterns, 1, axis=1), axis=1)
        src = np.flatnonzero(active)
        changed = configs[src].copy()
        changed[:, face] ^= 1
        dst = [lookup[tuple(x)] for x in changed]
        flip = np.zeros((len(configs), len(configs)), dtype=np.int64)
        flip[dst, src] = 1
        np.testing.assert_array_equal(flip, flip.T)
        yield flip


def paired_masks(configs, faces, flips, p, q):
    """Return both opposite-pattern domains, including off-target exteriors."""
    both = (flips[p].sum(0) == 1) & (flips[q].sum(0) == 1)
    a, b = configs[:, faces[p][0]], configs[:, faces[q][0]]
    return both & (a > b), both & (a < b)


def _paired_kernel(configs, faces, flips, shell, pairs):
    # Impose a bra on each compatible exterior in addition to *all* kinetic
    # rows. This avoids selecting the sparse components by an IPR threshold.
    rows = []
    for p, q in pairs:
        left, right = paired_masks(configs, faces, flips, p, q)
        src = np.flatnonzero(left)
        dst = flips[q][:, flips[p][:, src].argmax(0)].argmax(0)
        np.testing.assert_array_equal(np.sort(dst), np.flatnonzero(right))
        bra = np.zeros((len(src), len(configs)), dtype=np.int64)
        bra[np.arange(len(src)), src] = 1
        bra[np.arange(len(src)), dst] = 1
        rows.extend(bra)
    rows = np.asarray(rows)
    constraints = np.vstack((sum(flips), rows))
    active = shell == 4
    kernel = integer_kernel(constraints[:, active])
    columns = np.zeros((len(shell), kernel.shape[1]), dtype=np.int64)
    columns[active] = kernel
    first = (columns != 0).argmax(axis=0)
    columns *= np.sign(columns[first, np.arange(len(first))])
    columns = columns[:, first.argsort()]
    np.testing.assert_array_equal(constraints @ columns, 0)
    if np.any(np.count_nonzero(columns, axis=1) > 1):
        raise ArithmeticError("The paired nullspace did not split into disjoint supports.")
    return columns, rows


@lru_cache(maxsize=2)
def build_dimer(geometry: str) -> Dimer:
    """Reconstruct the bridge sector with native lexicographic link ordering.

    Face p=u+4v uses u=y, v=x in the native lattice. On the square, exchange
    of axes amounts to a permutation of the two offset classes.
    """
    model = _model(geometry)
    result = model.build(basis_solver="dfs", builder="bitmask", backend="scipy", on_missing="raise")
    configs = basis_configs_from_build_result(result)
    faces = tuple(tuple(face.links) for face in model.lattice.plaquettes)
    flips = tuple(_flip_table(configs, faces))
    shell = sum(flips).sum(axis=0)
    h = result.hamiltonian.toarray()
    np.testing.assert_allclose(h, 0.7 * np.diag(shell) - sum(flips), atol=1e-14, rtol=0)
    square = geometry == "square"
    shifts = {(2, 0), (0, 2)} if square else {(2, 1), (2, 3)}
    pairs = tuple(
        (p, q)
        for p, q in combinations(range(16), 2)
        if ((q - p) % 4, (q // 4 - p // 4) % 4) in shifts
    )
    if len(pairs) != 16 or any(set(faces[p]).intersection(faces[q]) for p, q in pairs):
        raise ArithmeticError("The face pairing is not disjoint.")
    columns, rows = _paired_kernel(configs, faces, flips, shell, pairs)
    dimension, size = (8, 4) if square else (4, 8)
    np.testing.assert_array_equal(columns.T @ columns, size * np.eye(dimension))
    np.testing.assert_equal(np.count_nonzero(shell == 4), 80 if square else 40)
    target = columns / np.sqrt(size)
    np.testing.assert_allclose(h @ target, 2.8 * target, atol=1e-12, rtol=0)
    return Dimer(
        geometry, result, configs, h.real, faces, flips, shell, pairs, columns, target, rows
    )
