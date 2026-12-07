"""One coherent two-face jump on a full periodic dimer winding sector."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from qlinks.local_structure import embed_local_pattern_operator

from .dimer_model import Dimer, build_dimer
from .results import array_hash

# Native DFS/bitmask basis and first (0,4) ray from jump_bridge_p0, search seed 1234.
# Hash uint8 row-major occupations and int8 (support size)*P to remove arbitrary
# column phases and roundoff. IPR can permute degenerate rays across LAPACK builds.
_PINS = {
    "square": (
        "ea50e0cb916ad20a1f02a957ee1e48b2ba070fd4a876541db0d6a8c0a273943f",
        "6aa7b91c8026c52bc3025ddca08375411247b0a8b0c138a583c0ae6b216150fb",
    ),
    "honeycomb": (
        "77de206f7a44be9fae40ec2fe65596edfc9f88dc2a5061ac8ec803263e262097",
        "3099556a637ee9aa000fb07b43dd44bfaaf6c8817c77b8d9d4f877e112f88f1f",
    ),
}


@dataclass(frozen=True)
class Controls:
    model: Dimer
    h: sp.csr_array
    j: sp.csr_array
    target: np.ndarray
    basis: np.ndarray
    patch: tuple[int, ...]
    output: tuple[int, ...]
    phase: np.ndarray
    exteriors: int
    faces: tuple[int, int]

    @property
    def q(self):
        return (self.j.conj().T @ self.j).tocsr()


def pair_patterns(first, second):
    """Alternate around two disjoint oriented faces with opposite initial bits."""
    if len(first) != len(second) or len(first) % 2 or set(first) & set(second):
        raise ValueError("Expected two disjoint even faces of equal size")
    bits = {
        int(link): (i + 1 - offset) % 2
        for offset, face in enumerate((first, second))
        for i, link in enumerate(face)
    }
    patch = tuple(sorted(bits))
    return patch, tuple(bits[i] for i in patch)


def embed_control(configs, patch, output):
    """Match both parent patterns by *all* exterior bits, preserving coherence.

    Source order is (bitwise complement of output, output). Both amplitudes
    inherit the negative kinetic hopping, with unit operator norm.
    """
    n = len(configs)
    local = configs[:, patch]
    exterior = np.ones(configs.shape[1], dtype=bool)
    exterior[list(patch)] = False

    def matching(pattern):
        idx = np.flatnonzero(np.all(local == pattern, axis=1))
        packed = np.ascontiguousarray(np.packbits(configs[idx][:, exterior], axis=1))
        keys = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
        order = np.argsort(keys)
        return idx[order], keys[order]

    a, ext_a = matching(1 - np.asarray(output))
    b, ext_b = matching(output)
    if not len(b) or not np.array_equal(ext_a, ext_b) or np.any(ext_b[1:] == ext_b[:-1]):
        raise ValueError("Missing or nonunique output for a compatible exterior")
    values = np.full(2 * len(b), -1 / np.sqrt(2))
    jump = sp.csr_array((values, (np.tile(b, 2), np.r_[a, b])), shape=(n, n))
    phase = np.zeros(n)
    phase[a], phase[b] = 0.5, -0.5
    return jump, phase, len(b)


def _pinned_column(geometry, model):
    basis_pin, ray_pin = _PINS[geometry]
    if hashlib.sha256(np.asarray(model.configs, dtype="u1").tobytes()).hexdigest() != basis_pin:
        raise ValueError(f"{geometry}: native covering order changed")
    for column in model.target.T:
        projector = np.outer(column, column.conj()) * np.count_nonzero(abs(column) > 1e-10)
        integer = np.rint(projector.real).astype("i1")
        if hashlib.sha256(integer.tobytes()).hexdigest() == ray_pin:
            np.testing.assert_allclose(projector, integer, atol=1e-10, rtol=0)
            return column[:, None]
    raise ValueError(f"{geometry}: bridge ray missing from paired components")


def controls(geometry: str, single: bool = False) -> Controls:
    """Regenerate the native single or multi controls without an attraction filter."""
    model = build_dimer(geometry)
    ray = _pinned_column(geometry, model)
    target = ray if single else model.target
    # Ordered face placements of the P0 retargeting in native link coordinates.
    faces = (2, 10) if geometry == "square" else ((5, 11) if single else (10, 12))
    patch, output, jump, phase, count = certified_pair(model, faces)
    return Controls(
        model,
        sp.csr_array(model.h),
        jump,
        target,
        model.configs,
        patch,
        output,
        phase,
        count,
        faces,
    )


def certified_pair(model: Dimer, faces):
    """Cross-check every compatible exterior and the local count on every vertex."""
    patch, output = pair_patterns(*(model.faces[i] for i in faces))
    jump, phase, count = embed_control(model.configs, patch, output)
    # Both terms preserve the dimer count on every touched vertex, regardless
    # of the state of the exterior. Check against qlinks' separate compression.
    delta = dict(zip(patch, (2 * bit - 1 for bit in output), strict=True))
    for constraint in model.model.make_constraints():
        if sum(delta.get(i, 0) for i in constraint.affected_variables()):
            raise ValueError("Local transition violates a dimer constraint")
    embedded = embed_local_pattern_operator(
        basis_configs=model.configs,
        variable_indices=patch,
        local_patterns=(tuple(1 - bit for bit in output), output),
        local_operator=np.array([[0.0, 0.0], [-1.0, -1.0]]) / np.sqrt(2),
    )
    if sp.linalg.norm(embedded - jump) > 1e-10:
        raise ValueError("Exterior matching disagrees with the compressed matrix units")
    return patch, output, jump, phase, count


def characterize(out, c: Controls):
    """Certify the selected row in the full sector and under a target basis rotation."""
    t, q = c.target, c.q
    p = t @ t.conj().T
    d = t.shape[1]
    geometry = c.model.geometry
    case = "single" if d == 1 else "multi"
    rotated = t @ np.fft.fft(np.eye(d), norm="ortho")
    phase_action = c.phase[:, None] * t
    checks = dict(
        orthonormal=np.linalg.norm(t.conj().T @ t - np.eye(d)),
        energy=np.linalg.norm(c.h @ t - 2.8 * t),
        darkness=np.linalg.norm(c.j @ t),
        projection=sp.linalg.norm(q @ q - q),
        phase_blind=np.linalg.norm(phase_action - q @ phase_action),
        rotated_darkness=np.linalg.norm(c.j @ rotated),
        rotated_projector=np.linalg.norm(rotated @ rotated.conj().T - p),
    )
    if max(checks.values()) > 1e-10:
        raise ArithmeticError(f"{geometry}/{case}: invalid control {checks}")
    inflow = np.linalg.norm(t.conj().T @ c.j @ (np.eye(len(t)) - p))
    expected_sq = 1 / 2 if geometry == "square" else (1 / 8 if d == 1 else 1 / 4)
    np.testing.assert_allclose(inflow**2, expected_sq, atol=1e-10, rtol=0)
    label = f"protection_{geometry}_{case}"
    info = dict(
        model=geometry,
        case=case,
        length=4,
        width=4,
        winding=(0, 0) if geometry == "square" else (-2, 0),
        boundary="periodic",
        sector_dimension=len(t),
        target_dimension=d,
        kinetic=-1.0,
        potential=0.7,
        basis_order="native dfs/bitmask",
        basis_hash=array_hash(c.basis),
        bridge_seed=1234,
        h_hash=array_hash(c.h),
        p_hash=array_hash(p),
        j_hash=array_hash(c.j),
        patch=c.patch,
        faces=c.faces,
    )
    out.metadata(label, info)
    out.witness(label + "_target", t)
    if d > 1:
        out.witness(label + "_configs", c.basis)
    out.row(
        "operators",
        **info,
        role="coherent_retargeting",
        sources=(tuple(1 - b for b in c.output), c.output),
        amplitudes=[-1 / np.sqrt(2)] * 2,
        output=c.output,
        compatible_exteriors_per_term=c.exteriors,
        constraint_count_delta=0,
        exterior_mismatches=0,
        direct_inflow=inflow,
        residuals=checks,
    )
