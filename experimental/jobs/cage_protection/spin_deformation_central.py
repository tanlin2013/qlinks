"""Full central rings using local transitions, exact span witnesses and first-click bounds."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from .results import array_hash
from .spin_dynamics import ANISOTROPY, TOL, _bond_operators
from .strips import available_bytes

PRIME = 65537


@dataclass
class Ring:
    configs: np.ndarray
    codes: np.ndarray
    row: np.ndarray
    powers: np.ndarray
    target: np.ndarray
    h: sparse.csr_array
    count: sparse.csr_array
    probes: dict

    @property
    def length(self):
        return self.configs.shape[1]


def _basis(length):
    """Lexicographic, fixed-M=0 qutrit words, in bounded chunks of base-three codes."""
    powers = 3 ** np.arange(length - 1, -1, -1, dtype=np.int32)
    words, codes = [], []
    for first in range(0, 3**length, 32768):
        keys = np.arange(first, min(first + 32768, 3**length), dtype=np.int32)
        chunk = ((keys[:, None] // powers) % 3 - 1).astype(np.int8)
        mask = chunk.sum(axis=1) == 0
        words.append(chunk[mask])
        codes.append(keys[mask])
    return np.vstack(words), np.concatenate(codes), powers


def build_ring(length):
    if length not in range(4, 15, 2):
        raise ValueError("The central-ring evidence grid supports even lengths 4 through 14")
    cfg, codes, powers = _basis(length)
    d = len(cfg)
    ids = np.arange(d, dtype=np.int32)
    row = np.full(3**length, -1, dtype=np.int32)
    row[codes] = ids
    zero = (cfg == 0).sum(axis=1)
    target = np.where(zero == 0, (-1) ** ((cfg[:, 1::2] == 1).sum(axis=1)), 0)
    target = target / np.sqrt(comb(length, length // 2))
    # Each allowed ladder product has amplitude 2, including the 1/2 in H
    # leaves hopping +1. Add each forward hop and its conjugate transpose.
    h = sparse.diags_array(ANISOTROPY * (length - zero), format="csr")
    count = sparse.diags_array(zero.astype(float), format="csr")
    grad = sparse.diags_array((cfg[:, 0] - cfg[:, 1]) / 2, format="csr")
    defect = None
    for i in range(length):
        j = (i + 1) % length
        mi, mj = cfg[:, i], cfg[:, j]
        step = powers[i] - powers[j]
        src = ids[(mi < 1) & (mj > -1)]
        dst = row[codes[src] + step]
        if np.any(dst < 0):
            raise ArithmeticError("Ladder move left the sector")
        hop = sparse.csr_array((np.ones(len(src)), (dst, src)), shape=(d, d))
        h = h + (hop + hop.T)
        src = ids[(mi == -1) & (mj == 1)]
        dst = row[codes[src] + 2 * step]
        if np.any(dst < 0):
            raise ArithmeticError("Exchange left the sector")
        pair = sparse.coo_array(
            (np.full(4 * len(src), 0.5), (np.tile(np.r_[src, dst], 2), np.r_[src, dst, dst, src])),
            shape=(d, d),
        )
        count = count + pair.tocsr()
        if i == 0:
            z = row[codes[src] + step]
            signed = sparse.csr_array(
                (
                    np.tile(np.full(len(src), 1 / np.sqrt(2)), 2) * np.repeat([-1, 1], len(src)),
                    (np.r_[z, z], np.r_[src, dst]),
                ),
                shape=(d, d),
            )
            defect = signed + signed.T
    if (
        max(
            np.linalg.norm(h @ target - ANISOTROPY * length * target),
            np.linalg.norm(count @ target),
            abs(np.linalg.norm(target) - 1),
        )
        > TOL
    ):
        raise ArithmeticError("Central target failed its eigenstate or darkness check")
    return Ring(cfg, codes, row, powers, target, h, count, dict(kinetic=grad, potential=defect))


def _binary_gates():
    """Verify the comparator and swap in the algebra of the physical adjoint jumps."""
    patterns, (pump, bright, removal, transport) = _bond_operators()
    idx = [patterns.index(pair) for pair in ((-1, -1), (-1, 1), (1, -1), (1, 1))]
    gauge = np.diag([1, -1, 1, -1])  # phase (-1)^j on a plus at the right endpoint
    scaled = np.stack([2 * op.T[np.ix_(idx, idx)] for op in (pump, bright)])
    rounded = np.rint(scaled)
    np.testing.assert_allclose(scaled, rounded, rtol=0, atol=1e-14)
    a, b = rounded.astype(int)
    swap = np.eye(4, dtype=int) - gauge @ b @ gauge
    twice_sort = 2 * np.eye(4, dtype=int) - gauge @ (a + b) @ gauge
    expected = np.eye(4, dtype=int)
    if not np.array_equal(swap, expected[:, [0, 2, 1, 3]]) or not np.array_equal(
        twice_sort, 2 * expected[:, [0, 1, 1, 3]]
    ):
        raise ArithmeticError("Binary jump algebra does not implement sorting and swaps")
    wanted = np.zeros_like(removal)
    wanted[patterns.index((1, -1)), patterns.index((0, 0))] = 1
    if not np.array_equal(removal, wanted):
        raise ArithmeticError("Removal fails the unique-preimage check")
    wanted.fill(0)
    for sign in (-1, 1):
        wanted[patterns.index((sign, 0)), patterns.index((0, sign))] = 1
    if not np.array_equal(transport, wanted):
        raise ArithmeticError("Transport fails the unique-preimage check")


def certify(ring):
    """Give each qutrit basis vector a path in the jump-word span over F_p.

    Sorting the gauged target by adjacent comparators leaves binom(L,n) times
    the sorted word. Swaps then reach every binary word. Reverse the recorded
    forward R or T steps to obtain every other word using only the adjoints.
    """
    _binary_gates()
    cfg, codes, powers = ring.configs, ring.codes, ring.powers
    d, length = cfg.shape
    n = length // 2
    if comb(length, n) % PRIME == 0:
        raise ArithmeticError("Sorted tower has zero coefficient modulo the certificate prime")
    zeros = (cfg == 0).sum(axis=1)
    dimension = sum(comb(length, 2 * k) * comb(length - 2 * k, n - k) for k in range(n + 1))
    if d != dimension or np.any(zeros % 2) or len(np.unique(codes)) != d:
        raise ArithmeticError("Incomplete or inconsistent central sector")
    binary = cfg[zeros == 0].copy()
    phase = 1 - 2 * ((binary[:, 1::2] == 1).sum(axis=1) % 2)
    np.testing.assert_allclose(phase * ring.target[zeros == 0] * np.sqrt(comb(length, n)), 1)
    for stop in range(length - 1, 0, -1):
        for i in range(stop):
            a, b = binary[:, i].copy(), binary[:, i + 1].copy()
            binary[:, i], binary[:, i + 1] = np.minimum(a, b), np.maximum(a, b)
    if len(binary) != comb(length, n) or not np.all(binary == np.r_[-np.ones(n), np.ones(n)]):
        raise ArithmeticError("Comparator network failed to isolate the binary root")
    ids = np.flatnonzero(zeros)
    first = (cfg == 0).argmax(axis=1)
    i = first[ids]
    if np.any(i + 1 >= length):
        raise ArithmeticError("An unpaired final zero cannot be moved")
    delta = powers[i] - powers[i + 1]
    neighbor = cfg[ids, i + 1]
    # 00 -> +- eliminates two zeros. Otherwise 0s -> s0 advances the first zero.
    parent = ring.row[codes[ids] + np.where(neighbor == 0, 1, neighbor) * delta]
    if np.any(parent < 0) or not np.all(
        np.where(
            neighbor == 0,
            zeros[parent] == zeros[ids] - 2,
            (zeros[parent] == zeros[ids]) & (first[parent] == i + 1),
        )
    ):
        raise ArithmeticError("Invalid path from a zero-containing word to the binary shell")
    return ids.astype(np.int32), parent, dimension


def first_click_bounds(ring, probe, epsilon, kappa, times):
    """Unconditional loss for a drive and joint Hermitian dark projectors.

    Each first click has zero target population. For the remaining time s,
    dF/ds <= 2 |epsilon| ||W psi|| sqrt(F). Integrating bounds the return
    by epsilon² ||W psi||² s², including all subsequent clicks.
    """
    w, psi = ring.probes[probe], ring.target
    source_sq = float(np.linalg.norm(w @ psi) ** 2)
    generator = -1j * (ring.h + epsilon * w) - 0.5 * kappa * ring.count
    state = psi.astype(complex)
    last = 0.0
    for time in times:
        if time < last:
            raise ValueError("Expected increasing sample times")
        if time > last:
            state = expm_multiply((time - last) * generator, state)
        last = time
        clicked = 1 - np.vdot(state, state).real
        no_click_f = abs(np.vdot(psi, state)) ** 2
        if not -TOL <= clicked <= 1 + TOL or no_click_f > 1 - clicked + TOL:
            raise ArithmeticError("No-click norm or projector weight outside physical limits")
        p = float(np.clip(clicked, 0, 1)) if kappa else 0.0
        if not kappa and abs(clicked) > TOL:
            raise ArithmeticError("Unitary reference changed the state norm")
        upper = max(0.0, 1 - no_click_f)
        yield dict(
            time=time,
            loss_lower=max(0.0, upper - p * min(1.0, epsilon**2 * source_sq * time**2)),
            loss_upper=upper,
            first_click_probability=p,
            source_norm_squared=source_sq,
        )


def record(out, length, *, recovery=False):
    start = perf_counter()
    d = sum(
        comb(length, 2 * i) * comb(length - 2 * i, length // 2 - i) for i in range(length // 2 + 1)
    )
    headroom = available_bytes()
    estimate = int(d * (2048 + 128 * length) + 3**length * 4)
    labels = dict(
        model="spin_one_xy",
        length=length,
        n=length // 2,
        total_sz=0,
        dimension=d,
        boundary="periodic",
        arm="baseline",
        case="large_central",
    )
    if headroom is not None and estimate > headroom:
        limited = dict(
            status="resource_limit",
            reason="Estimated central-ring workspace exceeds available memory",
            estimated_bytes=estimate,
            available_bytes=headroom,
        )
        out.row("spin_central_bounds", **labels, **limited)
        out.row("spin_case_status", **labels, **limited)
        if recovery:
            omitted = dict(labels, case="central_defect_recovery")
            out.row("spin_central_recovery", **omitted, **limited)
            out.row("spin_case_status", **omitted, **limited)
        return
    ring = build_ring(length)
    ids, parent, rank = certify(ring)
    prefix = f"central_ring_L{length}"
    for field, value in (
        ("base3_codes", ring.codes),
        ("tower", ring.target),
        ("zero_rows", ids),
        ("parent_rows", parent),
    ):
        out.witness(f"{prefix}_{field}", value)
    out.row(
        "spin_tower_certificates",
        **labels,
        family="full",
        method="constructive_mod_prime",
        kind="jump_only",
        status="certified",
        rank=rank,
        prime=PRIME,
        witness_key=prefix,
        independent_basis_words=rank,
        target_dimension=1,
        global_attraction=True,
        target_invariant=True,
        jump_rates=1.0,
        operator_scale=[2, 2, 1, 1],
        basis_encoding="lexicographic base 3, m+1, site zero most significant",
        ordered_nearest_pairs=[(i, (i + 1) % length) for i in range(length)],
        nearest_exchange=1.0,
        d_z_by_site=[ANISOTROPY] * length,
        expected_energy=ANISOTROPY * length,
        sorted_tower_coefficient=comb(length, length // 2) % PRIME,
        h_hash=array_hash(ring.h),
        target_hash=array_hash(ring.target),
        basis_hash=array_hash(ring.configs),
        summed_monitor_hash=array_hash(ring.count),
        energy=ANISOTROPY * length,
        eigen_residual=np.linalg.norm(ring.h @ ring.target - ANISOTROPY * length * ring.target),
        monitor_residual=np.linalg.norm(ring.count @ ring.target),
    )
    epsilon = 0.05
    # This finite-time interval uses one vector, including for the 616,227-state ring.
    for probe in ring.probes:
        times = (0.0, 0.5, 1.0)
        baseline = list(first_click_bounds(ring, probe, epsilon, 0, times))
        for kappa in (0, 8):
            rows = first_click_bounds(ring, probe, epsilon, kappa, times) if kappa else baseline
            for row, base in zip(rows, baseline, strict=True):
                ref = base["loss_upper"]
                out.row(
                    "spin_central_bounds",
                    **labels,
                    status="bounded",
                    probe=probe,
                    epsilon=epsilon,
                    kappa=kappa,
                    schedule="joint" if kappa else "none",
                    unmonitored_loss=ref,
                    relative_lower=row["loss_lower"] / ref if ref > TOL else None,
                    relative_upper=row["loss_upper"] / ref if ref > TOL else None,
                    elapsed_s=perf_counter() - start,
                    estimated_bytes=estimate,
                    **row,
                )
    if recovery:
        from .spin_deformation_central_recovery import record as record_recovery

        record_recovery(out, ring)
