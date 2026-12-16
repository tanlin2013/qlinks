"""Short-time recovery of the central ring under the four local preparation jumps."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy import sparse

from .results import array_hash
from .spin_deformation_solver import curve
from .spin_dynamics import TOL, _bond_operators
from .strips import available_bytes

TIMES = (0.0, 0.5, 1.0, 2.0, 5.0)
TRAJECTORIES = 32


def full_jumps(ring):
    """Embed local matrix units by updating the two base-three digits."""
    patterns, local = _bond_operators()
    configs, codes = ring.configs, ring.codes
    size = len(codes)
    jumps = []
    for i in range(ring.length):
        j = (i + 1) % ring.length
        pair = 3 * (configs[:, i] + 1) + (configs[:, j] + 1)
        inputs = [np.flatnonzero(pair == k).astype(np.int32) for k in range(len(patterns))]
        for op in local:
            dst, src, values = [], [], []
            for end, start in zip(*np.nonzero(op), strict=True):
                left, right = patterns[start]
                nxt_left, nxt_right = patterns[end]
                delta = (nxt_left - left) * ring.powers[i] + (nxt_right - right) * ring.powers[j]
                columns = inputs[start]
                rows = ring.row[codes[columns] + delta]
                if np.any(rows < 0):
                    raise ArithmeticError("Bond replacement left the magnetization sector")
                src.append(columns)
                dst.append(rows)
                values.append(np.full(len(rows), op[end, start]))
            jumps.append(
                sparse.csr_array(
                    (np.concatenate(values), (np.concatenate(dst), np.concatenate(src))),
                    shape=(size, size),
                )
            )
    return tuple(jumps)


def _budget(length, size):
    # The initial no-click history, its refined copy and up to two successive
    # ordinary histories can coexist. DOP853 retains seven interpolation vectors
    # per accepted step, an endpoint and returned states. Budget ten complex
    # vectors for each step of each history and enforce this cap inside SciPy.
    # Fixed allowance covers CSR assembly, the stacked jump images, the
    # small-rank observable QR, Runge-Kutta stages and temporary vector copies.
    headroom = available_bytes()
    planning = 32 * (1 << 30)
    budget = int(0.75 * (planning if headroom is None else min(headroom, planning)))
    fixed = (1 << 28) + 16 * (size + 1) * (64 * length + 256)
    per_step = 4 * 10 * 16 * (size + 1)
    return dict(
        available_bytes=headroom,
        incremental_budget_bytes=budget,
        fixed_workspace_allowance_bytes=fixed,
        incremental_bytes_per_history_step=per_step,
        max_history_steps=max(0, (budget - fixed) // per_step),
    )


def record(out, ring):
    """Run 32 trajectories from the normalized two-zero defect up to t=5."""
    start = perf_counter()
    length, dimension = ring.length, len(ring.target)
    seed = 1234 + length
    budget = _budget(length, dimension)
    labels = dict(
        model="spin_one_xy",
        case="central_defect_recovery",
        length=length,
        n=length // 2,
        total_sz=0,
        dimension=dimension,
        boundary="periodic",
        arm="baseline",
        protocol="full",
        probe="potential",
        initial="normalized_image",
        test_bond=(0, 1),
        rate_per_channel=1.0,
        jump_count=4 * length,
        **budget,
    )

    def limit(reason):
        out.row(
            "spin_central_recovery",
            **labels,
            status="resource_limit",
            reason=reason,
            requested_trajectories=TRAJECTORIES,
            elapsed_s=perf_counter() - start,
        )
        out.row(
            "spin_case_status",
            phase="central_defect_recovery",
            length=length,
            n=length // 2,
            boundary="periodic",
            status="resource_limit",
            reason=reason,
        )

    if not budget["max_history_steps"]:
        limit("Insufficient free memory for sparse operators and ODE workspace")
        return
    try:
        jumps = full_jumps(ring)
        source = ring.probes["potential"] @ ring.target
        zero = (ring.configs == 0).sum(axis=1)
        norm_sq = float(np.vdot(source, source).real)
        np.testing.assert_allclose(norm_sq, length / (2 * (length - 1)), rtol=0, atol=TOL)
        source = source / np.sqrt(norm_sq)
        if (
            abs(np.vdot(ring.target, source)) > TOL
            or np.linalg.norm((zero - 2) * source) > TOL
            or max(np.linalg.norm(j @ ring.target) for j in jumps) > TOL
        ):
            raise ArithmeticError("Invalid normalized two-zero source or non-dark target")
        # Gamma = 2 sum P_b + N_0; ring.count = sum P_b + N_0.
        effect = sum(j.conj().T @ j for j in jumps)
        diff = effect - 2 * ring.count + sparse.diags_array(zero, format="csr", dtype=float)
        residual = sparse.linalg.norm(diff)
        if residual > TOL:
            raise ArithmeticError(f"Full preparation counting-effect residual {residual}")
        key = f"central_defect_L{length}"
        out.metadata(
            key,
            dict(
                times=TIMES,
                trajectories=TRAJECTORIES,
                seed=seed,
                **labels,
                source_norm_squared=norm_sq,
                effect_residual=residual,
                h_hash=array_hash(ring.h),
                basis_hash=array_hash(ring.configs),
                target_hash=array_hash(ring.target),
                source_hash=array_hash(source),
                ordered_jump_hashes=[array_hash(j) for j in jumps],
                generator="unit-rate D[J] for D, Pb, R, T on each oriented bond",
            ),
        )
        out.witness(key + "_source", source)
        rows = curve(
            ring,
            ring.h,
            jumps,
            source,
            TIMES,
            seed=seed,
            trajectories=TRAJECTORIES,
            method="trajectories",
            max_history_steps=budget["max_history_steps"],
        )
    except MemoryError as exc:
        limit(str(exc) or "Allocation failed")
        return
    for row in rows:
        out.row(
            "spin_central_recovery",
            **labels,
            **row,
            status="complete",
            target_weight=row["weight"],
            regained_fraction=row["weight"],
            elapsed_s=perf_counter() - start,
        )
