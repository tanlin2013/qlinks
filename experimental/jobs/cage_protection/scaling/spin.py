"""Compare the same spin controls at fixed times on two periodic sequences."""

from __future__ import annotations

import numpy as np

from ..spin_deformation_central import PRIME, build_ring, certify, first_click_bounds
from ..spin_deformation_model import build_sector
from ..spin_deformation_rank import certify as modular_rank
from ..spin_deformation_recovery import TIMES, TOL, crossings, initial_states
from ..spin_deformation_solver import MAX_DENSITY_DIM, curve, worst_case
from ..spin_dynamics import obstruction
from .spin_rules import record_rules

MAX_RELAXATION_LENGTH = 8
EPSILON = 0.05
KAPPA = 8.0
DRIVE_TIMES = np.arange(11) / 10
PROBES = {"kinetic": "gradient", "potential": "shell_defect"}


def _rank(out, fields, ring, sector):
    """A full adjoint jump span proves attraction without a speed guarantee."""
    if ring is not None:
        ids, parent, rank = certify(ring)
        out.witness(fields["case"] + "_base3_codes", ring.codes)
        out.witness(fields["case"] + "_zero_rows", ids)
        out.witness(fields["case"] + "_parents", parent)
        method, prime = "constructive_mod_prime", PRIME
    else:
        report, witness = modular_rank(sector, sector.hamiltonian, "full", include_generator=False)
        rank, method, prime = report["rank"], report["method"], report["prime"]
        out.witness(fields["case"] + "_pivots", witness["pivot_order"])
    if rank != fields["dimension"]:
        raise ArithmeticError("The four-channel jump-only certificate failed")
    out.row(
        "size_coverage",
        **fields,
        experiment="jump_only_rank",
        method=method,
        status="complete",
        prime=prime,
        rank=rank,
    )


def _relaxation(out, fields, sector):
    starts, words, _ = initial_states(sector)
    cases = [
        ("preparation", "binary_product", starts["binary_product"]),
        *(("recovery", label, sector.sources[key]) for key, label in PROBES.items()),
    ]
    if "spectator" in starts:
        spectator, _ = obstruction(sector)
        cases.append(("preparation", "spectator", spectator))
        out.row(
            "size_coverage",
            **fields,
            experiment="obstruction",
            method="bare_pump_spectator",
            status="complete",
        )
    methods = set()
    exact_inputs = []
    for index, (experiment, probe, initial) in enumerate(cases):
        protocols = (
            {"off": (), "full": sector.preparation}
            if experiment == "preparation"
            else {"pump_off": (), "pump_on": sector.preparation}
        )
        if probe == "spectator":
            protocols["bare"] = sector.pumps
        for protocol, jumps in protocols.items():
            # Independent streams depend only on the case and the selected input.
            seed = np.random.SeedSequence(
                [fields["seed"], sector.length, sector.n, index]
            ).generate_state(1)[0]
            rows = curve(
                sector,
                sector.hamiltonian,
                jumps,
                initial,
                TIMES,
                seed=int(seed),
                trajectories=64,
                check_step=sector.length == 4,
            )
            methods.add((experiment, rows[0]["solver"]))
            weights = np.array([r["weight"] for r in rows])
            sampled = bool(rows[0]["n_trajectories"])
            if not sampled:
                if not jumps or protocol == "bare":
                    np.testing.assert_allclose(weights, weights[0], atol=TOL, rtol=0)
                if np.any(np.diff(weights) < -TOL):
                    raise ArithmeticError("Exact target population decreased with a dark pump")
                if protocol in ("full", "pump_on"):
                    exact_inputs.append(weights)
            passage = crossings(weights, TIMES)
            if sampled:
                passage["first_lower_ci_crossing_time"] = crossings(
                    weights - [r["weight_ci95"] for r in rows], TIMES
                )["first_crossing_time"]
            for row in rows:
                out.row(
                    "size_curves",
                    **fields,
                    experiment=experiment,
                    probe=probe,
                    protocol=protocol,
                    method=row.pop("solver"),
                    time=row.pop("time"),
                    input_scope="selected",
                    initial="normalized_image" if experiment == "recovery" else probe,
                    initial_word=words.get(probe),
                    source_bond=sector.test_bond if experiment == "recovery" else None,
                    checks=len(jumps),
                    rate_per_check=float(bool(jumps)),
                    gamma=float(bool(jumps)),
                    trajectory_seed=row.pop("seed"),
                    target_population=row.pop("weight"),
                    ci95_half_width=row.pop("weight_ci95"),
                    **passage,
                    **row,
                )

    if len(sector.target) <= 32:
        # No minimization over the selected inputs can replace this spectrum.
        for protocol, jumps in (("full", sector.preparation), ("off", ())):
            low = worst_case(sector, sector.hamiltonian, jumps, TIMES)
            if protocol == "full" and np.any(low > np.min(exact_inputs, axis=0) + TOL):
                raise ArithmeticError("Worst-case population exceeds a selected input")
            if protocol == "off":
                np.testing.assert_allclose(low, 0, atol=TOL, rtol=0)
            passage = crossings(low, TIMES)
            for time, weight in zip(TIMES, low, strict=True):
                out.row(
                    "size_curves",
                    **fields,
                    experiment="preparation",
                    probe="worst_case",
                    protocol=protocol,
                    method="adjoint_effect_minimum",
                    time=time,
                    input_scope="all_states",
                    checks=len(jumps),
                    rate_per_check=float(bool(jumps)),
                    gamma=float(bool(jumps)),
                    target_population=weight,
                    **passage,
                )
        methods.add(("preparation", "adjoint_effect_minimum"))
    for experiment, method in sorted(methods):
        out.row("size_coverage", **fields, experiment=experiment, method=method, status="complete")


def _monitor(out, fields, sector, ring):
    """Enclose unconditional loss and test the enclosure against small exact dynamics."""
    exact = sector is not None and len(sector.target) <= MAX_DENSITY_DIM
    if not exact and ring is None:
        raise ValueError("One-excitation sequence exceeds the exact density cutoff")
    for key, probe in PROBES.items():
        baseline = []
        for protocol, kappa in (("monitor_off", 0.0), ("monitor_on", KAPPA)):
            if ring is not None:
                bounds = list(first_click_bounds(ring, key, EPSILON, kappa, DRIVE_TIMES))
            if exact:
                jumps = [np.sqrt(kappa) * q for q in sector.monitors] if kappa else ()
                rows = curve(
                    sector,
                    sector.hamiltonian + EPSILON * sector.probes[key],
                    jumps,
                    sector.target,
                    DRIVE_TIMES,
                    method="exact",
                    check_step=sector.length == 4,
                )
            for i, time in enumerate(DRIVE_TIMES):
                row = rows[i] if exact else {}
                loss = 1 - row["weight"] if exact else None
                interval = {}
                if ring is not None:
                    interval = bounds[i]
                    lo, hi = interval["loss_lower"], interval["loss_upper"]
                    interval.update(target_lower=1 - hi, target_upper=1 - lo)
                    if exact and not lo - 1e-10 <= loss <= hi + 1e-10:
                        raise ArithmeticError("First-click interval excludes exact driven loss")
                    if kappa == 0 and not exact:
                        loss = hi
                if not kappa:
                    baseline.append(loss)
                out.row(
                    "size_curves",
                    **fields,
                    experiment="monitoring",
                    probe=probe,
                    protocol=protocol,
                    method=row.get(
                        "solver", "first_click_interval" if kappa else "unitary_vector_exponential"
                    ),
                    initial="tower",
                    source_bond=(0, 1),
                    kappa=kappa,
                    epsilon=EPSILON,
                    rate_per_check=kappa,
                    checks=2 * fields["length"] if kappa else 0,
                    target_population=1 - loss if loss is not None else None,
                    loss=loss,
                    matched_unmonitored_loss=baseline[i],
                    **{**interval, "time": time},
                    **{
                        k: row[k]
                        for k in ("trace_error", "hermiticity_error", "min_eigenvalue")
                        if k in row
                    },
                )
    methods = ["sparse_density_exponential" if exact else "unitary_vector_exponential"]
    if ring is not None:
        methods.append("first_click_interval")
    for method in methods:
        out.row(
            "size_coverage",
            **fields,
            experiment="monitoring",
            method=method,
            status="complete",
            benchmarked_against_density=exact and method == "first_click_interval",
        )


def run(out, case):
    """Vary length with the filling or the number of plus spins held fixed."""
    if case.sequence not in ("spin_central", "spin_n1"):
        raise ValueError(f"Unsupported physical spin sequence {case.sequence!r}")
    central = case.sequence == "spin_central"
    n = case.length // 2 if central else 1
    ring = build_ring(case.length) if central else None
    sector = (
        None
        if central and case.length > MAX_RELAXATION_LENGTH
        else build_sector(case.length, n, "periodic")
    )
    if ring is not None and sector is not None:
        np.testing.assert_array_equal(sector.configs, ring.configs)
        np.testing.assert_allclose(sector.target, ring.target, atol=1e-10, rtol=0)
        for a, b in [
            (sector.hamiltonian, ring.h),
            (sum(sector.monitors), ring.count),
            *((sector.probes[key], ring.probes[key]) for key in PROBES),
        ]:
            if np.max(abs((a - b).data), initial=0) > 1e-10:
                raise ArithmeticError("Native and base-three spin constructions disagree")
    source = sector if sector is not None else ring
    fields = dict(
        **case.fields,
        n=n,
        boundary="periodic",
        dimension=len(source.target),
        total_sz=2 * n - case.length,
        target_dimension=1,
    )
    record_rules(out, case, source, monitor_rate=KAPPA)
    out.row(
        "size_coverage",
        **fields,
        experiment="local_rules",
        method="translated_matrix_elements",
        status="complete",
    )
    _rank(out, fields, ring, sector)
    if sector is None:
        for experiment in ("preparation", "recovery"):
            out.row(
                "size_coverage",
                **fields,
                experiment=experiment,
                method="stratified_quantum_jumps",
                status="not_requested",
                reason=f"Full relaxation curves stop at L={MAX_RELAXATION_LENGTH} at half filling",
            )
    else:
        _relaxation(out, fields, sector)
    _monitor(out, fields, sector, ring)
