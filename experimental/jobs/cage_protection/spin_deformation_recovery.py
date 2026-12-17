"""Preparation of a tower state and recovery after a local disturbance.

Each row contains an unconditioned target weight. First passage means the
first *observed* crossing on the reported time grid. Exact worst-case weights
are the minimum eigenvalues of the adjoint-evolved target projector.
"""

from __future__ import annotations

import resource
import sys
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from itertools import product
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import expm_multiply
from scipy.stats import t as student_t

from .results import array_hash
from .spin_deformation_solver import curve, worst_case

TOL = 2e-8
THRESHOLD = 0.99
TIMES = np.arange(41) / 2
SEED = 1234


@dataclass(frozen=True)
class Case:
    length: int
    n: int
    boundary: str
    arm: str


def cases(profile):
    """The production and smoke grids use the same sector and arm labels."""
    if profile not in ("smoke", "server"):
        raise ValueError(f"Unknown profile {profile!r}")
    server = profile == "server"
    preparation = set()
    recovery = set()
    for length, bc in product((4, 6, 8) if server else (4,), ("open", "periodic")):
        for arm in ("baseline", "inhom_plus"):
            preparation.add(Case(length, length // 2, bc, arm))
        if server and length in (4, 6):
            preparation.add(Case(length, length // 2, bc, "incompatible"))
        if server and (length == 6 or (length == 8 and bc == "periodic")):
            preparation.add(Case(length, length // 2, bc, "extra_plus"))
    for length in (4, 6, 8, 10, 12, 14) if server else ():
        for arm in ("baseline", "inhom_plus"):
            preparation.add(Case(length, 1, "periodic", arm))
    recovery.add(Case(4, 2, "periodic", "baseline"))
    if server:
        for length, bc in ((6, "open"), (6, "periodic"), (8, "periodic")):
            recovery.add(Case(length, length // 2, bc, "baseline"))
            if length == 6:
                recovery.add(Case(length, length // 2, bc, "inhom_plus"))
        for length in (4, 8, 12):
            recovery.add(Case(length, 1, "periodic", "baseline"))
    return preparation, recovery


def _seed(*fields):
    token = "/".join(map(str, (SEED, *fields))).encode()
    return int.from_bytes(sha256(token).digest()[:4], "little")


def initial_states(sector):
    """Deterministic basis words and a single fixed complex Haar start per sector."""
    cfg = sector.configs
    if not 0 < sector.n < sector.length:
        raise ValueError("This start grid requires an interior rung")
    zeros = (cfg == 0).sum(axis=1)
    # Use the lexicographically first binary word and first two-zero word.
    # These choices are independent of Hamiltonian and sector enumeration order.
    order = np.lexsort(cfg[:, ::-1].T)
    starts, words = {}, {}
    for label, count in (("binary_product", 0), ("zero_product", 2)):
        i = order[zeros[order] == count][0]
        v = np.zeros(len(cfg), complex)
        v[i] = 1
        starts[label], words[label] = v, cfg[i].tolist()
    seed = _seed(sector.length, sector.n, sector.boundary, "initial")
    rng = np.random.default_rng(seed)
    v = rng.normal(size=len(cfg)) + 1j * rng.normal(size=len(cfg))
    starts["seeded"] = v / np.linalg.norm(v)
    if (sector.length, sector.n, sector.boundary) == (4, 2, "periodic"):
        v = sum((-1) ** s * np.all(cfg == np.roll([0, 1, 0, -1], s), axis=1) for s in range(4)) / 2
        np.testing.assert_allclose(np.linalg.norm(v), 1, atol=1e-12)
        starts["spectator"] = v
    return starts, words, seed


def _trap(sector):
    v = np.arange(len(sector.target))
    occupied = v[abs(sector.target) > 0]
    initial = np.zeros(len(v), complex)
    i, j = occupied[:2]
    initial[i], initial[j] = sector.target[j].conj(), -sector.target[i].conj()
    return initial / np.linalg.norm(initial)


def crossings(weights, times):
    """Right-censor a threshold if the reported trajectory never reaches it."""
    hits = np.flatnonzero(np.asarray(weights) >= THRESHOLD)
    return dict(
        threshold=THRESHOLD,
        first_crossing_time=float(times[hits[0]]) if len(hits) else None,
        right_censored=not len(hits),
        censor_time=None if len(hits) else float(times[-1]),
    )


def _record(out, table, rows, labels, *, compatible=True, conserved=False, expected=None):
    w = np.array([r["weight"] for r in rows])
    t = np.array([r["time"] for r in rows])
    half = np.array([r.get("weight_ci95", 0.0) for r in rows])
    sampled = any(r.get("n_trajectories", 0) for r in rows)
    # A compatible, dark family has nonnegative ensemble return rate. A
    # noisy point estimate may decrease, so preserve its statistical test.
    if not sampled and compatible and np.min(np.diff(w)) < -TOL:
        raise ArithmeticError("Compatible dynamics decreased exact target population")
    # For a target-dark family the generator return observable is positive
    # on each state, including the component states of a trajectory mixture.
    derivatives = [r["d_weight_dt"] for r in rows if "d_weight_dt" in r]
    if compatible and derivatives and min(derivatives) < -TOL:
        raise ArithmeticError("Negative generator return rate in a compatible case")
    if conserved and not sampled:
        np.testing.assert_allclose(w, w[0], atol=TOL, rtol=0)
    if expected is not None:
        np.testing.assert_allclose(w, expected, atol=TOL, rtol=0)
    passage = crossings(w, t)
    if sampled:
        passage["crossing_estimator"] = "first point estimate at or above threshold"
        bounds = crossings(w - half, t)
        passage["first_lower_ci_crossing_time"] = bounds["first_crossing_time"]
    for i, row in enumerate(rows):
        row = dict(row)
        ntraj = row.get("n_trajectories", 0)
        ci = half[i]
        zero = row.get("zero_count")
        zero_ci = row.get("zero_count_ci95", 0.0)
        out.row(
            table,
            **labels,
            **row,
            **passage,
            target_weight=w[i],
            mean_zero_count=zero,
            zero_count_ci95_low=None if zero is None else zero - zero_ci,
            zero_count_ci95_high=None if zero is None else zero + zero_ci,
            ci95_low=w[i] - ci,
            ci95_high=w[i] + ci,
            standard_error=ci / student_t.ppf(0.975, ntraj - 1) if ntraj > 1 else 0.0,
            regained_fraction=(w[i] - w[0]) / (1 - w[0]) if 1 - w[0] > TOL else None,
            expected_weight=None if expected is None else expected[i],
            observed_decrease=i > 0 and w[i] < w[i - 1] - TOL,
            compatible=compatible,
            observable_scope="retention_with_drive" if not compatible else "relaxation",
        )


def _labels(sector, arm, protocol, initial, **kw):
    return dict(
        length=sector.length,
        n=sector.n,
        total_sz=2 * sector.n - sector.length,
        dimension=len(sector.target),
        boundary=sector.boundary,
        arm=arm,
        protocol=protocol,
        initial=initial,
        rate_per_channel=float(protocol != "off"),
        **kw,
    )


def _curve(sector, h, jumps, initial, labels, times=TIMES):
    seed = _seed(
        *(labels[k] for k in ("length", "n", "boundary", "arm", "protocol", "initial")),
        labels.get("probe", ""),
    )
    return curve(
        sector,
        h,
        jumps,
        initial,
        times,
        seed=seed,
        trajectories=64,
        check_step=sector.length <= 4
        and labels["initial"] in ("binary_product", "normalized_image"),
    )


def _groups(s):
    """All protocol names refer to dimensionless jumps at unit rate per check."""
    return {
        "full": s.preparation,
        "bare": s.pumps,
        "kinetic": s.kinetic_jumps,
        "potential": s.shell_jumps,
        "joint_monitors_matched": (*s.bond_monitors, *(s.site_monitors[i] for i, j in s.bonds)),
        "joint_monitors": s.monitors,
        "off": (),
    }


def _key(s):
    return f"spin_curves_{s.length}_{s.n}_{s.boundary}"


def _save_starts(out, sector):
    starts, words, state_seed = initial_states(sector)
    key = _key(sector)
    for name, vector in starts.items():
        out.witness(key + "_" + name, vector)
    out.metadata(
        key,
        dict(
            keys={name: key + "_" + name for name in starts},
            words=words,
            seed=state_seed,
            basis_hash=array_hash(sector.configs),
            target_hash=array_hash(sector.target),
        ),
    )
    return starts


def _safe(out, failures, labels, action):
    start = perf_counter()
    try:
        value = action()
    except (
        ValueError,
        RuntimeError,
        ArithmeticError,
        AssertionError,
        MemoryError,
        np.linalg.LinAlgError,
    ) as exc:
        info = dict(
            **labels,
            status="resource_limited" if isinstance(exc, MemoryError) else "failed",
            exception=type(exc).__name__,
            message=str(exc),
        )
        failures.append(info)
        print(f"Spin curves: {info}", flush=True)
        value = None
    else:
        info = dict(**labels, status="complete")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out.row(
        "spin_case_status",
        **info,
        elapsed_s=perf_counter() - start,
        process_peak_rss_bytes=rss if sys.platform == "darwin" else 1024 * rss,
    )
    return value


def _preparation(out, sector, case, h, starts, failures):
    families = _groups(sector)
    ring4 = (case.length, case.n, case.boundary) == (4, 2, "periodic")
    central = case.n == case.length // 2
    standard = [("full", starts)]
    if case.arm == "incompatible":
        standard = [("full", {**starts, "target": sector.target})]
    elif case.arm in ("baseline", "inhom_plus") and central and case.length <= 6:
        # Spectator comparison against the unchanged uniform-ring start. No
        # stationarity is assumed once the Hamiltonian or boundary changes.
        subset = {
            name: starts[name]
            for name in ("binary_product", "zero_product", "spectator")
            if name in starts
        }
        standard += [(label, subset) for label in ("bare", "potential")]
    for protocol, selected in standard:
        paths = {}
        family = families[protocol]
        for name, initial in selected.items():
            labels = _labels(sector, case.arm, protocol, name, probe="")

            def evolve_and_record(initial=initial, labels=labels, family=family, protocol=protocol):
                rows = _curve(sector, h, family, initial, labels)
                if ring4 and case.arm == "baseline" and labels["initial"] == "spectator":
                    w = {r["time"]: r["weight"] for r in rows}
                    if protocol == "bare":
                        np.testing.assert_allclose(list(w.values()), 0, atol=TOL, rtol=0)
                    elif protocol == "full":
                        np.testing.assert_allclose(
                            [w[10], w[20]], [0.95871, 0.99889], atol=5e-6, rtol=0
                        )
                _record(
                    out,
                    "spin_preparation_deformation",
                    rows,
                    labels,
                    compatible=case.arm != "incompatible",
                )
                return rows

            rows = _safe(out, failures, {**labels, "experiment": "preparation"}, evolve_and_record)
            if rows:
                paths[name] = rows
        if len(paths) >= 2:
            # A minimum across MC estimates can be biased. The sample minimum
            # is reported only where the underlying individual curves are exact.
            exact = all(r["n_trajectories"] == 0 for path in paths.values() for r in path)
            if exact:
                names = list(paths)
                weights = np.vstack([[r["weight"] for r in paths[n]] for n in names])
                rows = [
                    dict(
                        time=t,
                        weight=weights[j, i],
                        solver="minimum_over_reported_starts",
                        minimizing_start=names[j],
                    )
                    for i, (t, j) in enumerate(zip(TIMES, weights.argmin(axis=0), strict=True))
                ]
                labels = _labels(sector, case.arm, protocol, "sampled_minimum", probe="")
                _record(
                    out,
                    "spin_preparation_deformation",
                    rows,
                    labels,
                    compatible=case.arm != "incompatible",
                )
            if exact and case.length == 4:
                labels = _labels(sector, case.arm, protocol, "worst_case", probe="")

                def envelope(family=family, weights=weights, labels=labels):
                    low = worst_case(sector, h, family, TIMES)
                    if np.any(low > weights.min(axis=0) + TOL):
                        raise ArithmeticError("Global minimum exceeds an observed start")
                    rows = [
                        dict(time=t, weight=w, solver="adjoint_effect_minimum")
                        for t, w in zip(TIMES, low, strict=True)
                    ]
                    _record(
                        out,
                        "spin_preparation_deformation",
                        rows,
                        labels,
                        compatible=case.arm != "incompatible",
                    )

                _safe(out, failures, {**labels, "experiment": "preparation"}, envelope)


def _inputs(out, sector, *, pulses):
    inputs = {}
    for code, probe in (("kinetic", "gradient"), ("potential", "shell_defect")):
        initial = sector.sources[code]
        inputs[(probe, "normalized_image")] = initial
        if pulses:
            perturbed = expm_multiply(-1j * np.pi / 2 * sector.probes[code], sector.target)
            inputs[(probe, "finite_pulse")] = perturbed
    for (probe, source), initial in inputs.items():
        np.testing.assert_allclose(np.linalg.norm(initial), 1, atol=1e-12)
        out.witness(f"{_key(sector)}_{probe}_{source}", initial)
    return inputs


def _post_error(out, sector, case, h, inputs, failures):
    groups = _groups(sector)
    schedules = ["off", "kinetic", "potential", "full", "joint_monitors"]
    if sector.boundary == "open":
        schedules.append("joint_monitors_matched")
    for (probe, name), initial in inputs.items():
        for protocol in schedules:
            labels = _labels(
                sector,
                case.arm,
                protocol,
                name,
                probe=probe,
                drive_bond=sector.test_bond,
                pulse_angle=np.pi / 2 if name == "finite_pulse" else None,
                monitor_schedule={
                    "joint_monitors": "bright_all_and_shell_all_sites",
                    "joint_monitors_matched": "bright_all_and_shell_left_endpoints",
                }.get(protocol, ""),
            )

            def one(protocol=protocol, labels=labels, initial=initial):
                rows = _curve(sector, h, groups[protocol], initial, labels)
                conserved = protocol in ("off", "joint_monitors", "joint_monitors_matched")
                if conserved:
                    # Every jump is Hermitian and kills the target. H preserves
                    # the same ray, hence the generator annihilates its projector.
                    for r in rows:
                        if abs(r["d_weight_dt"]) > TOL:
                            raise ArithmeticError(
                                "Target drift under monitor-only or free evolution"
                            )
                _record(out, "spin_shell_recovery", rows, labels, conserved=conserved)

            _safe(out, failures, {**labels, "experiment": "recovery"}, one)


def _calibrations(out, sector, h, inputs, failures):
    n, length = sector.n, sector.length
    p = n * (length - n) / (length * (length - 1))
    for code, probe in (("kinetic", "gradient"), ("potential", "shell_defect")):
        for destination, protocol in (("dark", "matched_reset"), ("product", "product_reset")):
            labels = _labels(
                sector,
                "h_off",
                protocol,
                "normalized_image",
                probe=probe,
                drive_bond=sector.test_bond,
                channels=1,
            )
            jump = sector.reset_jumps[code][destination]
            # For b -> |+->, each jump places half of its population back
            # into b. Repeated jumps halve the decay exponent. For 00 -> |+->,
            # the product output is orthogonal to 00, halving the plateau.
            decay = 0.5 if (code, destination) == ("kinetic", "product") else 1.0
            plateau = p if (code, destination) == ("potential", "product") else 2 * p
            expected = plateau * -np.expm1(-decay * TIMES)

            def one(jump=jump, labels=labels, expected=expected, probe=probe):
                rows = _curve(sector, h, (jump,), inputs[probe, "normalized_image"], labels)
                _record(out, "spin_shell_recovery", rows, labels, expected=expected)
                residual = max(abs(r["weight"] - w) for r, w in zip(rows, expected, strict=True))
                out.row(
                    "spin_control_checks",
                    **labels,
                    check="single_reset_time_trace",
                    max_abs_error=residual,
                    tolerance=TOL,
                )

            _safe(out, failures, {**labels, "experiment": "recovery"}, one)
    trap = _trap(sector)
    labels = _labels(sector, "h_off", "potential", "binary_trap", probe="")

    def trapped():
        jumps = _groups(sector)["potential"]
        np.testing.assert_allclose(np.vdot(sector.target, trap), 0, atol=1e-12)
        for j in jumps:
            np.testing.assert_allclose(j @ trap, 0, atol=1e-12)
        rows = _curve(sector, h, jumps, trap, labels)
        _record(
            out,
            "spin_preparation_deformation",
            rows,
            labels,
            conserved=True,
            expected=np.zeros(len(TIMES)),
        )
        out.witness(_key(sector) + "_binary_trap", trap)

    _safe(out, failures, {**labels, "experiment": "preparation"}, trapped)


def run(out, profile, checkpoint=None):
    """Run independent preparation and recovery cases and return recorded failures."""
    from .spin_deformation_model import build_arm, build_sector

    prep, probes = cases(profile)
    failures = []
    groups = sorted({(c.length, c.n, c.boundary) for c in prep | probes})
    out.metadata(
        "spin_recovery_grid",
        dict(
            time_grid=TIMES,
            default_trajectory_count=64,
            seed=SEED,
            sample_minimum="computed for exact forward curves",
            threshold=THRESHOLD,
            crossing="first observed grid time; no interpolation",
            calibration="H=0 with one jump on test bond at unit rate",
            central_lengths=sorted({c.length for c in prep if c.n == c.length // 2}),
            n1_preparation_lengths=sorted({c.length for c in prep if c.n == 1}),
            n1_recovery_lengths=sorted({c.length for c in probes if c.n == 1}),
        ),
    )
    for length, n, boundary in groups:
        group = dict(length=length, n=n, boundary=boundary)
        common = _safe(
            out,
            failures,
            dict(**group, experiment="curve_sector"),
            partial(build_sector, length, n, boundary),
        )
        if common is None:
            continue
        subset = {c for c in prep | probes if (c.length, c.n, c.boundary) == (length, n, boundary)}
        starts = _safe(
            out,
            failures,
            dict(**group, experiment="preparation_initial_states"),
            partial(_save_starts, out, common),
        )
        use_probes = bool(subset & probes)
        do_pulse = (length, n, boundary) in ((4, 2, "periodic"), (6, 3, "open"))
        inputs = (
            _safe(
                out,
                failures,
                dict(**group, experiment="probe_initial_states"),
                partial(_inputs, out, common, pulses=do_pulse),
            )
            if use_probes
            else {}
        )
        for case in sorted(subset, key=lambda c: c.arm):
            labels = dict(**group, arm=case.arm, experiment="curve_hamiltonian")
            arm = _safe(out, failures, labels, partial(build_arm, common, case.arm))
            if arm is None:
                continue
            if case in prep and starts is not None:
                _preparation(out, common, case, arm.hamiltonian, starts, failures)
            if case in probes and inputs is not None:
                _post_error(out, common, case, arm.hamiltonian, inputs, failures)
            if checkpoint is not None:
                checkpoint()
        if inputs and (length, n, boundary) == (4, 2, "periodic"):
            _calibrations(out, common, build_arm(common, "h_off").hamiltonian, inputs, failures)
            if checkpoint is not None:
                checkpoint()
    return failures
