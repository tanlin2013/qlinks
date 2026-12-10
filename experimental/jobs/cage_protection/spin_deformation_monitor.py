"""Unconditioned tower retention during a coherent drive with local monitoring.

The population derivative is a generator observable. A fitted time window
uses the population trace and requires both a decayed measurement transient
and small depletion. All Hamiltonians are in units of the baseline exchange.
"""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

from .spin_deformation_solver import curve
from .spin_dynamics import gradient_drive

_CASE_ERRORS = (ArithmeticError, AssertionError, RuntimeError, ValueError, MemoryError)


class _MonitoringPointError(RuntimeError):
    def __init__(self, point, error):
        super().__init__(f"{type(error).__name__}: {error}")
        self.point = point


@contextmanager
def _failure_context(**point):
    try:
        yield
    except _CASE_ERRORS as exc:
        raise _MonitoringPointError(point, exc) from exc


def measurement_modes(sector, drive_bond, probe, schedule, times, kappa):
    """Strong-measurement coefficient and exchange-off transient of the driven coherence.

    On a spin gradient the bond-projector sum acts as half the graph
    Laplacian. For the defect source, both zeros are monitored and the sum
    of site projectors has eigenvalue two. An initially invisible drive
    has no measurement time scale from its source.
    """
    length = sector.length
    p = sector.n * (length - sector.n) / (length * (length - 1))
    times = np.asarray(times)
    if kappa == 0:
        return None, None, None
    if probe == "shell_defect" and schedule in ("shell", "joint"):
        exponent = kappa * times
        return 4 * p, 4 * p * (-np.expm1(-exponent)), exponent
    if probe != "gradient" or schedule not in ("kinetic", "joint"):
        return None, None, None
    incidence = np.zeros((len(sector.bonds), length))
    for e, (i, j) in enumerate(sector.bonds):
        incidence[e, i], incidence[e, j] = 1, -1
    laplacian = incidence.T @ incidence
    eigenvalues, modes = np.linalg.eigh(laplacian)
    i, j = drive_bond
    weights = (modes[i] - modes[j]) ** 2
    active = (eigenvalues > 1e-12) & (weights > 1e-14)
    rates = eigenvalues[active] / 4
    factors = 8 * p * weights[active] / eigenvalues[active]
    plateau = float(factors.sum())
    predicted = 8 * p * ((length - 1) / length if sector.boundary == "periodic" else 1.0)
    np.testing.assert_allclose(plateau, predicted, atol=1e-12, rtol=0)
    argument = np.outer(times * kappa, rates)
    return plateau, (-np.expm1(-argument)) @ factors, times * kappa * rates.min()


def shell_calibration(length, n, epsilon, kappa, times):
    """Exact F, dF/dt and number of zeros for H=0 and shell-only monitoring.

    Write the initial target as sqrt(u)|d>+sqrt(1-u)|r>, where u=2p.
    The drive couples |d> to its two-zero image |z>, leaving |r> unchanged.
    Each of the two projectors P^0 acts as |z><z| on this subspace. Thus
    both the population imbalance and the real d,r coherence solve the
    damped oscillator equation with friction kappa. Their frequencies are
    2 epsilon and epsilon. Exponentiating a 2x2 real matrix also handles
    critical damping and kappa=0.
    """
    u = 2 * n * (length - n) / (length * (length - 1))

    def oscillator(w):
        generator = np.array([[0, 1], [-w * w, -kappa]])
        return np.array([expm(t * generator)[:, 0] for t in times]).T

    pop, dp = oscillator(2 * epsilon)
    coherence, dc = oscillator(epsilon)
    return (
        u * u * (1 + pop) / 2 + (1 - u) ** 2 + 2 * u * (1 - u) * coherence,
        u * u * dp / 2 + 2 * u * (1 - u) * dc,
        u * (1 - pop),
    )


def response_slope(h, target, probe, checks, kappa, times):
    """-kappa*dF/dt/epsilon² in linear response at the *actual* H, kappa and time.

    Dark target coherence evolves under the physical no-click generator.
    The added final coordinate supplies the constant first-order drive.
    """
    source = probe @ target
    energy = np.vdot(target, h @ target).real
    identity = sparse.eye(len(target), format="csr")
    g = -1j * (h - energy * identity) - 0.5 * kappa * sum(q.conj().T @ q for q in checks)
    generator = sparse.bmat([[g, -1j * source[:, None]], [None, np.zeros((1, 1))]], format="csr")
    start = np.zeros(len(target) + 1, complex)
    start[-1] = 1
    times = np.asarray(times, float)
    if not np.allclose(times, np.linspace(0, times[-1], len(times)), rtol=0, atol=1e-14):
        raise ValueError("linear response requires a regular time grid starting at zero")
    response = expm_multiply(generator, start, start=0, stop=times[-1], num=len(times))[:, :-1]
    return -2 * kappa * (response @ source.conj()).imag


def _interval_status(row):
    if not row["kappa"]:
        return "unmonitored"
    if row["loss"] + row["loss_ci95"] >= 0.01:
        return "depleted"
    if row["transient_exponent"] is None:
        return "no_initial_measurement_activity"
    if row["transient_exponent"] < 4 - 1e-12:
        return "transient"
    return "post_transient"


def _fit_window(rows):
    """Secant of a predetermined post-transient interval if depletion stays below 1%.

    Use the first time after four measurement lifetimes and the final sample.
    Require at least three observations in this interval. The endpoint
    uncertainty adds simultaneous marginal bounds, retaining coverage without
    assuming independence across observation times.
    """
    idx = [
        i
        for i, r in enumerate(rows)
        if r["transient_exponent"] is not None and r["transient_exponent"] >= 4 - 1e-12
    ]
    if len(idx) < 3 or any(rows[i]["plateau_status"] != "post_transient" for i in idx):
        return
    a, b = rows[idx[0]], rows[idx[-1]]
    factor = a["kappa"] / (a["epsilon"] ** 2 * (b["time"] - a["time"]))
    slope = factor * (a["target_weight"] - b["target_weight"])
    half = factor * (a["weight_bound975"] + b["weight_bound975"])
    for i, row in enumerate(rows):
        row.update(
            fit_window_start=a["time"],
            fit_window_end=b["time"],
            in_fit_window=bool(idx[0] <= i <= idx[-1]),
            window_sample_count=len(idx),
            window_scaled_slope=slope,
            window_scaled_slope_ci95=half,
            window_method="population secant, simultaneous endpoint bounds",
        )


def _schedules(sector):
    bonds = len(sector.bonds)
    bright, site = sector.monitors[:bonds], sector.monitors[bonds:]
    result = dict(none=(), kinetic=bright, shell=site, joint=bright + site)
    if sector.boundary == "open":
        left = tuple(site[i] for i, _ in sector.bonds)
        result.update(shell_left_endpoints=left, joint_left_endpoints=bright + left)
    return result


def _trace(
    sector, h, drive, probe, arm, schedule, checks, epsilon, kappa, times, baseline, weak, seed
):
    result = curve(
        sector,
        h + epsilon * drive,
        tuple(np.sqrt(kappa) * q for q in checks),
        sector.target,
        times,
        seed=seed,
        trajectories=128,
        check_step=(sector.length == 4 and kappa == 64 and epsilon == 0.05 and schedule == "joint"),
    )
    plateau, modes, exponents = measurement_modes(
        sector, sector.bonds[0], probe, schedule.removesuffix("_left_endpoints"), times, kappa
    )
    rows = []
    for i, (raw, control) in enumerate(
        zip(result, baseline if baseline is not None else result, strict=True)
    ):
        norm = kappa / epsilon**2 if kappa else None
        loss = 1 - raw["weight"]
        unmonitored_loss = 1 - control["weight"]
        scaled = -norm * raw["d_weight_dt"] if kappa else None
        row = dict(
            **raw,
            model="spin",
            length=sector.length,
            n=sector.n,
            boundary=sector.boundary,
            total_sz=2 * sector.n - sector.length,
            dimension=len(sector.target),
            arm=arm,
            probe=probe,
            schedule=schedule,
            drive_bond=sector.bonds[0],
            epsilon=epsilon,
            kappa=kappa,
            rate_per_check=kappa,
            check_count=len(checks),
            target_weight=raw["weight"],
            loss=loss,
            loss_ci95=raw["weight_ci95"],
            matched_unmonitored_loss=unmonitored_loss,
            loss_over_unmonitored=loss / unmonitored_loss if unmonitored_loss > 1e-13 else None,
            scaled_slope=scaled,
            scaled_slope_ci95=norm * raw["d_weight_dt_ci95"] if kappa else None,
            scaled_slope_bound95=norm * raw["d_weight_dt_bound95"] if kappa else None,
            finite_rate_linear_response=weak[i] if kappa else None,
            response_difference=scaled - weak[i] if kappa else None,
            analytic_plateau=plateau,
            analytic_scaled_slope=modes[i] if modes is not None else None,
            analytic_reference="H=0, infinitesimal drive" if modes is not None else None,
            transient_exponent=exponents[i] if exponents is not None else None,
            relative_to_plateau=scaled / plateau if plateau else None,
            fit_window_start=None,
            fit_window_end=None,
            window_sample_count=0,
            window_scaled_slope=None,
            window_scaled_slope_ci95=None,
            in_fit_window=False,
            window_method=None,
            epsilon_halving_scaled_slope_difference=None,
        )
        row["plateau_status"] = _interval_status(row)
        rows.append(row)
    if max(abs(rows[0][key]) for key in ("loss", "d_weight_dt", "zero_count")) > 1e-9:
        raise ArithmeticError("The initial dark target has nonzero loss, slope or zero count")
    _fit_window(rows)
    return rows


def _validate_curve(sector, arm, probe, schedule, kappa, epsilon, rows):
    checks = {}
    times = np.array([r["time"] for r in rows])
    if arm == "h_off" and probe == "shell_defect" and schedule in ("none", "shell"):
        exact = shell_calibration(sector.length, sector.n, epsilon, kappa, times)
        for key, expected in zip(
            ("target_weight", "d_weight_dt", "zero_count"), exact, strict=True
        ):
            measured = np.array([r[key] for r in rows])
            checks["exact_" + key + "_max_error"] = float(np.max(np.abs(measured - expected)))
            np.testing.assert_allclose(measured, expected, rtol=0, atol=2e-10)
            for r, e in zip(rows, expected, strict=True):
                r["exact_" + key] = e
    if arm == "h_off" and probe == "gradient" and schedule == "shell":
        residual = max(abs(r["loss"] - r["matched_unmonitored_loss"]) for r in rows)
        checks["shell_invisibility_max_loss_error"] = residual
        if residual > 1e-10:
            raise ArithmeticError("Shell monitors changed a binary gradient trace with H=0")
    if arm == "h_off" and kappa:
        for r in rows:
            expected = r["analytic_scaled_slope"]
            if expected is not None:
                key = "linear_response_mode_sum_max_error"
                checks[key] = max(
                    checks.get(key, 0.0), abs(r["finite_rate_linear_response"] - expected)
                )
                np.testing.assert_allclose(
                    r["finite_rate_linear_response"], expected, rtol=0, atol=2e-10
                )
    if kappa and (sector.length, sector.n, sector.boundary, arm, probe, schedule, epsilon) == (
        4,
        2,
        "periodic",
        "baseline",
        "gradient",
        "joint",
        0.05,
    ):
        # Regenerate the earlier sector calculation with its original bond and
        # generator; it uses a separately assembled sparse Lindblad evolution.
        original = gradient_drive(sector, epsilon, kappa)
        endpoint = next(r for r in rows if abs(r["time"] - 1) < 1e-12)
        drift = abs(original["scaled_slope"] - endpoint["scaled_slope"])
        if drift > 1e-8:
            raise ArithmeticError("Original four-ring monitoring regression changed")
        checks["legacy_scaled_slope_difference"] = drift
        endpoint["legacy_scaled_slope_difference"] = drift
    return checks


def _schedule_rates(sector):
    schedules = _schedules(sector)
    rates = (16, 64) if sector.length >= 8 else (8, 16, 32, 64)
    yield "none", 0, ()
    for schedule, checks in schedules.items():
        if schedule == "none":
            continue
        rates_here = (32,) if schedule.endswith("left_endpoints") else rates
        for kappa in rates_here:
            yield schedule, kappa, checks


def monitored_case(out, sector, h, probes, arm):
    """Evolve both drives and their matched control on the same sector and bond."""
    central_large = sector.length >= 8 and sector.n == sector.length // 2
    epsilons = (0.05,) if central_large else (0.025, 0.05)
    schedules = list(_schedule_rates(sector))
    for probe, drive in probes.items():
        with _failure_context(probe=probe, operation="source_check"):
            source = drive @ sector.target
            p = sector.n * (sector.length - sector.n) / (sector.length * (sector.length - 1))
            np.testing.assert_allclose(np.vdot(source, source).real, 2 * p, atol=1e-12, rtol=0)
        # One matched baseline per epsilon over the entire schedule horizon.
        # At L=6 on the path the slowest mode at kappa=32 takes >1 time
        # unit for four lifetimes. Extend just this gradient comparison.
        extended = (
            sector.length == 6
            and sector.n == 3
            and sector.boundary == "open"
            and probe == "gradient"
            and arm == "baseline"
        )
        baseline = {}
        for schedule, kappa, checks in schedules:
            long_trace = extended and (schedule == "none" or (schedule == "joint" and kappa == 32))
            times = np.arange(31 if long_trace else 11) / 10
            point = dict(probe=probe, schedule=schedule, kappa=kappa)
            with _failure_context(**point, operation="linear_response"):
                weak = (
                    response_slope(h, sector.target, drive, checks, kappa, times) if kappa else None
                )
            paired = []
            calibrations = []
            for epsilon in epsilons:
                label = (
                    sector.length,
                    sector.n,
                    sector.boundary,
                    arm,
                    probe,
                    schedule,
                    epsilon,
                    kappa,
                )
                seed = 1234 + int.from_bytes(sha256(repr(label).encode()).digest()[:4], "little")
                with _failure_context(**point, epsilon=epsilon, operation="finite_drive"):
                    rows = _trace(
                        sector,
                        h,
                        drive,
                        probe,
                        arm,
                        schedule,
                        checks,
                        epsilon,
                        kappa,
                        times,
                        baseline[epsilon][: len(times)] if kappa else None,
                        weak,
                        seed,
                    )
                    errors = _validate_curve(sector, arm, probe, schedule, kappa, epsilon, rows)
                if errors:
                    calibrations.append(
                        dict(
                            category="monitoring_calibration",
                            length=sector.length,
                            n=sector.n,
                            boundary=sector.boundary,
                            arm=arm,
                            epsilon=epsilon,
                            **point,
                            **errors,
                        )
                    )
                if not kappa:
                    baseline[epsilon] = rows
                paired.append(rows)
            if len(paired) == 2 and kappa:
                for small, large in zip(*paired, strict=True):
                    difference = small["scaled_slope"] - large["scaled_slope"]
                    for r in (small, large):
                        r["epsilon_halving_scaled_slope_difference"] = difference
            for rows in paired:
                for row in rows:
                    out.row("spin_shell_monitoring", **row)
            for calibration in calibrations:
                out.row("spin_control_checks", **calibration)


def cases(profile):
    """Each tuple is (length, rung, boundary, Hamiltonian arm)."""
    selected = [(4, 2, "periodic", arm) for arm in ("baseline", "h_off")]
    if profile == "server":
        selected += [
            (6, 3, bc, arm) for bc in ("open", "periodic") for arm in ("baseline", "inhom_plus")
        ]
        selected += [(4, 2, "periodic", "d_zero"), (8, 4, "periodic", "baseline")]
        selected += [(n, 1, "periodic", "baseline") for n in (4, 6, 8, 10, 12, 14)]
    elif profile != "smoke":
        raise ValueError(f"Unknown monitoring profile {profile!r}")
    return selected


def run(out, profile, checkpoint=None):
    """Run fixed-drive traces. Log each failed sector/arm and continue independent cases."""
    from .spin_deformation_model import build_arm, build_sector

    selected = cases(profile)
    out.metadata(
        "spin_deformation_monitoring",
        dict(
            cases=selected,
            bond="first native oriented bond, (0,1)",
            times=(
                "0 to 1 in steps of 0.1; baseline open L=6 gradient joint kappa=32 and "
                "its matched no-monitor trace extend to t=3"
            ),
            drives="gradient=(Sz_i-Sz_j)/2 and shell_defect=|00><d|+h.c.",
            rates="one rate kappa per measured projector; pumps off",
            open_schedule=(
                "shell and joint use all sites; additional left-endpoint schedules "
                "count the same sites as oriented R,T"
            ),
            seed_rule=(
                "1234 + little-endian uint32 from "
                "SHA256(repr((L,n,boundary,arm,probe,schedule,epsilon,kappa)))"
            ),
            sampling=(
                "128 conditioned first-jump trajectories at L=8 central plus the exact "
                "no-jump stratum. Other sectors use exact density or unitary "
                "evolution"
            ),
            grid=(
                "both epsilon=0.025,0.05 and kappa=0,8,16,32,64 through L=6; at L>=8 "
                "kappa=0,16,64 with both epsilons for n=1 and 0.05 for n=L/2"
            ),
            window=(
                "preselect time >=4 slowest source measurement lifetimes to final time; "
                "at least three times, raw depletion plus its 95% half-width below 0.01 "
                "throughout"
            ),
            reference=(
                "finite_rate_linear_response includes H. analytic_scaled_slope and "
                "analytic_plateau use H=0 and weak drive"
            ),
            central_density_or_trajectory_lengths=[4, 6, 8] if profile == "server" else [4],
        ),
    )
    failures = []
    for length, n, boundary, arm in selected:
        label = dict(length=length, n=n, boundary=boundary, arm=arm)
        start = perf_counter()
        print(f"Driven monitoring L={length}, n={n}, {boundary}, {arm}", flush=True)
        try:
            sector = build_sector(length, n, boundary)
            h = build_arm(sector, arm).hamiltonian
            probes = dict(
                gradient=sector.probes["kinetic"], shell_defect=sector.probes["potential"]
            )
            monitored_case(out, sector, h, probes, arm)
        except _CASE_ERRORS as exc:
            point = exc.point if isinstance(exc, _MonitoringPointError) else {}
            error = exc.__cause__ if isinstance(exc, _MonitoringPointError) else exc
            reason = f"{type(error).__name__}: {error}"
            failure = dict(
                **label,
                **point,
                case="continuing_monitoring",
                status="resource_limit" if isinstance(error, MemoryError) else "failed",
                reason=reason,
                error=reason,
            )
            failures.append(failure)
            out.row("spin_case_status", **failure, elapsed_s=perf_counter() - start)
            print(
                f"Continuing monitoring {label | point}: {failure['status']} ({reason})",
                flush=True,
            )
        else:
            out.row(
                "spin_case_status",
                **label,
                case="continuing_monitoring",
                status="complete",
                elapsed_s=perf_counter() - start,
            )
        if checkpoint is not None:
            checkpoint()
    return failures
