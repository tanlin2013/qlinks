"""Sector-resolved unconditional Lindblad observables for the spin deformation run.

Small sectors use qlinks' sparse Liouvillian in column-major convention. Large
sectors use normalized wave functions at observation times only. Waiting times
come from integrating the unnormalized no-click state and locating its norm
threshold. Stratification on whether a first jump occurs before the final time
preserves the unconditional mean and resolves rare jumps near a dark state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.integrate import DOP853, solve_ivp
from scipy.optimize import brentq
from scipy.sparse.linalg import expm_multiply
from scipy.stats import t as student_t

from qlinks.open_system.operators import build_liouvillian
from qlinks.open_system.stochastic_schrodinger import effective_hamiltonian

MAX_DENSITY_DIM = 160
VALUE_NAMES = ("weight", "d_weight_dt", "zero_count")
ODE_RTOL = 2e-9


def _grid(times):
    t = np.asarray(times, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 2
        or t[0] != 0
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Need a strictly increasing finite grid starting at zero")
    return t


def _actions(generator, initial, times):
    """Yield exp(t*generator) initial at each time, accepting nonuniform grids."""
    if np.allclose(np.diff(times), times[1], atol=1e-13, rtol=1e-13):
        yield from expm_multiply(generator, initial, start=0.0, stop=times[-1], num=len(times))
    else:
        state = initial
        yield state
        for step in np.diff(times):
            state = expm_multiply(step * generator, state)
            yield state


@dataclass(frozen=True)
class _Observables:
    target: np.ndarray
    zeros: np.ndarray
    drift_bra: np.ndarray
    jump_bras: np.ndarray

    @classmethod
    def build(cls, sector, drift, jumps):
        y = np.asarray(sector.target, dtype=complex).reshape(-1)
        if abs(np.linalg.norm(y) - 1) > 1e-10:
            raise ValueError("The target must have unit norm")
        bras = np.asarray([j.conj().T @ y for j in jumps], dtype=complex).reshape((-1, len(y)))
        v = drift.conj().T @ y
        # An imaginary multiple of |target> contributes zero to dot F.
        v = v - 1j * np.vdot(y, v).imag * y
        return cls(y, (np.asarray(sector.configs) == 0).sum(axis=1), v.conj(), bras.conj())

    def pure(self, states):
        """Columns are normalized states; only small projected arrays are needed."""
        amplitude = self.target.conj() @ states
        derivative = 2 * (amplitude.conj() * (self.drift_bra @ states)).real
        derivative += (abs(self.jump_bras @ states) ** 2).sum(axis=0)
        return np.stack((abs(amplitude) ** 2, derivative, self.zeros @ (abs(states) ** 2)), axis=-1)

    def density(self, rho):
        rho_target = rho @ self.target
        weight = np.vdot(self.target, rho_target).real
        derivative = 2 * (self.drift_bra @ rho_target).real
        derivative += np.sum((self.jump_bras @ rho) * self.jump_bras.conj()).real
        return (float(weight), float(derivative), float(self.zeros @ rho.diagonal().real))

    def ranges(self):
        # Spectral diameter of dP/dt from its rank-(2 + number of jumps)
        # representation. This avoids building an observable of size d by d.
        factors = np.column_stack((self.target, self.drift_bra.conj(), self.jump_bras.conj().T))
        r = np.linalg.qr(factors, mode="r")
        small = np.outer(r[:, 0], r[:, 1].conj()) + np.outer(r[:, 1], r[:, 0].conj())
        small += r[:, 2:] @ r[:, 2:].conj().T
        spectrum = np.linalg.eigvalsh(small)
        if r.shape[0] < len(self.target):
            spectrum = np.append(spectrum, 0.0)
        return np.array([1.0, np.ptp(spectrum), np.ptp(self.zeros)])


def _row(time, values, solver, **diagnostics):
    row = dict(time=float(time), solver=solver, seed=None, n_trajectories=0)
    for key, value in zip(VALUE_NAMES, values, strict=True):
        row[key] = float(value)
        row[key + "_ci95"] = 0.0
        row[key + "_bound95"] = 0.0
        row[key + "_bound975"] = 0.0
    row.update(diagnostics)
    return row


def _exact(h, jumps, initial, times, obs, check_step):
    d = len(initial)
    generator = build_liouvillian(h, jumps, sparse_format="csr")
    start = np.outer(initial, initial.conj()).ravel(order="F")
    rows = []
    unitary = _actions(-1j * h, initial, times) if not jumps else None
    for time, state in zip(times, _actions(generator, start, times), strict=True):
        rho = state.reshape(d, d, order="F")
        trace = float(abs(np.trace(rho) - 1))
        herm = float(np.linalg.norm(rho - rho.conj().T))
        minimum = float(np.linalg.eigvalsh((rho + rho.conj().T) / 2)[0])
        if max(trace, herm, -minimum) > 1e-9:
            raise ArithmeticError(f"Nonphysical density at t={time}: {trace=}, {herm=}, {minimum=}")
        rows.append(
            _row(
                time,
                obs.density(rho),
                "sparse_density_exponential",
                trace_error=trace,
                hermiticity_error=herm,
                min_eigenvalue=minimum,
            )
        )
        if unitary is not None:
            ket = next(unitary)
            error = float(np.linalg.norm(rho - np.outer(ket, ket.conj())))
            if error > 1e-9:
                raise ArithmeticError(f"Unitary comparator discrepancy {error}")
            rows[-1]["unitary_error"] = error
    if check_step:
        half = (0.5 * times[-1]) * generator
        alternate = expm_multiply(half, expm_multiply(half, start))
        error = float(np.linalg.norm(alternate - state))
        if error > 1e-9:
            raise ArithmeticError(f"Density exponential subdivision discrepancy {error}")
        rows[-1]["step_check_error"] = error
    return rows


def _unitary(h, initial, times, obs):
    rows = []
    for time, state in zip(times, _actions(-1j * h, initial, times), strict=True):
        error = float(abs(np.vdot(state, state) - 1))
        if error > 1e-9:
            raise ArithmeticError(f"Pure-state norm lost at t={time}: {error}")
        rows.append(_row(time, obs.pure(state), "unitary_vector_exponential", norm_error=error))
    return rows


def _ode_method(max_history_steps):
    """Cap stored DOP853 interpolants when a large-sector job supplies a budget."""
    if max_history_steps is None:
        return "DOP853"
    if not isinstance(max_history_steps, (int, np.integer)) or max_history_steps < 1:
        raise ValueError("max_history_steps must be a positive integer")

    class BoundedDOP853(DOP853):
        accepted_steps = 0

        def step(self):
            if self.accepted_steps >= max_history_steps:
                raise MemoryError(
                    f"DOP853 dense-output history needs more than {max_history_steps} steps"
                )
            result = super().step()
            self.accepted_steps += 1
            return result

    return BoundedDOP853


def _ode_options(drift, max_history_steps):
    # A weakly populated, rapidly damped mode barely affects DOP853's error
    # estimator. Its dense interpolant can still amplify that mode between
    # accurate endpoints, corrupting the state used to sample a jump. Bound
    # each step in units of the fastest generator scale, including after jumps.
    row_norm = float(np.max(np.asarray(abs(drift).sum(axis=1))))
    return dict(
        method=_ode_method(max_history_steps), max_step=2 / row_norm if row_norm else np.inf
    )


def _no_click(drift, state, start, stop, threshold, rtol, ode_options):
    def jump_event(t, v):
        return np.vdot(v, v).real - threshold

    jump_event.terminal = True
    jump_event.direction = -1
    sol = solve_ivp(
        lambda t, v: drift @ v,
        (start, stop),
        state,
        **ode_options,
        rtol=rtol,
        atol=rtol * 0.02 / np.sqrt(len(state)),
        dense_output=True,
        events=None if threshold is None else jump_event,
    )
    if not sol.success:
        raise RuntimeError(f"Failed to integrate no-click segment: {sol.message}")
    return sol


def _first_jump_law(drift, stacked, initial, stop, rtol, ode_options):
    """Integrate first-jump probability alongside the no-click state.

    The cumulative probability has derivative sum ||J_mu psi_no_click||^2.
    Direct integration resolves arbitrarily rare events without subtracting
    nearly equal norms, and gives exactly zero hazard for a dark trajectory.
    """

    def rhs(t, x):
        v = x[:-1]
        images = stacked @ v
        return np.append(drift @ v, np.vdot(images, images).real)

    sol = solve_ivp(
        rhs,
        (0.0, stop),
        np.append(initial, 0.0),
        **ode_options,
        rtol=rtol,
        atol=rtol * 0.02 / np.sqrt(len(initial)),
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"Failed to integrate first-jump law: {sol.message}")
    return sol


def _jump(stacked, state, rng):
    images = (stacked @ state).reshape(-1, len(state))
    cumulative = np.cumsum(np.einsum("ij,ij->i", images.conj(), images).real)
    if cumulative[-1] <= 0:
        raise ArithmeticError("Norm threshold crossed with zero jump rate")
    index = np.searchsorted(cumulative, rng.random() * cumulative[-1], side="right")
    chosen = images[index]
    return chosen / np.linalg.norm(chosen)


def _normalized(states):
    norms = np.linalg.norm(states, axis=0)
    if np.any(norms == 0):
        raise ArithmeticError("Zero state on a sampled no-click path")
    return states / norms


def _conditional_path(
    no_click,
    probability,
    drift,
    stacked,
    times,
    rng,
    obs,
    deterministic,
    ode_options,
    rtol=ODE_RTOL,
):
    """Draw one MCWF record given a jump in (0,T]; use all its observations."""
    quantile = probability * rng.random()
    first = brentq(lambda t: no_click.sol(t)[-1].real - quantile, 0.0, times[-1], xtol=1e-12)
    cursor = np.searchsorted(times, first, side="left")
    observations = deterministic.copy()
    current = first
    state = _jump(stacked, no_click.sol(first)[:-1], rng)
    events = 1
    while cursor < len(times):
        if current >= times[-1]:
            observations[cursor:] = obs.pure(state)
            break
        threshold = max(rng.random(), np.finfo(float).tiny)
        solution = _no_click(drift, state, current, times[-1], threshold, rtol, ode_options)
        end = solution.t[-1]
        right = np.searchsorted(times, end, side="right")
        if right > cursor:
            states = _normalized(solution.sol(times[cursor:right]))
            observations[cursor:right] = obs.pure(states)
        if solution.status == 1 and right < len(times):
            state = _jump(stacked, solution.y[:, -1], rng)
            events += 1
        cursor, current = right, end
    return observations, events


def _check_first_jump_laws(coarse, refined, times):
    """Check both interpolants inside accepted steps and at requested observations."""
    midpoints = coarse.t[:-1] + 0.5 * np.diff(coarse.t)
    check_times = np.unique(np.concatenate((times, coarse.t, midpoints)))
    survival_error = step_error = worst_time = 0.0
    last = [0.0, 0.0]
    # Each complex state can be large. Only retain a few probes at once.
    for start in range(0, len(check_times), 8):
        batch = check_times[start : start + 8]
        a, b = coarse.sol(batch), refined.sol(batch)
        error = np.linalg.norm(a - b, axis=0)
        if not np.isfinite(error).all():
            raise ArithmeticError("Non-finite no-click state or cumulative jump probability")
        worst = np.argmax(error)
        if error[worst] > step_error:
            step_error, worst_time = float(error[worst]), float(batch[worst])
        for i, values in enumerate((a, b)):
            states, cumulative = values[:-1], values[-1].real
            survival = np.einsum("ij,ij->j", states.conj(), states).real
            survival_error = max(survival_error, float(np.max(abs(survival + cumulative - 1))))
            if (
                survival_error > 2e-8
                or np.any(np.diff(cumulative, prepend=last[i]) < -2e-8)
                or cumulative.min() < -2e-8
                or cumulative.max() > 1 + 2e-8
            ):
                raise ArithmeticError("Inconsistent norm and integrated jump probabilities")
            last[i] = cumulative[-1]
    if step_error > 2e-7:
        raise ArithmeticError(
            f"No-click tolerance refinement discrepancy {step_error} at t={worst_time}"
        )
    return survival_error, step_error


def _trajectories(drift, jumps, initial, times, obs, seed, samples, ode_options):
    if not isinstance(samples, (int, np.integer)) or samples < 4 or seed is None:
        raise ValueError("Supply an integer seed and at least four trajectories")
    stacked = sparse.vstack(jumps, format="csr")
    refined_options = {**ode_options, "max_step": ode_options["max_step"] / 2}
    deterministic = _first_jump_law(drift, stacked, initial, times[-1], ODE_RTOL, ode_options)
    tight = _first_jump_law(drift, stacked, initial, times[-1], ODE_RTOL / 8, refined_options)
    survival_error, step_error = _check_first_jump_laws(deterministic, tight, times)
    ensemble = deterministic.sol(times)
    states, cumulative = ensemble[:-1], ensemble[-1].real
    jump_probability = float(np.clip(cumulative[-1], 0.0, 1.0))
    s_final = 1 - jump_probability
    # If the unnormalized no-click state is numerically zero at late times, its
    # contribution to the mean is also zero. It is never used before first jump.
    norms = np.linalg.norm(states, axis=0)
    normalized = states / np.where(norms > 0, norms, 1.0)
    base = obs.pure(normalized)
    # The no-jump stratum carries deterministic weight S(T). All paths in the
    # other stratum follow the conditional first-event distribution, then ordinary
    # quantum jumps. No sampled result is postselected.
    paths = np.broadcast_to(base, (samples, *base.shape)).copy()
    events = 0
    refined_error = 0.0
    same_events = True
    if jump_probability > 0:
        rng = np.random.default_rng(seed)
        for index in range(samples):
            paths[index], count = _conditional_path(
                deterministic, jump_probability, drift, stacked, times, rng, obs, base, ode_options
            )
            events += count
            if index == 0:
                # Common random numbers isolate the effect of the tighter ODE
                # tolerance, including jump times and post-jump observables.
                refined, refined_count = _conditional_path(
                    tight,
                    float(np.clip(tight.y[-1, -1].real, 0, 1)),
                    drift,
                    stacked,
                    times,
                    np.random.default_rng(seed),
                    obs,
                    base,
                    refined_options,
                    rtol=ODE_RTOL / 8,
                )
                refined_error = float(np.max(np.abs(paths[0] - refined)))
                same_events = count == refined_count
    means = s_final * base + jump_probability * paths.mean(axis=0)
    # Pointwise Student intervals and separate finite-sample bounds. Bernstein
    # bounds use the known observable range within the stochastic stratum.
    std = paths.std(axis=0, ddof=1) * jump_probability
    half = student_t.ppf(0.975, samples - 1) * std / np.sqrt(samples)
    diameter = obs.ranges() * jump_probability

    def bound(alpha):
        log = np.log(4 / alpha)
        return np.minimum(
            diameter, np.sqrt(2 * log / samples) * std + 7 * log * diameter / (3 * (samples - 1))
        )

    bounded = bound(0.05)
    endpoints = bound(0.025)
    split = samples // 2
    half_difference = (
        np.abs(paths[:split].mean(axis=0) - paths[split:].mean(axis=0)) * jump_probability
    )
    rows = []
    for i, time in enumerate(times):
        row = _row(
            time,
            means[i],
            "stratified_quantum_jumps",
            n_trajectories=samples,
            seed=int(seed),
            trajectory_jumps=events,
            no_jump_probability=s_final,
            survival_error=survival_error,
            first_path_refinement_error=refined_error,
            first_path_same_event_count=same_events,
            first_jump_history_steps=len(deterministic.t) - 1,
            refined_first_jump_history_steps=len(tight.t) - 1,
            rtol=ODE_RTOL,
            ode_max_step=ode_options["max_step"] if np.isfinite(ode_options["max_step"]) else None,
            step_check_error=step_error,
            ci_method="pointwise Student t, first-jump stratified",
            bounded_ci_method="two-sided empirical Bernstein, 95% pointwise",
        )
        for j, key in enumerate(VALUE_NAMES):
            row[key + "_ci95"] = float(half[i, j]) if i else 0.0
            row[key + "_bound95"] = float(bounded[i, j]) if i else 0.0
            row[key + "_bound975"] = float(endpoints[i, j]) if i else 0.0
            row[key + "_split_difference"] = float(half_difference[i, j])
        rows.append(row)
    return rows


def curve(
    sector,
    h,
    jumps,
    initial,
    times,
    *,
    seed=1234,
    trajectories=64,
    method="auto",
    check_step=False,
    max_history_steps=None,
):
    """Unconditional traces for a pure start. Jumps include square-root rates.

    The 'weight_ci95', 'd_weight_dt_ci95' and 'zero_count_ci95' columns
    are pointwise sampling half-widths. Large-sector MCWF also returns
    finite-sample bounds and a split-ensemble convergence diagnostic.
    """
    times = _grid(times)
    y = np.asarray(initial, dtype=complex).reshape(-1)
    if (
        len(y) != len(sector.target)
        or not np.isfinite(y).all()
        or abs(np.linalg.norm(y) - 1) > 1e-10
    ):
        raise ValueError("Initial pure state must be normalized in the selected sector")
    h = sparse.csr_array(h)
    jumps = tuple(sparse.csr_array(j) for j in jumps)
    if h.shape != (len(y), len(y)) or any(j.shape != h.shape for j in jumps):
        raise ValueError("Operator and state dimensions disagree")
    if method not in ("auto", "exact", "trajectory", "trajectories"):
        raise ValueError(f"Unknown evolution method {method}")
    sampled = method in ("trajectory", "trajectories") or (
        method == "auto" and len(y) > MAX_DENSITY_DIM
    )
    if len(y) > MAX_DENSITY_DIM and method == "exact":
        raise ValueError("Exact density size limit exceeded; select 'auto' or 'trajectories'")
    drift = -1j * effective_hamiltonian(h, jumps)
    obs = _Observables.build(sector, drift, jumps)
    if not jumps and sampled:
        return _unitary(h, y, times, obs)
    if sampled:
        return _trajectories(
            drift, jumps, y, times, obs, seed, trajectories, _ode_options(drift, max_history_steps)
        )
    return _exact(h, jumps, y, times, obs, check_step)


def worst_case(sector, h, jumps, times):
    """Exact minimum target population over initial states from the adjoint channel."""
    times = _grid(times)
    y = np.asarray(sector.target).reshape(-1)
    if len(y) > 32:
        raise ValueError("Worst-case adjoint cross-check is restricted to small sectors")
    generator = build_liouvillian(h, jumps, sparse_format="csr").conj().T.tocsr()
    start = np.outer(y, y.conj()).ravel(order="F")
    values = []
    for state in _actions(generator, start, times):
        effect = state.reshape(len(y), len(y), order="F")
        herm = float(np.linalg.norm(effect - effect.conj().T))
        eig = np.linalg.eigvalsh((effect + effect.conj().T) / 2)
        if max(herm, -eig[0], eig[-1] - 1) > 1e-9:
            raise ArithmeticError("Adjoint effect violates 0 <= E <= I or Hermiticity")
        values.append(eig[0])
    return np.array(values)
