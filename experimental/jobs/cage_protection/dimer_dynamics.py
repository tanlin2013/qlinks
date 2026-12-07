"""Unconditioned full-sector QDM population tests, without a symmetry reduction.

F is the expectation of the entire target projector. It does not measure the
fidelity of an unknown logical state. Each monitor is a separate channel.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from qlinks.open_system.diagnostics.attractive import diagnose_attractive_subspace
from qlinks.open_system.solvers import LindbladEvolutionOptions, LindbladProblem

from .dimer_controls import certified_pair, characterize, controls
from .results import array_hash

TOL = 1e-10
OPTIONS = LindbladEvolutionOptions(
    method="krylov", enforce_hermiticity=False, renormalize_trace=False
)


def _labels(c):
    return dict(model=c.model.geometry, case="multi", length=4, width=4)


def _projector(c):
    return c.target @ c.target.conj().T


def _density(columns):
    return columns @ columns.conj().T / columns.shape[1]


def _check_close(x, y):
    np.testing.assert_allclose(x, y, atol=TOL, rtol=0)


def _evolve(problem, initial, times, *, split):
    result = problem.evolve(initial, times, options=OPTIONS)
    if not all(check.is_density_matrix for check in result.diagnostics):
        raise ArithmeticError("Density matrix failed trace, Hermiticity, or positivity checks")
    # Exponential action has no fixed integration step. Independently restart
    # at the midpoint with the remaining interval as one output step.
    residual = None
    if split:
        mid = len(times) // 2
        repeated = problem.evolve(
            result.density_matrices[mid], np.array([0, times[-1] - times[mid]]), options=OPTIONS
        )
        residual = np.linalg.norm(repeated.density_matrices[-1] - result.density_matrices[-1])
        _check_close(residual, 0)
    return result, residual


def _observations(c, problem, columns, times, *, split):
    result, restart = _evolve(problem, _density(columns), times, split=split)
    baseline = None
    if not problem.jumps:
        baseline = expm_multiply(
            -1j * problem.hamiltonian, columns, start=0, stop=times[-1], num=len(times)
        )
    p = _projector(c)
    rows = []
    for i, (rho, diag) in enumerate(zip(result.density_matrices, result.diagnostics, strict=True)):
        unitary = None
        if baseline is not None:
            unitary = np.linalg.norm(_density(baseline[i]) - rho)
            _check_close(unitary, 0)
        f = np.vdot(p, rho).real
        rows.append(
            dict(
                **_labels(c),
                time=times[i],
                F=f,
                loss=1 - f,
                trace_error=diag.trace_error,
                hermiticity_error=diag.hermiticity_error,
                min_eigenvalue=diag.min_eigenvalue,
                unitary_residual=unitary,
                split_endpoint_residual=restart,
                sampling_error=0.0,
            )
        )
    return rows


def passive(out, c, times, noise=None, label="phase", *, split=False):
    """One pulse followed by pumping, or continuous noise without a pulse."""
    phase = np.exp(-1j * np.pi * c.phase)
    columns = phase[:, None] * c.target if noise is None else c.target
    eta = 0 if noise is None else 0.05
    endpoints = []
    for gamma in (0, 1):
        jumps = [c.j] if gamma else []
        if noise is not None:
            jumps.append(np.sqrt(eta) * noise)
        problem = LindbladProblem(hamiltonian=c.h, jumps=jumps)
        rows = _observations(c, problem, columns, times, split=split and bool(gamma))
        f0 = rows[0]["F"]
        if noise is None:
            if 1 - f0 <= TOL or min(np.diff([r["F"] for r in rows])) < -TOL:
                raise ArithmeticError("No initial pulse loss or nonmonotone passive pumping")
            if not gamma:
                _check_close([r["F"] for r in rows], f0)
            for row in rows:
                row["recovery"] = (row["F"] - f0) / (1 - f0)
                row["pulse_angle"] = np.pi
        else:
            _check_close(f0, 1)
            p = _projector(c)
            x = noise @ c.target
            predicted = eta * np.linalg.norm(x - p @ x) ** 2 / c.target.shape[1]
            actual = -np.vdot(p, problem.sparse_rhs(_density(c.target))).real
            _check_close(actual, predicted)
            for row in rows:
                row.update(initial_loss_slope=actual, predicted_slope=predicted)
        for row in rows:
            out.row(
                "passive" if noise is None else "ongoing_noise",
                **row,
                error=label,
                eta=eta,
                gamma=gamma,
                kappa=0,
                epsilon=0,
            )
        endpoints.append(rows[-1]["F"])
    return endpoints


def components(c, drive, checks):
    """Frobenius components for mutually orthogonal projector monitors."""
    t = c.target
    observed = sum(checks)
    _check_close(sp.linalg.norm(observed @ observed - observed), 0)
    _check_close(np.linalg.norm(observed @ t), 0)
    x = drive @ t
    compressed = t.conj().T @ x
    detected = observed @ x
    blind = x - detected - t @ compressed
    d = t.shape[1]
    return dict(
        detected_norm=np.linalg.norm(detected),
        blind_norm=np.linalg.norm(blind),
        blind_squared_per_target=np.linalg.norm(blind) ** 2 / d,
        nonscalar_norm=np.linalg.norm(compressed - np.eye(d) * np.trace(compressed) / d),
    )


def active(out, c, error, drive, checks, rates, *, split=False, placement=None):
    """Compare each driven loss with the same drive at zero measurement rate."""
    metrics = components(c, drive, checks)
    out.row(
        "drive_components",
        **_labels(c),
        error=error,
        drive_hash=array_hash(drive),
        placement=placement,
        n_checks=len(checks),
        **metrics,
    )
    table = {"phase": "active", "link": "link_potential"}.get(error, "broadened_drives")
    times = np.linspace(0, 1, 11)
    eps = 0.1
    losses = {}
    for kappa in rates:
        jumps = [np.sqrt(kappa) * q for q in checks] if kappa else []
        problem = LindbladProblem(hamiltonian=c.h + eps * drive, jumps=jumps)
        rows = _observations(c, problem, c.target, times, split=split and kappa == max(rates))
        losses[kappa] = np.array([r["loss"] for r in rows])
        for row, base in zip(rows, losses[0], strict=True):
            out.row(
                table,
                **row,
                error=error,
                eta=0,
                gamma=0,
                kappa=kappa,
                epsilon=eps,
                n_checks=len(checks),
                relative_loss=row["loss"] / base if base > TOL else None,
            )
    return {k: loss[-1] for k, loss in losses.items()}


def additional_monitor(out, c):
    """Use an orthogonal second bright row that sees a blind part of the link error."""
    faces = (1, 3) if c.model.geometry == "square" else (3, 13)
    patch, output, j, _, count = certified_pair(c.model, faces)
    q2 = (j.conj().T @ j).tocsr()
    checks = (c.q, q2)
    dark = np.linalg.norm(q2 @ c.target)
    _check_close(dark, 0)
    _check_close(sp.linalg.norm(q2 @ c.q), 0)
    out.row(
        "operators",
        **_labels(c),
        role="additional_monitor",
        patch=patch,
        faces=faces,
        output=output,
        sources=(tuple(1 - b for b in output), output),
        compatible_exteriors_per_term=count,
        constraint_count_delta=0,
        exterior_mismatches=0,
        amplitudes=[-1 / np.sqrt(2)] * 2,
        q_hash=array_hash(q2),
        darkness=dark,
    )
    # At zero drive, Hermitian dark monitors have no inflow into the target.
    # Its entire orthogonal complement must be an invariant obstruction.
    report = diagnose_attractive_subspace(
        hamiltonian=c.h, jumps=checks, target_basis=c.target, tolerance=TOL
    )
    if report.invariant_obstruction_dimension != len(c.target) - c.target.shape[1]:
        raise ArithmeticError("Hermitian monitors incorrectly suggest population inflow")
    out.row("obstructions", **_labels(c), protocol="two_monitors", **report.to_summary_dict())
    return checks


def _broaden(out, c, times, rates, link):
    checks = additional_monitor(out, c)
    blind = components(c, link, checks)["blind_norm"]
    if blind >= components(c, link, [c.q])["blind_norm"] - TOL:
        raise ArithmeticError("Second row did not remove any undetected link leakage")
    active(out, c, "link_two_checks", link, checks, rates, placement=min(c.patch))
    # A displaced occupation commutes with the original check. The Hamiltonian
    # can still carry its initially invisible leakage into the bright subspace.
    displaced = next(i for i in range(c.basis.shape[1]) if i not in c.patch)
    occupation = sp.diags_array(c.basis[:, displaced].astype(float))
    _check_close(components(c, occupation, [c.q])["detected_norm"], 0)
    active(out, c, "displaced_link", occupation, [c.q], rates, placement=displaced)
    face = 1 if c.model.geometry == "square" else 3
    active(out, c, "resonance", sp.csr_array(c.model.flips[face]), [c.q], rates, placement=face)
    # The adjoint of the retargeted jump excites its own bright direction.
    excitation = c.j.conj().T
    parts = components(c, excitation, [c.q])
    if parts["detected_norm"] < TOL:
        raise ArithmeticError("Excitation did not change local bright weight")
    out.row("drive_components", **_labels(c), error="bright_noise", n_checks=1, **parts)
    passive(out, c, times, noise=excitation, label="bright_noise")
    # This bounded flippability potential preserves the manifold exactly while
    # splitting target energies. No dark monitor can detect the relative phase.
    faces = (0,) if c.model.geometry == "square" else (0, 8)
    diagonal = sum(c.model.flips[i].sum(axis=0) for i in faces) / len(faces)
    invisible = sp.diags_array(diagonal)
    parts = components(c, invisible, checks)
    _check_close(parts["detected_norm"] + parts["blind_norm"], 0)
    if parts["nonscalar_norm"] < TOL:
        raise ArithmeticError("Invisible control has no relative target phase")
    losses = active(out, c, "invisible_phase", invisible, checks, rates, placement=faces)
    _check_close(list(losses.values()), 0)


def run(out, profile):
    server = profile == "server"
    rates = (0, 2, 8, 32, 64) if server else (0, 64)
    times = np.arange(41) / 2
    out.metadata(
        "dimer_evolution",
        dict(
            solver="qlinks LindbladProblem, Krylov exponential, no state postprocessing",
            tolerance=TOL,
            passive_times=times,
            active_times=np.linspace(0, 1, 11),
            kappa_per_check=rates,
            gamma=(0, 1),
            eta=0.05,
            epsilon=0.1,
            additional_errors="tested" if server else "omitted in smoke",
            initial_state="P/d before pulse or drive",
            observable="Tr(P rho)",
        ),
    )
    for geometry in ("square", "honeycomb"):
        c = controls(geometry)
        characterize(out, controls(geometry, single=True))
        characterize(out, c)
        phase = sp.diags_array(c.phase)
        link = sp.diags_array(c.basis[:, min(c.patch)].astype(float))
        for noise in (None, phase):
            off, on = passive(out, c, times, noise=noise, split=server)
            if on <= off + TOL:
                raise ArithmeticError(f"{geometry}: pump did not improve endpoint population")
        for label, drive in (("phase", phase), ("link", link)):
            loss = active(
                out,
                c,
                label,
                drive,
                [c.q],
                rates,
                split=True,
                placement=c.patch if label == "phase" else min(c.patch),
            )
            if not 0 < loss[64] < loss[0]:
                raise ArithmeticError(f"{geometry}/{label}: unexpected monitored loss")
        expected_blind = 3 / 32 if geometry == "square" else 1 / 8
        _check_close(components(c, link, [c.q])["blind_squared_per_target"], expected_blind)
        if server:
            _broaden(out, c, times, rates, link)
