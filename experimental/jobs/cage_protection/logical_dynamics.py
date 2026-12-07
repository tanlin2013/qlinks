"""Tomography of the pulsed dimer qubit after unconditioned passive evolution."""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import expm_multiply

from qlinks.open_system.solvers import LindbladEvolutionOptions, LindbladProblem

from .dimer_codes import balanced_encoding
from .dimer_controls import controls
from .results import array_hash

TOL = 1e-10
PROBES = np.array([[1, 0], [0, 1], [1, 1], [1, 1j]], dtype=complex)
PROBES[2:] /= np.sqrt(2)
OPTIONS = LindbladEvolutionOptions(
    method="krylov", enforce_hermiticity=False, renormalize_trace=False
)


def reconstruct_channel(outputs):
    """Recover a normalized reference × (qubit + erasure) Choi matrix.

    The four probe outputs must be in the order 0, 1, +, +i. In particular
    2 rho(+i) - rho(0) - rho(1) gives the image of Pauli Y.
    """
    zero, one, plus, plus_i = outputs
    x = 2 * plus - zero - one
    y = 2 * plus_i - zero - one
    choi = np.block([[zero, (x + 1j * y) / 2], [(x - 1j * y) / 2, one]]) / 2
    partial = np.trace(choi.reshape(2, 3, 2, 3), axis1=1, axis2=3)
    tp = float(np.linalg.norm(partial - np.eye(2) / 2))
    herm = float(np.linalg.norm(choi - choi.conj().T))
    minimum = float(np.linalg.eigvalsh(choi)[0])
    if max(tp, herm, -minimum) > TOL:
        raise ArithmeticError(f"Invalid logical channel: {tp=}, {herm=}, {minimum=}")
    bell = np.eye(2, 3).ravel() / np.sqrt(2)
    success = float(np.trace((zero + one)[:2, :2]).real / 2)
    fidelity = float(np.vdot(bell, choi @ bell).real)
    if fidelity > success + TOL:
        raise ArithmeticError("Bell overlap exceeds the probability of returning to the code")
    return choi, dict(
        code_probability=success,
        entanglement_fidelity=fidelity,
        tp_residual=tp,
        choi_hermiticity_error=herm,
        choi_min_eigenvalue=minimum,
    )


def _probes(control, words, gamma, times):
    """Use the entire winding sector. Decode leakage to an orthogonal flag."""
    problem = LindbladProblem(hamiltonian=control.h, jumps=[control.j] if gamma else [])
    pulsed = np.exp(-1j * np.pi * control.phase)[:, None] * words
    decoded = np.zeros((len(times), 4, 3, 3), dtype=complex)
    populations = np.empty((len(times), 4))
    unitary_error = 0.0 if not gamma else None
    for k, probe in enumerate(PROBES):
        initial = pulsed @ probe
        result = problem.evolve(np.outer(initial, initial.conj()), times, options=OPTIONS)
        if not all(diag.is_density_matrix for diag in result.diagnostics):
            raise ArithmeticError("Unphysical logical probe evolution")
        for i, rho in enumerate(result.density_matrices):
            if not gamma:
                state = expm_multiply(-1j * times[i] * control.h, initial)
                unitary_error = max(
                    unitary_error, float(np.linalg.norm(rho - np.outer(state, state.conj())))
                )
            block = words.conj().T @ rho @ words
            decoded[i, k, :2, :2] = block
            decoded[i, k, 2, 2] = np.trace(rho) - np.trace(block)
            populations[i, k] = np.trace(control.target.conj().T @ rho @ control.target).real
    if not gamma and unitary_error > TOL:
        raise ArithmeticError("Pump-off probe disagrees with direct unitary evolution")
    return decoded, populations, unitary_error


def run(out, profile):
    """Measure code success, full target population and unconditional Bell overlap."""
    times = np.array([0.0, 0.25]) if profile == "smoke" else np.array([0.0, 10.0, 20.0])
    for geometry in ("square", "honeycomb"):
        control = controls(geometry)
        _, words = balanced_encoding(control.model)
        # Under the ideal evolution both words acquire the same phase.
        np.testing.assert_allclose(control.h @ words, 2.8 * words, atol=TOL, rtol=0)
        np.testing.assert_allclose(control.j @ words, 0, atol=TOL, rtol=0)
        key = f"logical_{geometry}"
        out.witness(f"{key}_words", words)
        out.witness(f"{key}_basis", control.basis)
        out.metadata(
            key,
            dict(
                times=times,
                sector="periodic 4x4, native DFS, fixed winding",
                winding=(0, 0) if geometry == "square" else (-2, 0),
                target_dimension=control.target.shape[1],
                kinetic=-1.0,
                potential=0.7,
                probes=["0", "1", "+", "+i"],
                pulse="exp(-i pi V)",
                patch=control.patch,
                h_hash=array_hash(control.h),
                j_hash=array_hash(control.j),
                phase_hash=array_hash(control.phase),
                target_hash=array_hash(control.target @ control.target.conj().T),
                tolerance=TOL,
                solver="full sector, sparse expm_multiply",
                ideal="identity after common phase",
                decoder="C^dagger rho C plus trace outside C on a third orthogonal flag",
                choi="unit trace, reference first, output order 0,1,erasure. No postselection.",
            ),
        )
        pulse_block = words.conj().T @ (np.exp(-1j * np.pi * control.phase)[:, None] * words)
        pulse_fidelity = abs(np.trace(pulse_block) / 2) ** 2
        for gamma in (0, 1):
            outputs, targets, unitary_error = _probes(control, words, gamma, times)
            for i, time in enumerate(times):
                choi, metrics = reconstruct_channel(outputs[i])
                if not gamma or not i:
                    np.testing.assert_allclose(
                        metrics["entanglement_fidelity"], pulse_fidelity, atol=TOL, rtol=0
                    )
                code = np.trace(outputs[i, :, :2, :2], axis1=1, axis2=2).real
                if np.any(code > targets[i] + TOL):
                    raise ArithmeticError("Code probability exceeds target population")
                name = f"{key}_gamma{gamma}_step{i}_choi"
                out.witness(name, choi)
                out.row(
                    "logical_recovery",
                    model=geometry,
                    case="phase_pulse",
                    length=4,
                    width=4,
                    time=time,
                    gamma=gamma,
                    **metrics,
                    full_target_population=targets[i, :2].mean(),
                    code_by_probe=code,
                    target_by_probe=targets[i],
                    choi_key=name,
                    unitary_error=unitary_error,
                )
