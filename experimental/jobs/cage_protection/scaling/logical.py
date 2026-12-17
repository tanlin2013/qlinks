"""Finite-time erasure-decoded Bell overlap for the same input as both populations.

The decoder keeps the code block and puts all leakage in an orthogonal flag.
The flag contributes zero to the Bell overlap. No return probability divides it.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy import linalg, sparse

from qlinks.open_system.solvers import LindbladProblem

from ..dimer_codes import balanced_encoding
from ..dimer_model import build_dimer
from ..logical_dynamics import OPTIONS, TOL, _probes, reconstruct_channel
from ..results import array_hash
from ..spin_deformation_model import build_sector
from ..spin_kl import tower_coefficients
from .spin_rules import record_rules


def _point(target, code, bell):
    if not (-TOL <= bell and bell <= code + TOL and code <= target + TOL and target <= 1 + TOL):
        raise ArithmeticError(f"Invalid reference observables: {target=}, {code=}, {bell=}")
    return dict(target_population=target, code_probability=code, bell_overlap=bell)


def run(out, case):
    """Carry a Bell pair on S_1, S_(L-1) through the two physical error images.

    The input after either error is an isometry on this qubit. Each word has
    squared source norm 2/L, and the magnetizations of the words differ.
    In the joint state, reference 0 always labels the lower sector and 1 the
    upper sector. Restricting to these two correlated blocks is exact. A single
    physical jump has BOTH sectors as diagonal blocks, preserving their cross
    term. Treating the sectors as distinct jumps would measure the reference.
    """
    length = case.length
    meta = dict(**case.fields, experiment="logical", encoding="S_1,S_(L-1)")
    if length - 2 <= 2:
        out.row(
            "size_coverage",
            **meta,
            method="eligibility",
            status="no_encoding",
            reason="Two interior rungs separated by more than two raises required by spin_kl",
        )
        return
    coefficients = tower_coefficients(length, 1)
    sectors = [
        build_sector(length, int(n), "periodic")
        for n in np.flatnonzero(np.any(coefficients, axis=1))
    ]
    for sector in sectors:
        record_rules(out, case, sector, monitor_rate=0.0)
    out.row(
        "size_coverage",
        **case.fields,
        experiment="rules",
        method="translated_matrix_elements",
        status="complete",
        target_dimension=2,
        sector_dimension=sum(len(s.target) for s in sectors),
    )
    lower, upper = sectors
    if lower.bonds != upper.bonds:
        raise ArithmeticError("Mismatched bonds on logical sectors")
    h = sparse.block_diag([s.hamiltonian for s in sectors], format="csr")
    jumps = [
        sparse.block_diag(pair, format="csr")
        for pair in zip(lower.preparation, upper.preparation, strict=True)
    ]
    words = linalg.block_diag(lower.target[:, None], upper.target[:, None])
    np.testing.assert_allclose(words.conj().T @ words, np.eye(2), atol=TOL, rtol=0)
    meta.update(
        method="exact_density",
        sector=[2 - length, length - 2],
        target_dimension=2,
        dimension=len(words),
        channels=len(jumps),
        reference_dimension=2,
        code_dimension=2,
        code_hash=array_hash(words),
        normalization_squared=2 / length,
        initial="normalized_error_on_bell",
        decoder="erasure",
    )
    times = np.linspace(0, 20, 41)
    for gamma in (0, 1):
        problem = LindbladProblem(hamiltonian=h, jumps=jumps if gamma else [])
        policy = dict(protocol="pump_on" if gamma else "pump_off", rate_per_channel=gamma)
        for name, probe in (("kinetic", "gradient"), ("potential", "shell_defect")):
            initial = np.concatenate([s.sources[name] for s in sectors]) / np.sqrt(2)
            np.testing.assert_allclose(words.conj().T @ initial, 0, atol=TOL, rtol=0)
            result = problem.evolve(np.outer(initial, initial.conj()), times, options=OPTIONS)
            for time, rho, check in zip(
                times, result.density_matrices, result.diagnostics, strict=True
            ):
                if not check.is_density_matrix:
                    raise ArithmeticError(f"Nonphysical joint state at {time=}")
                # Tracing over orthogonal magnetization spaces kills the reference
                # off-diagonal. Each diagonal weight must remain exactly 1/2.
                reference = rho.diagonal().reshape(2, -1).sum(axis=1)
                np.testing.assert_allclose(reference, 0.5, atol=TOL, rtol=0)
                block = words.conj().T @ rho @ words
                code = np.trace(block).real
                bell = block.sum().real / 2
                if not gamma and code > TOL:
                    raise ArithmeticError("The free evolution returned weight to a dark eigenspace")
                out.row(
                    "size_curves",
                    **meta,
                    **policy,
                    probe=probe,
                    time=time,
                    **_point(code, code, bell),
                    trace_error=check.trace_error,
                    hermiticity_error=check.hermiticity_error,
                    min_eigenvalue=check.min_eigenvalue,
                    reference_error=np.max(abs(reference - 0.5)),
                    coherence_real=block[0, 1].real,
                    coherence_imag=block[0, 1].imag,
                )
    out.row("size_coverage", **meta, status="complete")


def _weights(mix, amplitudes):
    """Three unnormalized projections for a single Kraus matrix on a Bell input."""
    target = amplitudes @ mix
    code = mix.conj().T @ target
    return dict(
        target=np.linalg.norm(target) ** 2 / 2,
        code=np.linalg.norm(code) ** 2 / 2,
        bell=abs(np.trace(code)) ** 2 / 4,
    )


def _interval(mix, amplitudes, survival, gain):
    """Project the unnormalized no-click Bell state, then bound all click histories.

    In target coordinates mix=C, and amplitudes=A is the target block of
    the pulsed no-click propagator. The two reference components project onto
    the columns of AC/sqrt(2). Every effect considered lies between 0 and I,
    so histories with at least one click contribute at most their total mass.

    For the Bell overlap, rotate code coordinates to diagonalize the click
    effect with eigenvalues p_j. For each word j the diagonal entries of
    all click Kraus matrices form a vector of norm at most sqrt(p_j). The
    vector of Kraus traces then has norm at most sum_j sqrt(p_j). This
    tightens the Bell bound when only one logical direction can click.
    """
    effect = np.eye(2) - mix.conj().T @ survival @ mix
    probabilities = np.linalg.eigvalsh(effect)
    if np.linalg.norm(effect - effect.conj().T) > TOL or not (
        -TOL <= probabilities[0] <= probabilities[1] <= 1 + TOL
    ):
        raise ArithmeticError("Invalid first-click effect")
    probabilities = np.clip(probabilities, 0, 1)
    mass = probabilities.mean()
    bell_bound = np.sqrt(probabilities).mean() ** 2
    lower = _weights(mix, amplitudes)
    _point(lower["target"], lower["code"], lower["bell"])
    if lower["target"] + mass > 1 + TOL:
        raise ArithmeticError("Invalid no-click contraction")
    fields = dict(first_click_probability=mass, click_effect_eigenvalues=probabilities)
    for name, value in lower.items():
        fields[f"{name}_lower"] = min(1.0, value + gain[name])
        fields[f"{name}_upper"] = min(1.0, value + (bell_bound if name == "bell" else mass))
        if fields[f"{name}_lower"] > fields[f"{name}_upper"] + TOL:
            raise ArithmeticError(f"Inconsistent logical bounds on {name}")
    return fields


def dimer(out, case, system, jump, times, amplitudes, survival, integrated):
    """Reuse the physical sparse pulse histories. Cross-check by tomography at 4x4."""
    n, dimension = system.target.shape
    meta = dict(
        **case.fields,
        experiment="logical",
        dimension=n,
        target_dimension=dimension,
    )
    if dimension < 2:
        out.row(
            "size_coverage",
            **meta,
            method="eligibility",
            status="no_encoding",
            reason="Target has fewer than two orthogonal words",
        )
        return
    if case.sequence == "honeycomb_winding":
        # Native 4x4 single-link balanced encoding in the original column order.
        model = build_dimer("honeycomb")
        np.testing.assert_allclose(system.target, model.target, atol=TOL, rtol=0)
        mix, _ = balanced_encoding(model)
        encoding = "balanced_link"
    else:
        # Match the first two vertical translates in strips.square_trial or
        # span the entire two-dimensional kernel for the alternative cut.
        mix = np.eye(dimension, 2)
        encoding = "translates_0_1" if case.sequence == "square" else "cut_kernel_0_1"
    np.testing.assert_allclose(mix.conj().T @ mix, np.eye(2), atol=TOL, rtol=0)
    meta.update(
        code_dimension=2,
        reference_dimension=2,
        encoding=encoding,
        initial="phase_pulse_on_bell",
        decoder="erasure",
        code_coefficients=mix,
    )
    control = SimpleNamespace(h=system.h, j=jump, phase=system.v, target=system.target)
    for gamma in (0, 1):
        policy = dict(
            probe="phase_pulse",
            protocol="pump_on" if gamma else "pump_off",
            rate_per_channel=gamma,
        )
        if case.length == 4:
            decoded, populations, _ = _probes(control, system.target @ mix, gamma, times)
        gain = dict(target=0.0, code=0.0, bell=0.0)
        histories = zip(times, amplitudes, survival, integrated, strict=True)
        for i, (time, a, b, step) in enumerate(histories):
            # Free propagation preserves the projected amplitudes up to a common phase.
            if not gamma:
                a, b = amplitudes[0], np.eye(dimension)
            elif i:
                # T† exp(G s) = exp(-i E s) T†. For each projection the exactly
                # one-click term is an integral of a squared norm. Bound it from
                # below by the squared norm of the integral divided by the step.
                for name, weight in _weights(mix, step).items():
                    gain[name] += weight / (time - times[i - 1])
            bounds = _interval(mix, a, b, gain)
            out.row(
                "size_curves",
                **meta,
                **policy,
                time=time,
                method="first_click_bound",
                **bounds,
            )
            if case.length == 4:
                _, diagnostics = reconstruct_channel(decoded[i])
                code = diagnostics.pop("code_probability")
                bell = diagnostics.pop("entanglement_fidelity")
                target = populations[i, :2].mean()
                for key, value in zip(
                    ("target", "code", "bell"), (target, code, bell), strict=True
                ):
                    if not bounds[key + "_lower"] - TOL <= value <= bounds[key + "_upper"] + TOL:
                        raise ArithmeticError(f"{key} outside first-click bounds at {time=}")
                out.row(
                    "size_curves",
                    **meta,
                    **policy,
                    time=time,
                    method="exact_density",
                    **_point(target, code, bell),
                    **diagnostics,
                )
    out.row("size_coverage", **meta, method="first_click_bound", status="complete")
    if case.length == 4:
        out.row("size_coverage", **meta, method="exact_density", status="complete")
