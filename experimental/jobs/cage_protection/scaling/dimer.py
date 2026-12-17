"""One coherent check on a periodic width-four strip, with and without recycling.

The square observable always averages the four vertical translates. The two
honeycomb sequences use different winding sectors and independent target tests.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from qlinks.lattice import HoneycombLattice, SquareLattice
from qlinks.open_system.diagnostics.attractive import diagnose_attractive_subspace
from qlinks.open_system.solvers import LindbladProblem

from ..dimer_controls import controls, pair_patterns
from ..dimer_dynamics import OPTIONS, TOL
from ..results import array_hash
from ..strip_dynamics import EPSILON, Stripe, loss_interval, stripe
from ..strip_rank import Transfer
from . import logical

TIMES = np.linspace(0, 1, 5)
KAPPA = 64


def _rule(lattice, faces, patch, output, winding, shell, dimension):
    """Resolve physical link IDs and retain the local pattern in face order."""
    square = isinstance(lattice, SquareLattice)
    pattern = dict(zip(patch, output, strict=True))
    local = tuple(tuple(pattern[j] for j in lattice.plaquettes[p].links) for p in faces)
    length = len(lattice.plaquettes) // 4
    dx = (faces[1] // 4 - faces[0] // 4) % length
    dy = (faces[1] - faces[0]) % 4
    # Two ordered placements per support when exchanging the faces is a translation.
    distinct = 2 * length if (2 * dx) % length == (2 * dy) % 4 == 0 else 4 * length
    signature = dict(
        face_offset=(dx, dy),
        output_by_face=local,
        coefficients=(-1 / np.sqrt(2),) * 2,
        monitor_coefficients=((0.5, 0.5), (0.5, 0.5)),
        phase_coefficients=(0.5, -0.5),
        norm=1.0,
        rate_per_check=1.0,
        kappa=KAPPA,
        epsilon=EPSILON,
        pulse_angle=np.pi,
    )
    return dict(
        geometry="square" if square else "honeycomb",
        width=4,
        boundary="periodic",
        winding=winding,
        shell=shell,
        target_dimension=dimension,
        faces=faces,
        support=patch,
        sources=(tuple(1 - b for b in output), output),
        output=output,
        translated_checks=1,
        oriented_placements=4 * length,
        distinct_translated_supports=distinct,
        rule_id="phase_control",
        rule_signature=signature,
        **signature,
    )


def square_rule(length):
    """Reflect the short-axis pair, including its output, as in strip_dynamics.stripe."""
    lattice = SquareLattice(length, 4, "periodic")
    faces = (8, 10)
    patch, parent = pair_patterns(*(lattice.plaquettes[p].links for p in faces))
    return _rule(lattice, faces, patch, tuple(1 - b for b in parent), (0, 0), length, 4)


def _embedded_jump(system, transfer):
    """Pair all exteriors independently of the previously assembled projector Q."""
    mask = sum(1 << j for j in system.patch)
    output = sum(b << j for j, b in zip(system.patch, system.output, strict=True))
    left, right = {}, {}
    for i, state in enumerate(transfer):
        if state & mask == output:
            right[state ^ output] = i
        elif state & mask == mask ^ output:
            left[state ^ (mask ^ output)] = i
    if not left or left.keys() != right.keys() or len(left) != system.exteriors:
        raise ArithmeticError("Pulse parents do not have identical compatible exteriors")
    a = np.fromiter(left.values(), np.int32)
    b = np.fromiter((right[k] for k in left), np.int32)
    if not (np.all(system.v[a] == 0.5) and np.all(system.v[b] == -0.5)):
        raise ArithmeticError("The pulse disagrees with the ordered local patterns")
    return sparse.csr_array(
        (np.full(2 * len(a), -1 / np.sqrt(2)), (np.tile(b, 2), np.r_[a, b])),
        shape=system.h.shape,
    )


def _build(case, target_dimension):
    length = case.length
    if case.sequence == "square":
        info, system = square_rule(length), stripe(length)
        jump = _embedded_jump(system, Transfer("square", length))
    elif case.sequence == "honeycomb_cut":
        system = stripe(length, "honeycomb")
        transfer = Transfer("honeycomb", length, (-2, 2 - length))
        jump = _embedded_jump(system, transfer)
        info = _rule(
            HoneycombLattice(length, 4, "periodic"),
            (0, 6),
            system.patch,
            system.output,
            transfer.winding,
            6,
            system.target.shape[1],
        )
    elif case.sequence == "honeycomb_winding" and length == 4:
        c = controls("honeycomb")
        active = tuple(
            map(int, np.flatnonzero(np.linalg.norm(c.phase[:, None] * c.target, axis=0) > TOL))
        )
        system = Stripe(
            length,
            c.h,
            c.q,
            c.target,
            c.phase,
            active,
            c.patch,
            c.output,
            c.exteriors,
            array_hash(c.basis),
        )
        jump = c.j
        info = _rule(
            c.model.model.lattice, c.faces, c.patch, c.output, (-2, 0), 4, c.target.shape[1]
        )
    else:
        raise ValueError(f"No certified two-face check for {case.key}")
    if (
        target_dimension != system.target.shape[1]
        or info["support"] != system.patch
        or info["output"] != system.output
    ):
        raise ArithmeticError("Target or local patch differs from the selected strip family")
    return info, system, jump


def _check(system, jump, shell):
    t, q = system.target, system.q
    # T† J = T† J (I-P) by darkness. Use only small Gram matrices.
    inlet = jump.conj().T @ t
    drive = system.v[:, None] * t
    response = q @ drive
    # For a normalized bright bra the squared inflow equals the output
    # mass. Cancellation fixes the other parent's weight to the same value.
    output = t[system.v == -0.5]
    output_mass = np.linalg.norm(output) ** 2
    residuals = dict(
        inflow_error=abs(np.linalg.norm(inlet) ** 2 - output_mass),
        response_error=abs(np.linalg.norm(response) ** 2 - output_mass / 2),
        orthonormality=np.linalg.norm(t.conj().T @ t - np.eye(t.shape[1])),
        energy_residual=np.linalg.norm(system.h @ t - 0.7 * shell * t),
        darkness=np.linalg.norm(jump @ t),
        monitor_darkness=np.linalg.norm(q @ t),
        effect_residual=sparse.linalg.norm(jump.conj().T @ jump - q),
        projector_residual=sparse.linalg.norm(q @ q - q),
        blind_response=np.linalg.norm(drive - response),
    )
    if not all(value <= TOL for value in residuals.values()):
        raise ArithmeticError(f"Dimer control validation failed: {residuals}")
    return dict(
        **residuals,
        direct_inflow=np.linalg.norm(inlet),
        monitor_response=np.linalg.norm(response),
        exteriors=system.exteriors,
        target_exteriors=np.count_nonzero(np.linalg.norm(output, axis=1) > TOL),
        allowed_outputs=True,
        active_columns=system.active,
        sector_dimension=len(t),
        target_hash=array_hash(t),
        basis_hash=system.basis_hash,
        jump_hash=array_hash(jump),
        tolerance=TOL,
    )


def _obstruction(out, case, system, jump):
    """Test the numerical invariant obstruction on the actual 4×4 strip target."""
    report = diagnose_attractive_subspace(
        hamiltonian=system.h, jumps=(jump,), target_basis=system.target, tolerance=TOL
    )
    if (
        not report.target_dark
        or not report.target_hamiltonian_invariant
        or report.max_invariant_obstruction_residual > TOL
    ):
        raise ArithmeticError("Invalid invariant-subspace diagnostic")
    extras = {}
    if report.invariant_obstruction_dimension:
        # Prefer a spectator that recycles internally to exercise non-dark traps.
        basis = report.invariant_obstruction_basis
        vector = basis @ np.linalg.svd(jump @ basis, full_matrices=False)[2][0].conj()
        rho = np.outer(vector, vector.conj())
        result = LindbladProblem(hamiltonian=system.h, jumps=[jump]).evolve(
            rho, np.array([0.0, 1.0]), options=OPTIONS
        )
        trapped = max(
            abs(np.trace(system.target.conj().T @ state @ system.target))
            for state in result.density_matrices
        )
        if trapped > TOL or not all(d.is_density_matrix for d in result.diagnostics):
            raise ArithmeticError("Inconsistent trapped-input verification")
        key = case.key + "_trapped"
        out.witness(key, vector)
        extras.update(
            trapped_population_max=trapped,
            trapped_input=key,
            trapped_jump_rate=np.linalg.norm(jump @ vector) ** 2,
            trapped_time=1.0,
        )
    out.row("size_obstructions", **case.fields, **report.to_summary_dict(), **extras)
    out.row(
        "size_coverage",
        **case.fields,
        experiment="obstruction",
        method=report.algorithm,
        status="complete",
        invariant_obstruction_dimension=report.invariant_obstruction_dimension,
        target_dimension=system.target.shape[1],
        sector_dimension=len(system.target),
    )


def pulse_bounds(system, jump, energy, times):
    """Bound unconditional population gains from a phase pulse on the target mixture.

    P=TT† commutes with H and JP=0, so F'=Tr(P J rho J†). Retain the
    no-click term x=exp[(G+iE)t]x0 in rho. The lower bound integrates
    T†Jx with an augmented sparse exponential and uses Cauchy-Schwarz
    separately on each interval. After a first click the target weight
    is at most r=||T†J||²_op since J is a partial isometry. The remaining
    evolution satisfies F' <= r(1-F), giving an upper bound on all returns.

    The compressed no-click amplitude and Gram matrices retain coherences
    for the isolated-reference test. Inactive input columns are unchanged.
    """
    if len(times) == 0 or times[0] != 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Pulse times must start at zero and increase strictly")
    t = system.target
    n, k = t.shape
    active = list(system.active)
    row = sparse.csr_array((jump.conj().T @ t).conj().T)
    rate = np.linalg.eigvalsh((row @ row.conj().T).toarray())[-1]
    gen = -1j * system.h - 0.5 * system.q
    gen.setdiag(gen.diagonal() + 1j * energy)
    block = sparse.bmat([[gen, None], [row, sparse.csr_array((k, k))]], format="csr")
    del gen
    state = np.zeros((n + k, len(active)), complex)
    state[:n] = np.exp(-1j * np.pi * system.v)[:, None] * t[:, active]
    amplitudes = np.tile(np.eye(k, dtype=complex), (len(times), 1, 1))
    survival = amplitudes.copy()
    integrated = np.zeros_like(amplitudes)
    bounds = []
    gain = 0.0
    for i, time in enumerate(times):
        if i:
            step = time - times[i - 1]
            state[n:] = 0
            state = expm_multiply(step * block, state)
            integrated[i][:, active] = state[n:]
            gain += np.linalg.norm(state[n:]) ** 2 / (k * step)
        x = state[:n]
        amplitudes[i][:, active] = t.conj().T @ x
        survival[i][np.ix_(active, active)] = x.conj().T @ x
        click = 1 - np.trace(survival[i]).real / k
        initial = np.linalg.norm(amplitudes[0]) ** 2 / k
        if not -TOL <= click <= 1 + TOL or np.linalg.norm(amplitudes[i] - amplitudes[0]) > TOL:
            raise ArithmeticError("No-click survival or dark target amplitude drift")
        click = np.clip(click, 0.0, 1.0) if i else 0.0
        high = min(1, initial + click * (1 - (1 - rate) * np.exp(-rate * time)))
        if initial + gain > high + TOL:
            raise ArithmeticError("Inconsistent bounds on pulse recovery")
        bounds.append((initial + gain, high, click))
    return bounds, amplitudes, survival, integrated


def _reference(system, jump, recovery, enabled):
    if recovery:
        h, channel = system.h, jump
        columns = np.exp(-1j * np.pi * system.v)[:, None] * system.target
    else:
        h, channel = system.driven, np.sqrt(KAPPA) * system.q
        columns = system.target
    initial = columns @ columns.conj().T / columns.shape[1]
    problem = LindbladProblem(hamiltonian=h, jumps=[channel] if enabled else [])
    return problem.evolve(initial, TIMES, options=OPTIONS)


def _curves(out, case, system, jump, experiment, enabled, bounds):
    recovery = experiment == "recovery"
    label = dict(
        **case.fields,
        experiment=experiment,
        probe="phase_pulse" if recovery else "phase_drive",
        protocol=("pump" if recovery else "monitor") + ("_on" if enabled else "_off"),
        initial="target_mixture",
        gamma=int(recovery and enabled),
        kappa=KAPPA if enabled and not recovery else 0,
        epsilon=0.0 if recovery else EPSILON,
        pulse_angle=np.pi if recovery else 0.0,
        target_dimension=system.target.shape[1],
        sector_dimension=len(system.target),
    )
    exact = _reference(system, jump, recovery, enabled) if case.length == 4 else None
    for i, (time, (lo, hi, click)) in enumerate(zip(TIMES, bounds, strict=True)):
        if not recovery:
            lo, hi = 1 - hi, 1 - lo
        if not -TOL <= lo <= hi + TOL <= 1 + 2 * TOL:
            raise ArithmeticError(f"Nonphysical population interval for {label} at t={time}")
        if not enabled:
            if click > TOL:
                raise ArithmeticError("Nonzero click probability with controls disabled")
            click = 0.0
        out.row(
            "size_curves",
            **label,
            time=time,
            method="first_click_bound",
            target_lower=lo,
            target_upper=hi,
            loss_lower=1 - hi,
            loss_upper=1 - lo,
            first_click_probability=click,
        )
        if exact is None:
            continue
        diag = exact.diagnostics[i]
        weight = np.trace(system.target.conj().T @ exact.density_matrices[i] @ system.target).real
        if not diag.is_density_matrix or not lo - TOL <= weight <= hi + TOL:
            raise ArithmeticError(f"Density benchmark failed for {label} at t={time}")
        out.row(
            "size_curves",
            **label,
            time=time,
            method="exact_density",
            target_population=weight,
            loss=1 - weight,
            trace_error=diag.trace_error,
            hermiticity_error=diag.hermiticity_error,
            min_eigenvalue=diag.min_eigenvalue,
        )


def run(out, case, target_dimension):
    """Run only after the strip target and memory preflights have passed."""
    info, system, jump = _build(case, target_dimension)
    out.row(
        "size_rules",
        **case.fields,
        **info,
        method="full_sector",
        **_check(system, jump, info["shell"]),
    )
    out.row(
        "size_coverage",
        **case.fields,
        experiment="rules",
        method="full_sector",
        status="complete",
        sector_dimension=len(system.target),
        target_dimension=target_dimension,
    )
    if case.length == 4:
        _obstruction(out, case, system, jump)
    pulse, amplitudes, survival, integrated = pulse_bounds(system, jump, 0.7 * info["shell"], TIMES)
    for enabled in (False, True):
        _curves(
            out,
            case,
            system,
            jump,
            "recovery",
            enabled,
            pulse if enabled else [pulse[0]] * len(TIMES),
        )
        driven = [(0, 0, 0)] + [
            loss_interval(system, KAPPA if enabled else 0, t) for t in TIMES[1:]
        ]
        _curves(out, case, system, jump, "monitoring", enabled, driven)
    methods = ("first_click_bound", "exact_density") if case.length == 4 else ("first_click_bound",)
    for experiment in ("recovery", "monitoring"):
        for method in methods:
            out.row(
                "size_coverage",
                **case.fields,
                experiment=experiment,
                method=method,
                status="complete",
                target_dimension=target_dimension,
                sector_dimension=len(system.target),
            )
    logical.dimer(out, case, system, jump, TIMES, amplitudes, survival, integrated)
