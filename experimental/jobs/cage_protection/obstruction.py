"""Independent finite-sector checks for dark and invariant obstructions."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import scipy.linalg as la

from qlinks.open_system.diagnostics.attractive import diagnose_attractive_subspace
from qlinks.open_system.solvers import LindbladEvolutionOptions, LindbladProblem

from .dimer_controls import controls
from .results import array_hash

# A projector distance depends on the gap to the next energy and can exceed
# the local singular-value threshold even when the closure residual is tiny.
PROJECTOR_TOLERANCE = 1e-8


def adjoint_span(target, operators, tolerance=1e-10, *, exclude=None):
    """Close target columns under adjoints by reorthogonalized block Arnoldi.

    For a verified invariant spectator space, its orthogonal complement is
    invariant under every adjoint. Explicit deflation suppresses amplification
    of roundoff along high powers of the no-click generator. The residuals
    against the *original* operators must still be checked after closure.
    """
    target = np.asarray(target, dtype=complex)
    if target.ndim == 1:
        target = target[:, None]
    adjoints = [op.conj().T for op in operators]
    basis, s, _ = np.linalg.svd(target, full_matrices=False)
    basis = basis[:, s > tolerance]
    if not basis.size:
        raise ValueError("The target must have positive rank")
    locked = np.empty((len(target), 0)) if exclude is None else exclude
    if np.linalg.norm(locked.conj().T @ basis) > tolerance:
        raise ValueError("The target overlaps the excluded invariant subspace")
    frontier = basis
    log = []
    while adjoints and basis.shape[1] + locked.shape[1] < len(target):
        block = np.hstack([op @ frontier for op in adjoints])
        known = np.column_stack((basis, locked))
        for _ in range(2):
            block -= known @ (known.conj().T @ block)
        vectors, s, _ = np.linalg.svd(block, full_matrices=False)
        r = int(np.count_nonzero(s > tolerance))
        log.append(
            dict(
                rank=basis.shape[1],
                added=r,
                min_kept=float(s[r - 1]) if r else None,
                max_discarded=float(s[r]) if r < len(s) else None,
            )
        )
        if not r:
            break
        if r > len(target) - known.shape[1]:
            raise ArithmeticError("Adjoint span exceeded the accessible sector dimension")
        frontier = vectors[:, :r]
        frontier = np.linalg.qr(frontier - known @ (known.conj().T @ frontier))[0]
        basis = np.column_stack((basis, frontier))
    return basis, log


def energy_dark_basis(h, j, tolerance):
    """Resolve the full Hamiltonian first, independently of the package test."""
    energies, vectors = np.linalg.eigh(h)
    pieces = []
    log = []
    start = 0
    while start < len(energies):
        stop = int(np.searchsorted(energies, energies[start] + tolerance, side="right"))
        block = vectors[:, start:stop]
        _, s, vh = np.linalg.svd(j @ block, full_matrices=False)
        rank = int(np.count_nonzero(s > tolerance))
        if rank < len(s):
            pieces.append(block @ vh.conj().T[:, rank:])
        log.append(
            dict(
                energy=float(energies[start]),
                degeneracy=len(s),
                rank=rank,
                min_kept=float(s[rank - 1]) if rank else None,
                max_discarded=float(s[rank]) if rank < len(s) else None,
            )
        )
        start = stop
    if not pieces:
        return vectors[:, :0], log
    return np.column_stack(pieces), log


def verify_integer_witness(h10, j_sqrt2, columns, pivots):
    """Verify exact identities using Python integers including all intermediate products."""
    for matrix in (h10, j_sqrt2, columns, pivots):
        if not np.issubdtype(np.asarray(matrix).dtype, np.integer):
            raise TypeError("Integer witness verification requires integer arrays")
    x = columns.astype(object)
    d = x[pivots]
    diagonal = np.diag(d)
    if not len(diagonal) or np.any(diagonal == 0) or not np.array_equal(d, np.diag(diagonal)):
        raise ArithmeticError("Pivot block must be invertible and diagonal")
    if np.any(j_sqrt2.astype(object) @ x):
        raise ArithmeticError("Integer witness is not dark")
    hx = h10.astype(object) @ x
    denominator = math.lcm(*diagonal)
    if not np.array_equal(denominator * hx, (x * (denominator // diagonal)) @ hx[pivots]):
        raise ArithmeticError("Integer witness is not invariant under H")


def integer_witness(h, j, basis):
    """Recover rational coordinates by pivoting. Only exact checks certify the result."""
    if not basis.shape[1]:
        raise ArithmeticError("No candidate invariant columns")
    pivots = la.qr(basis.T, pivoting=True, mode="economic")[2][: basis.shape[1]]
    reduced = np.linalg.solve(basis[pivots].T, basis.T).T
    denominators = [
        math.lcm(*(Fraction(float(value)).limit_denominator(1000).denominator for value in col))
        for col in reduced.real.T
    ]

    def integral(matrix):
        rounded = np.rint(matrix.real)
        if np.max(np.abs(matrix - rounded)) > 1e-8:
            raise ArithmeticError("Inexact conversion to integer coordinates")
        return rounded.astype(np.int64)

    columns = integral(reduced * denominators)
    h10, j_sqrt2 = integral(10 * h), integral(np.sqrt(2) * j)
    verify_integer_witness(h10, j_sqrt2, columns, pivots)
    return dict(h10=h10, j_sqrt2=j_sqrt2, columns=columns, pivots=pivots)


def _leak(operator, basis):
    image = operator @ basis
    return float(np.linalg.norm(image - basis @ (basis.conj().T @ image)))


def _spectator(c, dark, tolerance):
    """Evolve one rank-one spectator unconditionally using the full generator."""
    block = dark.conj().T @ (c.h @ dark)
    _, v = np.linalg.eigh(block)
    psi = dark @ v[:, 0]
    rho = np.outer(psi, psi.conj())
    problem = LindbladProblem(hamiltonian=c.h, jumps=(c.j,))
    result = problem.evolve(
        rho,
        np.array([0.0, 1.0]),
        options=LindbladEvolutionOptions(
            method="krylov", enforce_hermiticity=False, renormalize_trace=False
        ),
    )
    final = result.density_matrices[-1]
    check = result.diagnostics[-1]
    residuals = dict(
        spectator_rhs=np.linalg.norm(problem.sparse_rhs(rho)),
        spectator_distance=np.linalg.norm(final - rho),
        spectator_target_weight=abs(np.trace(c.target.conj().T @ final @ c.target)),
        spectator_trace_error=check.trace_error,
        spectator_hermiticity_error=check.hermiticity_error,
    )
    if not check.is_density_matrix or max(residuals.values()) > tolerance:
        raise ArithmeticError(f"Spectator failed stationarity: {residuals}")
    return psi, dict(**residuals, spectator_time=1.0, spectator_min_eigenvalue=check.min_eigenvalue)


def _compare(c, target, dark, tolerance):
    report = diagnose_attractive_subspace(
        hamiltonian=c.h, jumps=(c.j,), target_basis=target, tolerance=tolerance
    )
    g = -1j * c.h - 0.5 * c.q
    reachable, log = adjoint_span(target, (c.j, g), tolerance, exclude=dark)
    forward = report.invariant_obstruction_basis
    if (
        report.target_attractive_certified
        or not report.target_dark
        or not report.target_hamiltonian_invariant
        or not dark.shape[1]
        or forward.shape[1] < dark.shape[1]
        or forward.shape[1] + reachable.shape[1] != len(target)
    ):
        raise ArithmeticError(f"Inconsistent obstruction ranks: {report.to_summary_dict()}")
    errors = dict(
        forward_j_closure=_leak(c.j, forward),
        forward_g_closure=_leak(g, forward),
        forward_target_overlap=np.linalg.norm(target.conj().T @ forward),
        forward_orthogonality=np.linalg.norm(forward.conj().T @ forward - np.eye(forward.shape[1])),
        adjoint_j_closure=_leak(c.j.conj().T, reachable),
        adjoint_g_closure=_leak(g.conj().T, reachable),
        adjoint_orthogonality=np.linalg.norm(
            reachable.conj().T @ reachable - np.eye(reachable.shape[1])
        ),
        dark_j_residual=np.linalg.norm(c.j @ dark),
        dark_h_closure=_leak(c.h, dark),
        dark_target_overlap=np.linalg.norm(target.conj().T @ dark),
    )
    if max(errors.values()) > tolerance:
        raise ArithmeticError(f"Original-sector closure check failed: {errors}")
    overlap = np.linalg.norm(forward.conj().T @ reachable)
    if overlap > PROJECTOR_TOLERANCE:
        raise ArithmeticError(f"Adjoint and forward subspaces disagree: {overlap}")
    return dict(
        **errors,
        forward_adjoint_overlap=overlap,
        projector_tolerance=PROJECTOR_TOLERANCE,
        algorithm=report.algorithm,
        no_inflow_dimension=report.no_inflow_dimension,
        forward_iterations=report.invariant_fixed_point_iterations,
        invariant_obstruction_dimension=forward.shape[1],
        old_h_invariant_kernel_dimension=report.old_h_invariant_kernel_dimension,
        adjoint_rank=reachable.shape[1],
        adjoint_rank_log=log,
        target_attractive_certified=report.target_attractive_certified,
        direct_inflow_norm=report.total_target_directed_inflow_norm,
    )


def run(out, profile):
    """Compare independent ranks, exact lower bounds and stationary spectators."""
    seed = 1234
    rng = np.random.default_rng(seed)
    tolerances = (1e-10, 1e-9) if profile == "smoke" else (1e-10, 1e-9, 1e-11, 1e-8)
    out.metadata(
        "obstruction",
        dict(
            seed=seed,
            tolerance=tolerances,
            norm="Frobenius",
            time_unit="hopping^-1",
            evolution="unit-rate coherent pump, Krylov, unconditional",
            deflation="Forward locks H eigenblocks. Adjoint locks integer witnesses.",
            witness="10H, sqrt(2)J, integer columns and zero-based pivot rows in witnesses.npz",
        ),
    )
    for geometry in ("square", "honeycomb"):
        for single in (True, False):
            c = controls(geometry, single=single)
            h, j = c.h.toarray(), c.j.toarray()
            k = c.target.shape[1]
            case = "single" if single else f"multi{k}"
            prefix = f"obstruction_{geometry}_{case}"
            out.metadata(
                prefix,
                dict(
                    h_hash=array_hash(c.h),
                    j_hash=array_hash(c.j),
                    p_hash=array_hash(c.target @ c.target.conj().T),
                    basis_hash=array_hash(c.basis),
                    patch=c.patch,
                    boundary="periodic",
                    winding=(0, 0) if geometry == "square" else (-2, 0),
                    basis="native binary link occupancy, one covering per row",
                    hopping=1.0,
                    potential=0.7,
                    width=4,
                    length=4,
                ),
            )
            expected = 39 if geometry == "square" else 26
            raw, _ = energy_dark_basis(h, j, tolerances[0])
            data = integer_witness(h, j, raw)
            witness = np.linalg.qr(data["columns"])[0]
            if witness.shape[1] != expected:
                raise ArithmeticError(f"{prefix}: unexpected integer witness rank")
            dark = witness @ la.null_space(c.target.conj().T @ witness, rcond=tolerances[0])
            if dark.shape[1] != expected - k:
                raise ArithmeticError(
                    f"{prefix}: spectator rank inconsistent with target dimension"
                )
            psi, stationary = _spectator(c, dark, tolerances[0])
            for name, x in dict(**data, spectator=psi, target=c.target, basis=c.basis).items():
                out.witness(f"{prefix}_{name}", x)
            u = np.linalg.qr(rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k)))[0]
            out.witness(f"{prefix}_rotation", u)
            for tolerance in tolerances:
                energy, log = energy_dark_basis(h, j, tolerance)
                delta = np.linalg.norm(energy @ energy.conj().T - witness @ witness.T)
                if delta > PROJECTOR_TOLERANCE:
                    raise ArithmeticError(
                        f"{prefix}: energy and integer subspaces disagree: {delta}"
                    )
                for rotated, target in ((False, c.target), (True, c.target @ u)):
                    row = _compare(c, target, dark, tolerance)
                    out.row(
                        "obstructions",
                        model=geometry,
                        length=4,
                        case=case,
                        rotated=rotated,
                        tolerance=tolerance,
                        target_dimension=k,
                        dimension=len(h),
                        energy_dark_rank=energy.shape[1],
                        witness_key=prefix,
                        energy_rank_log=log,
                        energy_witness_distance=delta,
                        exact_lower_bound=expected - k,
                        **stationary,
                        **row,
                    )
