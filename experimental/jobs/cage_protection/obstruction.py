"""Independent finite-sector checks for dark and invariant obstructions."""

from __future__ import annotations

import math
from collections import deque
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
PRIME = 65537
IMAGINARY_UNIT = 256  # 256**2 == -1 modulo 65537
PROPAGATION_TIMES = (1, 2, 4, 8, 16, 32)


def _augment_pair(adjoints, dimension):
    """Accelerate a small (J, G) pair without taking long powers of G†.

    For a physical pair G + G† = -J†J. A dyadic set of propagators reaches
    multiple spectral scales before roundoff is normalized into false Krylov
    directions. By Cayley-Hamilton these are polynomials in G†. Keep both
    original matrices so eigenphase aliasing cannot remove a direction.
    """
    # This dense acceleration is for small sectors. Avoid allocating dense
    # propagators for general sparse callers or jump-only spin families.
    if len(adjoints) != 2 or dimension > 512:
        return
    jd, gd = (op.toarray() if hasattr(op, "toarray") else op for op in adjoints)
    if np.linalg.norm(gd + gd.conj().T + jd @ jd.conj().T) > 1e-12:
        return
    step = la.expm(gd)
    adjoints.append(step)
    for _ in PROPAGATION_TIMES[1:]:
        step = step @ step
        adjoints.append(step)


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
    _augment_pair(adjoints, len(target))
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
    if (
        columns.ndim != 2
        or pivots.shape != (columns.shape[1],)
        or np.any(pivots < 0)
        or np.any(pivots >= len(columns))
    ):
        raise ArithmeticError("Pivot rows must index one row per witness column")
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

    def integral(matrix, tolerance):
        rounded = np.rint(matrix.real)
        if not np.all(np.isfinite(matrix)) or np.max(np.abs(matrix - rounded)) > tolerance:
            raise ArithmeticError("Inexact conversion to integer coordinates")
        return rounded.astype(np.int64)

    columns = integral(reduced * denominators, 1e-8)
    h10, j_sqrt2 = integral(10 * h, 1e-12), integral(np.sqrt(2) * j, 1e-12)
    verify_integer_witness(h10, j_sqrt2, columns, pivots)
    return dict(h10=h10, j_sqrt2=j_sqrt2, columns=columns, pivots=pivots)


def _modular_span(seeds, operators):
    """Rank lower bound from an invariant hull over the finite field.

    The inputs are reduced before multiplication. With at most 132 rows,
    even 132*(PRIME-1)**2 is safely below the signed int64 limit.
    """
    ops = [np.asarray(op % PRIME, dtype=np.int64) for op in operators]
    queue = deque(np.asarray(seeds.T % PRIME, dtype=np.int64))
    basis = {}
    while queue:
        v = queue.popleft()
        for pivot, b in basis.items():
            if v[pivot]:
                v = (v - v[pivot] * b) % PRIME
        nz = np.flatnonzero(v)
        if len(nz):
            pivot = int(nz[0])
            v = v * pow(int(v[pivot]), -1, PRIME) % PRIME
            basis[pivot] = v
            queue.extend(op @ v % PRIME for op in ops)
    return len(basis)


def _square_cyclic_dimension(t, c, seeds):
    """Prove a small closed upper bound with fraction-free integer elimination.

    The target feeds one bright vector b under C^T. Build the real T-cyclic
    span of b. If C^T and C^T C map this entire span into span(b), adjoining
    the target gives an invariant space for both adjoint operators. Use
    Python integers throughout, including normalization of the pivots.
    """
    images = c.T @ seeds
    active = np.flatnonzero(np.any(images, axis=0))
    if not len(active):
        raise ArithmeticError("No target-directed square jump")
    bright = images[:, active[0]]
    first = int(np.flatnonzero(bright)[0])

    def check_line(block):
        if np.any(bright[first] * block != np.outer(bright, block[first])):
            raise ArithmeticError("Square cyclic span does not return to a single bright line")

    check_line(images)
    v = bright
    basis = {}
    while True:
        for pivot, b in basis.items():
            if v[pivot]:
                v = b[pivot] * v - v[pivot] * b
                v = v // (math.gcd(*v) or 1)
        nz = np.flatnonzero(v)
        if not len(nz):
            return len(basis)
        basis[int(nz[0])] = v
        check_line(np.column_stack((c.T @ v, c.T @ (c @ v))))
        v = t @ v


def certify_exact_obstruction(target, *, h10, j_sqrt2, columns, pivots):
    """Match upper and lower bounds on the adjoint hull of a native 4x4 target.

    For T=10H and C=sqrt(2)J, scalar rescaling gives the two generators
    C^T and 20 G† = 2iT - 5 C^T C. Reducing Gaussian integers modulo a prime
    with a square root of -1 can only decrease rank. The matching upper
    bound comes from a closed square cyclic span or the dark witnesses.
    """
    n, k = target.shape
    if (n, k) not in {(132, 1), (132, 8), (124, 1), (124, 4)}:
        raise ValueError("Expected a native square or honeycomb 4x4 target")
    if h10.shape != (n, n) or j_sqrt2.shape != (n, n) or columns.shape[0] != n:
        raise ValueError("Witness dimensions do not match the target")
    verify_integer_witness(h10, j_sqrt2, columns, pivots)
    t, c, w = (a.astype(object) for a in (h10, j_sqrt2, columns))
    degree = np.sum(t == -10, axis=1)
    if (
        not np.array_equal(t, t.T)
        or np.any(t.diagonal() != 7 * degree)
        or not np.all(np.isin(t - np.diag(t.diagonal()), (-10, 0)))
    ):
        raise ArithmeticError("Invalid integer Hamiltonian scaling or flip matrix")
    if (
        not np.all(np.isin(c, (-1, 0)))
        or not np.all(np.isin(np.count_nonzero(c, axis=1), (0, 2)))
        or np.any(np.count_nonzero(c, axis=0) > 1)
    ):
        raise ArithmeticError("Invalid coherent pair jump")
    size = 4 if n == 132 else 8
    seeds = np.sign(target.real).astype(np.int64).astype(object)
    if (
        not np.all(np.isfinite(target))
        or np.max(abs(seeds.astype(float) / math.sqrt(size) - target)) > 1e-12
        or not np.array_equal(seeds.T @ seeds, size * np.eye(k, dtype=int))
        or np.any(t @ seeds != 28 * seeds)
        or np.any(c @ seeds)
    ):
        raise ArithmeticError("Target is not the signed orthonormal dark shell encoding")
    diagonal = np.diag(w[pivots])
    scale = math.lcm(*diagonal)
    if np.any(scale * seeds != (w * (scale // diagonal)) @ seeds[pivots]):
        raise ArithmeticError("Target lies outside the integer dark witness")
    # Check maximality of the strictly dark part independently via the
    # orthogonal complement generated by H from the range of J†.
    if _modular_span(c.T[:, np.any(c, axis=1)], [t]) != n - len(diagonal):
        raise ArithmeticError("Could not certify the maximal H-invariant dark subspace")
    rank = _modular_span(seeds, [c.T, 2 * IMAGINARY_UNIT * t - 5 * (c.T @ c)])
    dark = len(diagonal) - k
    cyclic = _square_cyclic_dimension(t, c, seeds) if n == 132 else None
    upper = k + cyclic if cyclic is not None else n - dark
    if rank != upper:
        raise ArithmeticError(f"Unresolved exact adjoint rank in [{rank}, {upper}]")
    return dict(
        exact_adjoint_rank=rank,
        exact_obstruction_dimension=n - rank,
        exact_dark_spectators=dark,
        exact_extra_obstruction_dimension=n - rank - dark,
        exact_cyclic_dimension=cyclic,
        exact_upper_bound_method="target_plus_cyclic_span" if cyclic else "dark_complement",
        certificate_prime=PRIME,
        imaginary_unit_mod_prime=IMAGINARY_UNIT,
    )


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


def _compare(c, target, dark, tolerance, certificate):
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
        or forward.shape[1] != certificate["exact_obstruction_dimension"]
        or reachable.shape[1] != certificate["exact_adjoint_rank"]
        or report.old_h_invariant_kernel_dimension != certificate["exact_dark_spectators"]
        or forward.shape[1] + reachable.shape[1] != len(target)
    ):
        raise ArithmeticError(
            f"Obstruction ranks disagree: numerical adjoint {reachable.shape[1]}, "
            f"certificate {certificate}, forward {report.to_summary_dict()}"
        )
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
            adjoint_propagation_times=PROPAGATION_TIMES,
            exact_proof="Modular reachability plus closed square orbit or dark complement",
            deflation="Adjoint closure excludes independently verified dark witnesses.",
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
            certificate = certify_exact_obstruction(c.target, **data)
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
                    row = _compare(c, target, dark, tolerance, certificate)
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
                        **certificate,
                        **stationary,
                        **row,
                    )
