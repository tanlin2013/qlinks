"""Finite-sector spin-one preparation and unconditioned monitoring experiments.

All rates refer to individual Lindblad channels. Only total Sz is resolved. A
drive on one bond breaks translation, and zero spins participate in the dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import comb

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from qlinks.basis import basis_configs_from_build_result
from qlinks.local_structure.embedding import embed_local_pattern_operator
from qlinks.models.spin_one_xy import SpinOneXYChainModel, spin_one_xy_scar_tower_states
from qlinks.open_system.solvers import LindbladEvolutionOptions, LindbladProblem

from .results import array_hash

ANISOTROPY = 0.35
TOL = 1e-10
OPTIONS = LindbladEvolutionOptions(
    method="krylov", enforce_hermiticity=False, renormalize_trace=False
)


@dataclass(frozen=True)
class SpinSector:
    length: int
    n: int
    boundary: str
    exchange: float
    configs: np.ndarray
    bonds: tuple[tuple[int, int], ...]
    hamiltonian: sp.csr_array
    target: np.ndarray
    pumps: tuple[sp.csr_array, ...]
    preparation: tuple[sp.csr_array, ...]
    monitors: tuple[sp.csr_array, ...]
    gradient: sp.csr_array

    @property
    def labels(self):
        return dict(
            length=self.length,
            n=self.n,
            total_sz=2 * self.n - self.length,
            boundary=self.boundary,
            exchange=self.exchange,
            dimension=len(self.target),
        )


def _bond_operators():
    patterns = tuple(product((-1, 0, 1), repeat=2))
    kets = dict(zip(patterns, np.eye(len(patterns)), strict=True))
    left, right = kets[1, -1], kets[-1, 1]
    bright, dark = (left + right) / np.sqrt(2), (left - right) / np.sqrt(2)
    # One coherent transport channel, including both possible transported signs.
    transport = sum(np.outer(kets[m, 0], kets[0, m]) for m in (-1, 1))
    return patterns, (
        np.outer(dark, bright),
        np.outer(bright, bright),
        np.outer(left, kets[0, 0]),
        transport,
    )


def build_sector(length, n, boundary, exchange=1.0):
    """Embed all four channels on every oriented link of the native spin chain."""
    if length < 3 or not 0 <= n <= length or (boundary == "periodic" and length % 2):
        raise ValueError("Expected length >= 3, 0 <= n <= length and an even periodic chain.")
    model = SpinOneXYChainModel(
        length, boundary_condition=boundary, j_xy=exchange, total_sz=2 * n - length, d_z=ANISOTROPY
    )
    result = model.build(basis_solver="dfs", sort_basis=True, on_missing="raise")
    configs = basis_configs_from_build_result(result)
    # A sector with z zero spins must have n-z/2 plus spins.
    dimension = sum(
        comb(length, 2 * i) * comb(length - 2 * i, n - i) for i in range(min(n, length - n) + 1)
    )
    if (
        len(configs) != dimension
        or len(np.unique(configs, axis=0)) != dimension
        or not np.all(configs.sum(axis=1) == model.total_sz)
    ):
        raise ArithmeticError("Incomplete or inconsistent fixed magnetization basis")
    tower, labels = spin_one_xy_scar_tower_states(basis_configs=configs)
    if labels != (f"S_{n}",):
        raise ArithmeticError("Expected one staggered rung in the selected sector")
    target = tower[:, 0]
    bonds = tuple((int(link.source), int(link.target)) for link in model.lattice.links)
    patterns, operators = _bond_operators()
    jumps = tuple(
        embed_local_pattern_operator(
            basis_configs=configs, variable_indices=bond, local_patterns=patterns, local_operator=op
        )
        for bond in bonds
        for op in operators
    )
    monitors = jumps[1::4] + tuple(
        sp.diags_array((configs[:, j] == 0).astype(float), format="csr") for j in range(length)
    )
    i, j = bonds[0]
    gradient = sp.diags_array((configs[:, i] - configs[:, j]) / 2, format="csr")
    sector = SpinSector(
        length,
        n,
        boundary,
        exchange,
        configs,
        bonds,
        result.hamiltonian.tocsr(),
        target,
        jumps[::4],
        jumps,
        monitors,
        gradient,
    )
    if max(dark_residuals(sector).values()) > TOL:
        raise ArithmeticError(f"Target fails the dark eigenstate check: {sector.labels}")
    return sector


def dark_residuals(sector):
    psi = sector.target
    return dict(
        eigen_residual=float(
            np.linalg.norm(sector.hamiltonian @ psi - sector.length * ANISOTROPY * psi)
        ),
        prep_residual=max(float(np.linalg.norm(j @ psi)) for j in sector.preparation),
        monitor_residual=max(float(np.linalg.norm(q @ psi)) for q in sector.monitors),
    )


def obstruction(sector):
    """Momentum-pi, two-zero spectator on the half-filled four-site ring."""
    if (sector.length, sector.n, sector.boundary) != (4, 2, "periodic"):
        raise ValueError("The spectator requires the half-filled four-site ring")
    initial = (
        sum(
            (-1) ** shift * np.all(sector.configs == np.roll([0, 1, 0, -1], shift), axis=1)
            for shift in range(4)
        )
        / 2
    )
    residuals = dict(
        spectator_energy_error=float(
            np.linalg.norm(sector.hamiltonian @ initial - 2 * ANISOTROPY * initial)
        ),
        spectator_jump_error=max(float(np.linalg.norm(j @ initial)) for j in sector.pumps),
        target_overlap=float(abs(sector.target.conj() @ initial)),
        normalization_error=float(abs(np.linalg.norm(initial) - 1)),
    )
    if max(residuals.values()) > TOL:
        raise ArithmeticError(f"Invalid spectator: {residuals}")
    return initial, residuals


def _weights(sector, initial, problem, times):
    """Measure raw density matrices and slopes without trace or Hermiticity repair."""
    rho0 = np.outer(initial, initial.conj()).astype(complex)
    result = problem.evolve(rho0, np.asarray(times), options=OPTIONS)
    psi = sector.target
    for time, rho, check in zip(
        result.times, result.density_matrices, result.diagnostics, strict=True
    ):
        if not check.is_density_matrix:
            raise ArithmeticError(f"Nonphysical solution at t={time}: {check}")
        yield (
            rho,
            dict(
                **sector.labels,
                time=float(time),
                weight=float((psi.conj() @ rho @ psi).real),
                d_weight_dt=float((psi.conj() @ problem.sparse_rhs(rho) @ psi).real),
                trace_error=check.trace_error,
                hermiticity_error=check.hermiticity_error,
                min_eigenvalue=check.min_eigenvalue,
                standard_error=0.0,
            ),
        )


def recovery(sector):
    """Compare passive recovery and a stationary spectator at unit rate per jump."""
    initial, residuals = obstruction(sector)
    for label, jumps in (("bare", sector.pumps), ("complete", sector.preparation)):
        problem = LindbladProblem(hamiltonian=sector.hamiltonian, jumps=jumps)
        previous = 0.0
        for rho, row in _weights(sector, initial, problem, np.arange(0, 20.5, 0.5)):
            if row["weight"] < previous - TOL or row["d_weight_dt"] < -TOL:
                raise ArithmeticError("Target population decreased under passive preparation")
            if label == "bare" and np.linalg.norm(rho - np.outer(initial, initial)) > TOL:
                raise ArithmeticError("Bare pump moved a stationary spectator")
            previous = row["weight"]
            yield dict(**row, **residuals, family=label, rate_per_jump=1.0)


def ring_transient(length, n, kappa_t):
    """Exchange-off linear response via the cycle Laplacian at finite kappa*t.

    The bright checks on staggered one-site deviations give half of the graph
    Laplacian. Off-diagonal density blocks have another factor 1/2 in the
    dissipator, giving mode rates kappa*sin(pi*q/L)^2.
    """
    modes = np.sin(np.pi * np.arange(length) / length) ** 2
    p = n * (length - n) / (length * (length - 1))
    return float(8 * p * np.mean(-np.expm1(-kappa_t * modes)))


def linear_response_slope(sector, kappa, time):
    """Predict -kappa dF/dt / epsilon^2 at zero drive with physical exchange.

    At first order the correction to rho is |u><psi| + |psi><u|. The
    unperturbed target is dark, so the recycling terms vanish on this block.
    A constant source -i V|psi> then drives u in the no-click generator
    shifted by the target energy. Augment by one coordinate to integrate the
    source without inverting a singular matrix.
    """
    source = sector.gradient @ sector.target
    shifted = sector.hamiltonian - ANISOTROPY * sector.length * sp.eye(len(source))
    rate = sum(q.conj().T @ q for q in sector.monitors)
    generator = sp.bmat(
        [[-1j * shifted - kappa / 2 * rate, -1j * source[:, None]], [None, np.zeros((1, 1))]],
        format="csr",
    )
    start = np.zeros(len(source) + 1)
    start[-1] = 1
    response = expm_multiply(time * generator, start)[:-1]
    return float(-2 * kappa * np.vdot(source, response).imag)


def _plateau_status(kappa, plateau, scaled, slow_time, depletion):
    # A finite-time deviation is a scientific observation. Keep the raw row
    # even when the asymptotic comparison window has not been reached.
    if not plateau:
        return "polarized_control"
    if not kappa:
        return "unmonitored"
    if slow_time < 4 - TOL:
        return "transient"
    if depletion >= 0.01:
        return "depleted"
    if abs(scaled - plateau) > 0.01 * plateau:
        return "finite_rate_deviation"
    return "within_one_percent"


def gradient_drive(sector, epsilon, kappa, time=1.0, *, check_step=False):
    """Instantaneous loss after a coherent drive, with no preparation jumps."""
    if epsilon <= 0 or kappa < 0 or time <= 0:
        raise ValueError("Need positive epsilon, time and nonnegative kappa")
    h = sector.hamiltonian + epsilon * sector.gradient
    monitors = tuple(np.sqrt(kappa) * q for q in sector.monitors) if kappa else ()
    problem = LindbladProblem(hamiltonian=h, jumps=monitors)
    rho, row = list(_weights(sector, sector.target, problem, [0, time]))[-1]
    if not kappa:
        unitary = expm_multiply(-1j * time * h, sector.target)
        error = float(np.linalg.norm(rho - np.outer(unitary, unitary.conj())))
        row["unitary_error"] = error
        if error > TOL:
            raise ArithmeticError(f"Inconsistent unmonitored evolution: {error}")
    if check_step:
        # Compare a full exponential with two successive half-time propagations.
        initial = np.outer(sector.target, sector.target.conj())
        half = problem.evolve(initial, np.array([0, time / 2]), options=OPTIONS)
        fine = problem.evolve(half.density_matrices[-1], np.array([0, time / 2]), options=OPTIONS)
        error = float(np.linalg.norm(rho - fine.density_matrices[-1]))
        row["half_step_error"] = error
        if error > TOL:
            raise ArithmeticError(f"Inconsistent exponential propagation: {error}")
    length, n, ring = sector.length, sector.n, sector.boundary == "periodic"
    p = n * (length - n) / (length * (length - 1))
    plateau = 8 * p * ((length - 1) / length if ring else 1)
    scaled = -kappa * row["d_weight_dt"] / epsilon**2 if kappa else None
    # A transient indicator, not an infinite-size bound with exchange on.
    slow_time = kappa * time * np.sin(np.pi / (length if ring else 2 * length)) ** 2
    if not p and (abs(row["d_weight_dt"]) > TOL or abs(1 - row["weight"]) > TOL):
        raise ArithmeticError("The null drive changed the polarized state")
    return dict(
        **row,
        epsilon=epsilon,
        kappa=kappa,
        drive_bond=sector.bonds[0],
        scaled_slope=scaled,
        plateau=plateau,
        transient_exponent=float(slow_time),
        depletion=1 - row["weight"],
        plateau_error=scaled - plateau if kappa else None,
        plateau_status=_plateau_status(kappa, plateau, scaled, slow_time, 1 - row["weight"]),
        linear_response_scaled_slope=linear_response_slope(sector, kappa, time) if kappa else None,
    )


def reachability(sector, *, bare):
    """Close the adjoint words, including the physical no-click term for bare pumps."""
    from .obstruction import adjoint_span

    if bare:
        no_click = -1j * sector.hamiltonian - 0.5 * sum(j.conj().T @ j for j in sector.pumps)
        operators = (*sector.pumps, no_click)
    else:
        operators = sector.preparation
    basis, log = adjoint_span(sector.target[:, None], operators, tolerance=TOL)
    adjoint = [op.conj().T @ basis for op in operators]
    closure = [float(np.linalg.norm(y - basis @ (basis.conj().T @ y))) for y in adjoint]
    rank = basis.shape[1]
    orthogonality = float(np.linalg.norm(basis.conj().T @ basis - np.eye(rank)))
    if max(*closure, orthogonality) > TOL:
        raise ArithmeticError("Adjoint basis does not close in the original sector")
    if not bare and rank != len(sector.target):
        raise ArithmeticError("Preparation jumps alone do not generate the entire sector")
    if (
        bare
        and sector.boundary == "periodic"
        and sector.length in (4, 6)
        and sector.length == 2 * sector.n
        and rank != len(sector.target) - 2
    ):
        raise ArithmeticError("Unexpected bare-pump obstruction dimension")
    return dict(
        rank=rank,
        tolerance=TOL,
        adjoint_closure=closure,
        orthogonality=orthogonality,
        include_no_click=bare,
        rank_log=log,
        family="bare" if bare else "complete",
    )


def _record_sector(out, sector):
    patterns, operators = _bond_operators()
    # Each local nonzero must preserve magnetization. Check the actual number
    # of images against the count over every exterior in the full sector.
    count = 0
    rules = []
    for index, op in enumerate(operators):
        rules.append([])
        for dest, src in zip(*np.nonzero(op), strict=True):
            if sum(patterns[dest]) != sum(patterns[src]):
                raise ArithmeticError("A local channel changes magnetization")
            rules[index].append((patterns[dest], patterns[src], float(op[dest, src])))
        for bond, jump in zip(sector.bonds, sector.preparation[index::4], strict=True):
            size = sum(
                np.count_nonzero(np.all(sector.configs[:, bond] == src, axis=1))
                for _, src, _ in rules[index]
            )
            if jump.nnz != size:
                raise ArithmeticError(f"Missing local transition on {bond}")
            count += size
    psi = sector.target
    rotated = np.exp(0.7j) * psi
    rotation_error = float(
        np.linalg.norm(np.outer(rotated, rotated.conj()) - np.outer(psi, psi.conj()))
    )
    if rotation_error > TOL:
        raise ArithmeticError("The rotated target projector changed")
    hashes = dict(
        basis=array_hash(sector.configs),
        hamiltonian=array_hash(sector.hamiltonian),
        projector=array_hash(np.outer(psi, psi.conj())),
        gradient=array_hash(sector.gradient),
        jumps=[array_hash(j) for j in sector.preparation],
        monitors=[array_hash(q) for q in sector.monitors],
    )
    out.row(
        "operators",
        model="spin",
        case="spin_dynamics",
        **sector.labels,
        **dark_residuals(sector),
        bonds=sector.bonds,
        hashes=hashes,
        rotation_error=rotation_error,
        local_rules_dst_src_amplitude=rules,
        verified_transition_count=count,
        site_monitor="|0><0| at each site",
        drive_bond=sector.bonds[0],
    )
    return dict(**sector.labels, hashes=hashes, bonds=sector.bonds)


def _scan(out, sector, profile):
    ring4 = (sector.length, sector.n, sector.boundary) == (4, 2, "periodic")
    if ring4:
        rates = (0, 8, 16, 32, 64)
    elif profile == "server":
        rates = (0, 16, 64, 128)
    else:
        rates = (0, 64)
    for epsilon in (0.025, 0.05):
        rows = [
            gradient_drive(
                sector, epsilon, rate, check_step=ring4 and epsilon == 0.05 and rate == 64
            )
            for rate in rates
        ]
        baseline = rows[0]["depletion"]
        for row in rows:
            ratio = row["depletion"] / baseline if baseline > TOL else None
            out.row(
                "spin_monitoring", model="spin", case="gradient", **row, loss_over_unmonitored=ratio
            )


def run(out, profile):
    """Run exact small-sector experiments and a separate exchange-off mode sum."""
    sectors = []
    lengths = (4, 6) if profile == "server" else (4,)
    for length, boundary in product(lengths, ("open", "periodic")):
        for n in (length // 2, 1, 0):
            sector = build_sector(length, n, boundary)
            sectors.append(_record_sector(out, sector))
            if n == length // 2:
                for bare in (True, False) if boundary == "periodic" else (False,):
                    out.row(
                        "spin_reachability",
                        model="spin",
                        case="adjoint_span",
                        **sector.labels,
                        **reachability(sector, bare=bare),
                    )
                if length == 4 and boundary == "periodic":
                    out.witness("spin_spectator_basis", sector.configs)
                    out.witness("spin_spectator", obstruction(sector)[0])
                    for row in recovery(sector):
                        out.row("spin_preparation", model="spin", case="spectator", **row)
            _scan(out, sector, profile)
    if profile == "server":
        # At fixed n=1, a larger ring remains small enough for a full density matrix.
        sector = build_sector(8, 1, "periodic")
        sectors.append(_record_sector(out, sector))
        _scan(out, sector, profile)
    calibration = build_sector(4, 2, "periodic", exchange=0.0)
    sectors.append(_record_sector(out, calibration))
    row = gradient_drive(calibration, 0.001, 16)
    predicted = ring_transient(4, 2, 16)
    if abs(row["scaled_slope"] - predicted) > 1e-6:
        raise ArithmeticError("Exchange-off linear-response calibration failed")
    out.row("spin_monitoring", model="spin", case="exchange_off", **row, mode_sum=predicted)
    for length in (4, 6, 8, 16, 32, 64, 1024):
        out.row(
            "spin_monitoring",
            model="spin",
            case="exchange_off_mode_sum",
            length=length,
            n=length // 2,
            boundary="periodic",
            exchange=0.0,
            kappa_t=16,
            mode_sum=ring_transient(length, length // 2, 16),
            transient_exponent=16 * np.sin(np.pi / length) ** 2,
        )
    out.metadata(
        "spin_dynamics",
        dict(
            sectors=sectors,
            anisotropy=ANISOTROPY,
            field=0.0,
            tolerance=TOL,
            basis="sorted qlinks DFS spin strings, fixed total Sz",
            solver="scipy sparse expm_multiply",
            protocol="Unit rates per preparation jump. Separate active runs have only bond and "
            "on-site projectors at kappa per check. Slopes use the full generator.",
            calibration="Exchange-off cycle mode sum at kappa*t=16 is linear response only",
            plateau_window="At least four slow-mode lifetimes and <1% depletion. Flag "
            "finite-rate deviations above 1%. Linear response retains finite exchange and time.",
            omitted=[] if profile == "server" else ["L=6 full sectors", "L=8 n=1 ring"],
        ),
    )
