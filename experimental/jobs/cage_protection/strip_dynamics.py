"""Monitor one coherent check on periodic width-four dimer strips.

A phase-kick unraveling gives unconditional trajectory means. For very large
sectors a no-click vector plus a bound on *all* returning click histories
encloses the same observable without resolving a rare event by sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply
from scipy.stats import t as student_t

from qlinks.lattice import SquareLattice
from qlinks.open_system.solvers import LindbladEvolutionOptions, LindbladProblem

from .dimer_controls import pair_patterns
from .results import array_hash
from .strip_rank import Transfer, face_masks, flip_rows, ranks
from .strips import available_bytes, square_products

EPSILON = 0.1
SEED = 1234


@dataclass(frozen=True)
class Stripe:
    length: int
    h: sparse.csr_array
    q: sparse.csr_array
    target: np.ndarray
    v: np.ndarray
    active: tuple[int, ...]
    patch: tuple
    output: tuple
    exteriors: int
    basis_hash: str

    @property
    def driven(self):
        return self.h + sparse.diags_array(EPSILON * self.v, format="csr")


def stripe(length, geometry="square"):
    """Full square zero winding or honeycomb fixed cut (1,1), no momentum projection."""
    square = geometry == "square"
    if not square and (geometry != "honeycomb" or length not in (4, 8, 12)):
        raise ValueError("Expected honeycomb fixed-cut strip of length 4, 8 or 12")
    transfer = Transfer(geometry, length, None if square else (-2, 2 - length))
    basis = {bits: i for i, bits in enumerate(transfer)}
    n = len(basis)
    if n != transfer.size:
        raise ArithmeticError("Transfer enumeration contains duplicate configurations")
    masks = face_masks(geometry, length)
    z = np.fromiter((sum(1 for _ in flip_rows(s, masks)) for s in basis), np.int32, n)
    ptr = np.zeros(n + 1, np.int32)
    np.cumsum(z, out=ptr[1:])
    destinations = (basis[dst] for s in basis for dst in flip_rows(s, masks))
    indices = np.fromiter(destinations, np.int32, int(ptr[-1]))
    kinetic = sparse.csr_array((-np.ones(len(indices)), indices, ptr), shape=(n, n))
    h = kinetic + sparse.diags_array(0.7 * z, format="csr")
    del kinetic, indices, ptr
    if (h - h.T).nnz:
        raise ArithmeticError("Non-Hermitian strip Hamiltonian")
    if square:
        # Reflect the native 4x4 pair to keep wrapping the short direction.
        # Interchanging axes also swaps the x and y links.
        shell = length
        columns = square_products(length)
        lattice = SquareLattice(length, 4, "periodic")
        patch, pattern = pair_patterns(*(lattice.plaquettes[p].links for p in (8, 10)))
        output = tuple(1 - bit for bit in pattern)
    else:
        # Independent search with a different winding and same-orientation
        # parent patterns. Never reinterpret it as a longer (-2,0) state.
        shell = 6
        witnesses = {}
        (report,) = ranks(geometry, transfer, [shell], witnesses)
        expected = {4: 1, 8: 2}.get(length)
        if not report["nullity"] or (expected is not None and report["nullity"] != expected):
            raise ArithmeticError("Unexpected alternative strip kernel")
        columns = witnesses[shell]
        (a, b), (c, d) = masks[0], masks[6]
        patch = tuple(i for i in range(12 * length) if (a | b | c | d) & (1 << i))
        output = tuple(((a | c) >> i) & 1 for i in patch)
    target = np.zeros((n, len(columns)))
    for j, column in enumerate(columns):
        norm = np.sqrt(sum(v * v for v in column.values()))
        for s, amplitude in column.items():
            target[basis[s], j] = amplitude / norm
    # Independent integer witnesses may overlap. Keep existing orthogonal
    # columns unchanged, but otherwise form the uniform mixture on their span.
    if not square and not np.allclose(target.T @ target, np.eye(len(columns)), atol=1e-12, rtol=0):
        target, triangular = np.linalg.qr(target, mode="reduced")
        if np.min(abs(np.diag(triangular))) < 1e-12:
            raise ArithmeticError("Numerically dependent honeycomb kernel witnesses")
    mask = sum(1 << i for i in patch)
    out_bits = sum(int(bit) << i for bit, i in zip(output, patch, strict=True))
    left = np.fromiter((i for s, i in basis.items() if (s & mask) == mask ^ out_bits), np.int32)
    right = np.fromiter((basis[s ^ mask] for s in basis if (s & mask) == mask ^ out_bits), np.int32)
    if not len(left) or len(right) != sum((s & mask) == out_bits for s in basis):
        raise ArithmeticError("Strip check lacks a compatible parent on an exterior")
    width = length if square else 3 * length // 2
    words = np.fromiter((s.to_bytes(width, "little") for s in basis), dtype=f"V{width}", count=n)
    basis_hash = array_hash(words)
    del basis, words
    v = np.zeros(n)
    v[left], v[right] = 0.5, -0.5
    # The plus projection in each matched two-dimensional parent space.
    rows = np.r_[left, right]
    q = sparse.csr_array(
        (np.full(4 * len(left), 0.5), (np.tile(rows, 2), np.r_[rows, right, left])),
        shape=(n, n),
    )
    np.testing.assert_allclose(target.T @ target, np.eye(len(columns)), atol=1e-12, rtol=0)
    np.testing.assert_allclose(h @ target, 0.7 * shell * target, atol=1e-11, rtol=0)
    np.testing.assert_allclose(q @ target, 0, atol=1e-12)
    excited = v[:, None] * target
    np.testing.assert_allclose(q @ excited, excited, atol=1e-12)
    active = tuple(map(int, np.flatnonzero(np.linalg.norm(excited, axis=0) > 1e-12)))
    if not active:
        raise ArithmeticError("The selected drive does not act on this family")
    return Stripe(length, h, q, target, v, active, patch, output, len(left), basis_hash)


def loss_interval(system, kappa, time=1.0):
    """Bound the unconditioned loss, including histories with any number of clicks.

    Immediately after a click the target weight is zero. In the remaining
    interval s, dF/ds <= 2 ||P eps V|| sqrt(F); H and D[Q] do not contribute.
    Thus every first-click branch returns at most (s ||P eps V||)^2.
    Drive-inactive input columns stay invariant throughout.
    """
    dimension = system.target.shape[1]
    gen = -1j * system.driven - (kappa / 2) * system.q
    click_mass = 0.0
    upper = 0.0
    for j in system.active:
        final = expm_multiply(gen * time, system.target[:, j])
        p = 1 - np.vdot(final, final).real
        if p < -1e-10 or p > 1 + 1e-10:
            raise ArithmeticError("Nonphysical first-click probability")
        click_mass += np.clip(p, 0, 1) / dimension
        upper += (1 - np.linalg.norm(system.target.T @ final) ** 2) / dimension
    max_return = min(1.0, (EPSILON * time * np.max(abs(system.v))) ** 2)
    return max(0.0, upper - click_mass * max_return), upper, click_mass


def sample_loss(system, kappa, count, seed, time=1.0):
    """Event times are continuous. Rate kappa/4 and U=I-2Q give kappa D[Q]."""
    rng = np.random.default_rng(seed)
    values = np.empty(count)
    gen = -1j * system.driven
    for i in range(count):
        # Draw uniformly within the active part of the maximally mixed
        # state and account analytically for the other inputs' zero loss.
        j = system.active[rng.integers(len(system.active))]
        state = system.target[:, j]
        times = np.sort(rng.uniform(0, time, rng.poisson(kappa * time / 4)))
        previous = 0.0
        for event in times:
            state = expm_multiply((event - previous) * gen, state)
            state -= 2 * (system.q @ state)
            previous = event
        state = expm_multiply((time - previous) * gen, state)
        if abs(np.linalg.norm(state) - 1) > 1e-10:
            raise ArithmeticError("Trajectory norm drift")
        values[i] = (1 - np.linalg.norm(system.target.T @ state) ** 2) * (
            len(system.active) / system.target.shape[1]
        )
    return values


def density_loss(system, kappa):
    """Small full-sector benchmark on the same uniform target mixture."""
    if system.length != 4:
        raise ValueError("Full density checks are restricted to 4x4")
    rho = system.target @ system.target.T / system.target.shape[1]
    problem = LindbladProblem(hamiltonian=system.driven, jumps=[np.sqrt(kappa) * system.q])
    result = problem.evolve(
        density_matrix_initial=rho,
        times=np.array([0.0, 1.0]),
        options=LindbladEvolutionOptions(
            method="krylov", enforce_hermiticity=False, renormalize_trace=False
        ),
    )
    final = result.density_matrices[-1]
    return 1 - np.trace(system.target.T @ final @ system.target).real


def run(out, profile):
    out.metadata(
        "strip_dynamics",
        dict(
            square_winding=[0, 0],
            honeycomb_alternative_winding=[-2, -6],
            boundary="periodic",
            width=4,
            sector="full",
            kinetic=-1.0,
            potential=0.7,
            target="P/d on four vertical translates or the two alternative honeycomb states",
            placement="p=4x+y. Reflected square faces (8,10), honeycomb (0,6) same orientation",
            solver="sparse expm_multiply, continuous Poisson kicks at kappa/4, no truncation",
            interval="first-click return bound, excludes roundoff and sampling error",
            trajectory_ci="approximate two-sided Student 95%, independent paths",
            seed=SEED,
            omitted=[] if profile == "server" else ["8x4", "12x4"],
        ),
    )
    cases = [("square", 4)]
    if profile == "server":
        cases.extend([("honeycomb", 8), ("square", 8), ("square", 12)])
    for geometry, length in cases:
        print(f"{geometry} {length}x4 monitored strip", flush=True)
        start = perf_counter()
        square = geometry == "square"
        labels = dict(
            model=geometry,
            length=length,
            width=4,
            case="vertical_translates" if square else "alternative_cut11",
            winding=(0, 0) if square else (-2, -6),
        )
        # Guard simultaneous complex CSR copies and exponential-action work arrays.
        available = available_bytes()
        needed = 4096 * Transfer(geometry, length, labels["winding"]).size
        if available is not None and available < needed:
            out.row(
                "strip_dynamics",
                **labels,
                status="resource_limit",
                available_bytes=available,
                estimated_bytes=needed,
            )
            continue
        system = stripe(length, geometry)
        out.row(
            "operators",
            **labels,
            h=array_hash(system.h),
            q=array_hash(system.q),
            monitored_jump="Q, rate kappa, equal positive parent amplitudes",
            parent_bra=[1 / np.sqrt(2), 1 / np.sqrt(2)],
            phase_diagonal=[0.5, -0.5],
            target_columns=array_hash(system.target),
            basis_sha256=system.basis_hash,
            basis_order="transfer, little-endian native bits",
            exteriors=system.exteriors,
            channels=1,
            patch=system.patch,
            output=system.output,
            active_translate=system.active,
            phase=array_hash(system.v),
        )
        baseline = None
        for kappa in (0, 64):
            low, high, prob = loss_interval(system, kappa)
            if baseline is None:
                baseline = high
                if baseline <= 1e-12:
                    raise ArithmeticError("Vanishing unmonitored loss")
            entry = dict(
                **labels,
                status="bounded",
                dimension=system.h.shape[0],
                kappa=kappa,
                time=1.0,
                epsilon=EPSILON,
                loss_lower=low,
                loss_upper=high,
                relative_lower=low / baseline,
                relative_upper=high / baseline,
                first_click_probability=prob,
                trajectories=0,
            )
            if length == 4:
                exact = density_loss(system, kappa)
                if not low - 1e-10 <= exact <= high + 1e-10:
                    raise ArithmeticError("Full density result outside unconditional interval")
                entry["full_density_loss"] = exact
            if kappa and length <= 8:
                seed = SEED + length + (0 if square else 100)
                count = 256 if profile == "server" else 32
                samples = sample_loss(system, kappa, count, seed)
                half = student_t.ppf(0.975, count - 1) * samples.std(ddof=1) / np.sqrt(count)
                out.witness(f"{geometry}_strip_{length}_loss_samples", samples)
                entry.update(
                    seed=seed,
                    trajectories=count,
                    mean_loss=samples.mean(),
                    ci95_half_width=half,
                    ci_resolves_loss=half < samples.mean(),
                )
            entry["elapsed_size_s"] = perf_counter() - start
            out.row("strip_dynamics", **entry)
        del system
