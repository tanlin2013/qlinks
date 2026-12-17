"""Exact adjoint reachability in a fixed spin-one magnetization sector.

The state amplitudes and rescaled adjoint operators are Gaussian integers.
The map i -> 256 into F_65537 is a ring homomorphism. Independent columns
after reduction give a characteristic-zero lower bound. A full modular
rank or a matching verified invariant complement makes the bound exact.
"""

from __future__ import annotations

import math
from collections import deque
from fractions import Fraction
from time import perf_counter

import numpy as np
import scipy.sparse as sp

from .obstruction import adjoint_span
from .results import array_hash

PRIME = 65537
ROOT_I = 256
CHECK_TOL = 1.0e-10


def _integers(op, scale):
    op = sp.csr_array(op) * scale
    out = []
    for part in (op.real, op.imag):
        part = part.tocsr(copy=True)
        rounded = np.rint(part.data)
        if (
            not np.all(np.isfinite(part.data))
            or np.max(abs(part.data - rounded), initial=0) > 1e-12
        ):
            raise ArithmeticError(f"Operator is not integral after scaling by {scale}")
        part.data = rounded.astype(np.int64)
        part.eliminate_zeros()
        out.append(part)
    return tuple(out)


def _integer_target(sector):
    configs = sector.configs
    occupied = np.all(configs != 0, axis=1) & ((configs == 1).sum(axis=1) == sector.n)
    signs = 1 - 2 * (((configs == 1) @ (np.arange(sector.length) % 2)) % 2)
    seed = occupied.astype(np.int64) * signs
    norm2 = math.comb(sector.length, sector.n)
    if seed @ seed != norm2:
        raise ArithmeticError("Incomplete binary tower support")
    psi = sector.target
    pivot = np.flatnonzero(seed)[0]
    phase = seed[pivot] * psi[pivot] / abs(psi[pivot])
    if not np.allclose(psi, phase * seed / math.sqrt(norm2), atol=1e-12, rtol=0):
        raise ArithmeticError("Native target disagrees with the integer staggered tower")
    return seed


def _mod_ops(generators, root):
    return [a + root * b if b.nnz else a for a, b in generators]


class _Echelon:
    """Reduced rows stored only on free columns, with an implicit identity on pivots."""

    def __init__(self, dim):
        self.free = np.arange(dim)
        self.pivots = []
        self.rows = np.empty((0, dim), dtype=float)
        self.dim = dim
        # Products of reduced residues are exact binary64 integers, including
        # all intermediate sums in the BLAS operations below.
        if dim * PRIME**2 >= 2**52:
            raise ValueError("Dimension exceeds the exact integer dot-product limit")

    def insert(self, images):
        rows = images[:, self.free].astype(float)
        if self.pivots:
            rows -= images[:, self.pivots].astype(float) @ self.rows
        rows %= PRIME
        indexes = []
        rank = 0
        for i in range(len(rows)):
            nz = np.flatnonzero(rows[i])
            if not len(nz):
                continue
            col = int(nz[0])
            rows[i] *= pow(int(rows[i, col]), -1, PRIME)
            rows[i] %= PRIME
            pivot = rows[i].copy()
            coefficients = rows[:, col].copy()
            coefficients[i] = 0
            rows -= coefficients[:, None] * pivot
            rows %= PRIME
            rows[[rank, i]] = rows[[i, rank]]
            indexes.append(col)
            rank += 1
        if not rank:
            return None
        new = rows[:rank]
        frontier = np.zeros((rank, self.dim), dtype=np.int64)
        frontier[:, self.free] = new
        keep = np.ones(len(self.free), dtype=bool)
        keep[indexes] = False
        self.rows = np.vstack(
            (
                (self.rows[:, keep] - self.rows[:, indexes] @ new[:, keep]) % PRIME,
                new[:, keep],
            )
        )
        self.pivots.extend(self.free[indexes].tolist())
        self.free = self.free[keep]
        return frontier

    def annihilator(self):
        result = np.zeros((self.dim, len(self.free)), dtype=np.int64)
        result[self.free] = np.eye(len(self.free), dtype=np.int64)
        result[self.pivots] = -self.rows.astype(np.int64) % PRIME
        return result


def _modular_closure(seed, generators, root=ROOT_I):
    """Exhaust adjoint words or stop as soon as the entire sector is generated."""
    field = _Echelon(len(seed))
    initial = field.insert(seed.reshape(1, -1))
    if initial is None:
        raise ValueError("Zero seed")
    frontier = deque([initial])
    ops = _mod_ops(generators, root)
    while frontier and len(field.free):
        blocks = [frontier.popleft()]
        count = len(blocks[0])
        while frontier and count < 64:
            blocks.append(frontier.popleft())
            count += len(blocks[-1])
        current = np.vstack(blocks)
        for op in ops:
            images = (op @ current.T).T % PRIME
            # Drop identically zero images before elimination. The batches
            # cap workspace and make dense reductions at large L practical.
            images = images[np.any(images, axis=1)]
            for start in range(0, len(images), 32):
                added = field.insert(images[start : start + 32])
                if added is not None:
                    frontier.append(added)
                if not len(field.free):
                    return field
    return field


def _rational_lift(value):
    """Unique small fraction a/b mod p, when rational reconstruction succeeds."""
    x, y = PRIME, int(value) % PRIME
    u, v = 0, 1
    bound = math.isqrt((PRIME - 1) // 2)
    while y > bound:
        q = x // y
        x, y, u, v = y, x - q * y, v, u - q * v
    if not 0 < abs(v) <= bound or math.gcd(y, v) != 1:
        return None
    return Fraction(y, v)


def _lift_part(residues):
    lookup = {int(x): _rational_lift(x) for x in np.unique(residues)}
    if any(v is None for v in lookup.values()):
        return None
    return np.vectorize(lookup.__getitem__, otypes=[object])(residues)


def _exact_action(op, vectors):
    """Sparse integer matrix times Python-integer columns, with no int64 overflow."""
    coo = op.tocoo()
    out = np.zeros((op.shape[0], vectors.shape[1]), dtype=object)
    if coo.nnz:
        np.add.at(out, coo.row, coo.data.astype(object)[:, None] * vectors[coo.col])
    return out


def _check_witness(seed, generators, free, real, imag):
    # Left annihilators use transpose (no conjugation): for the reachable
    # operator A, A^T W must lie in W. The physical spectator is conjugate(W).
    real, imag = real.astype(object), imag.astype(object)
    diagonal = np.diag(real[free])
    if (
        np.any(imag[free])
        or np.any(diagonal == 0)
        or not np.array_equal(real[free], np.diag(diagonal))
        or np.any(seed @ real)
        or np.any(seed @ imag)
    ):
        return False
    scale = math.lcm(*diagonal)
    wr, wi = real * (scale // diagonal), imag * (scale // diagonal)
    for a, b in generators:
        r = _exact_action(a.T, real) - _exact_action(b.T, imag)
        s = _exact_action(a.T, imag) + _exact_action(b.T, real)
        if np.any(scale * r != wr @ r[free] - wi @ s[free]) or np.any(
            scale * s != wr @ s[free] + wi @ r[free]
        ):
            return False
    return True


def _lift_witness(seed, generators, field, conjugate_field=None):
    vals = field.annihilator()
    if conjugate_field is None:
        real, imag = vals, np.zeros_like(vals)
    else:
        # RREF normalized at the same free rows, independent of pivot order.
        if not np.array_equal(field.free, conjugate_field.free):
            return None
        other = conjugate_field.annihilator()
        real = ((vals + other) * pow(2, -1, PRIME)) % PRIME
        imag = ((vals - other) * pow(2 * ROOT_I, -1, PRIME)) % PRIME
    r, s = _lift_part(real), _lift_part(imag)
    if r is None or s is None:
        return None
    for j in range(r.shape[1]):
        den = math.lcm(*(x.denominator for x in r[:, j]), *(x.denominator for x in s[:, j]))
        if den >= 2**59:
            return None
        r[:, j] *= den
        s[:, j] *= den
    if max(np.max(abs(r)), np.max(abs(s))) >= 2**62:
        return None
    re, im = r.astype(np.int64), s.astype(np.int64)
    if not _check_witness(seed, generators, field.free, re, im):
        return None
    return dict(spectator_real=re, spectator_imag=-im, spectator_pivot=field.free)


def _binary_trap(sector, seed, generators):
    ids = np.flatnonzero(seed)
    if len(ids) < 2:
        return None
    # All target-orthogonal binary words are dark for R,T at H=0. Test this
    # assertion on every basis ket instead of materializing the full complement.
    if any(op[ids, :].nnz for pair in generators for op in pair):
        return None
    pair = ids[:2]
    v = np.zeros_like(seed)
    v[pair] = (seed[pair[1]], -seed[pair[0]])
    return dict(binary_indices=ids, binary_signs=seed[ids], binary_trap=v)


def _zero_mask_span(sector, seed, generators):
    """One signed column per zero mask, with staggering on the compressed binary word."""
    zero_groups = np.packbits(sector.configs == 0, axis=1)
    _, pivots, groups = np.unique(zero_groups, axis=0, return_index=True, return_inverse=True)
    groups = groups.ravel()
    positions = np.cumsum(sector.configs != 0, axis=1) - 1
    signs = 1 - 2 * (np.sum((sector.configs == 1) * positions, axis=1) % 2)
    dim = len(seed)
    basis = sp.csr_array((signs, (np.arange(dim), groups)), shape=(dim, len(pivots)))
    dual = basis[pivots].T
    if np.any(basis @ (dual @ seed[pivots]) != seed):
        raise ArithmeticError("Target is outside the proposed zero-mask span")
    for pair in generators:
        for op in pair:
            image = op @ basis
            if (image - basis @ dual @ image[pivots]).nnz:
                raise ArithmeticError("An adjoint generator leaks out of the zero-mask span")
    return len(pivots), dict(zero_mask_group=groups, zero_mask_sign=signs, zero_mask_pivot=pivots)


def _support_bound(seed, generators):
    """Every output reachable from nonzero input rows under the union of all supports."""
    adjacency = sp.csr_array((len(seed), len(seed)), dtype=bool)
    for pair in generators:
        for op in pair:
            adjacency += op.astype(bool)
    current = seed != 0
    while True:
        expanded = current | (adjacency @ current)
        if np.array_equal(expanded, current):
            return np.flatnonzero(current)
        current = expanded


def certify(sector, hamiltonian, family, *, include_generator=True, numerical=False):
    """Return a rank report and integer witnesses. Each jump rate is one."""
    start = perf_counter()
    seed = _integer_target(sector)
    all_jumps = sector.preparation
    if family == "full":
        channels = [(op, 2 if i % 4 < 2 else 1) for i, op in enumerate(all_jumps)]
    elif family == "bare":
        channels = [(op, 2) for op in all_jumps[::4]]
    elif family == "shell":
        channels = [(op, 1) for i, op in enumerate(all_jumps) if i % 4 >= 2]
    else:
        raise ValueError(f"Unsupported jump family {family}")
    jumps = [op for op, _ in channels]
    generators = [_integers(op.conj().T, scale) for op, scale in channels]
    forward = list(jumps)
    if include_generator:
        rate = sum(j.conj().T @ j for j in jumps)
        no_click = -1j * hamiltonian - 0.5 * rate
        forward.append(no_click)
        generators.append(_integers(no_click.conj().T, 40))
    field = _modular_closure(seed, generators)
    dim, rank = len(seed), len(field.pivots)
    upper = dim
    witness = {}
    status = "exact_full_rank"
    method = "full_rank_mod_prime"
    if rank < dim:
        method = "modular_lower_bound"
        status = "unresolved_rank"
        trap = _binary_trap(sector, seed, generators) if family == "shell" else None
        if trap:
            witness.update(trap)
            upper = dim - len(trap["binary_indices"]) + 1
            status = "verified_obstruction"
            method += "+binary_dark_space"
        if trap and not np.any(hamiltonian.data):
            upper, masks = _zero_mask_span(sector, seed, generators)
            witness.update(masks)
            method += "+closed_zero_masks"
        if rank < upper:
            support = _support_bound(seed, generators)
            if len(support) < upper:
                upper = len(support)
                witness["closed_support"] = support
                status = "verified_obstruction"
                method += "+closed_support"
        # For large unresolved complements, archive the certified lower/upper
        # bounds rather than allocate many dense Python-integer witness columns.
        if rank < upper and len(field.free) <= 48:
            lifted = _lift_witness(seed, generators, field)
            if lifted is None and any(im.nnz for _, im in generators):
                other = _modular_closure(seed, generators, root=-ROOT_I)
                lifted = _lift_witness(seed, generators, field, other)
            if lifted is not None:
                witness.update(lifted)
                upper = rank
                method += "+verified_integer_complement"
        if rank == upper:
            status = "exact_nonfull_rank"
    if rank > upper:
        raise ArithmeticError("Inconsistent rank bounds")
    estimate, max_leak = None, None
    if numerical:
        basis, _ = adjoint_span(sector.target, tuple(forward), tolerance=CHECK_TOL)
        estimate = basis.shape[1]
        images = [op.conj().T @ basis for op in forward]
        max_leak = max(np.linalg.norm(x - basis @ (basis.conj().T @ x)) for x in images)
    numerical_discrepancy = estimate is not None and (
        not rank <= estimate <= upper or max_leak > CHECK_TOL
    )
    report = dict(
        family=family,
        kind="generator_assisted" if include_generator else "jump_only",
        method=method,
        status=status,
        rank=rank if rank == upper else None,
        rank_lower=rank,
        rank_upper=upper,
        dimension=dim,
        prime=PRIME,
        imaginary_unit_mod_prime=ROOT_I,
        pivot_count=rank,
        jump_rates=1.0,
        operator_scale=[s for _, s in channels] + ([40] if include_generator else []),
        numerical_rank=estimate,
        numerical_closure_residual=max_leak,
        numerical_tolerance=CHECK_TOL if numerical else None,
        numerical_discrepancy=bool(numerical_discrepancy),
        rank_limit_reason=(
            "complement exceeds 48 explicit integer witness columns"
            if rank != upper and len(field.free) > 48
            else ("rational witness reconstruction unresolved" if rank != upper else None)
        ),
        elapsed_s=perf_counter() - start,
    )
    witness["pivot_order"] = np.asarray(field.pivots, dtype=np.int32)
    return report, witness


def record_ranks(out, sector, arms, profile):
    """Run the jump-only proof once per sector and test the Hamiltonian ablations."""
    labels = dict(
        length=sector.length,
        n=sector.n,
        boundary=sector.boundary,
        total_sz=2 * sector.n - sector.length,
        target_dimension=1,
    )
    dim = len(sector.target)
    prefix = f"rank_L{sector.length}_n{sector.n}_{sector.boundary}"
    basis_hash = array_hash(sector.configs)
    jump_hash = [array_hash(j) for j in sector.preparation]
    # The explicit elimination table costs O(d²) storage. Larger central
    # chains use the separate constructive certificate. The entire stated
    # L<=8 grid and all one-plus-spin sectors through L=16 fit here.
    if dim > 1107:
        out.row(
            "spin_tower_certificates",
            **labels,
            arm="shared",
            kind="jump_only",
            dimension=dim,
            status="resource_limited",
            method="explicit_modular_table",
            reason="outside explicit elimination grid through central L=8",
            estimated_table_bytes=8 * dim**2,
        )
        return

    def record(name, hamiltonian, family, assisted, eligible, hhash, check_small):
        row, data = certify(
            sector, hamiltonian, family, include_generator=assisted, numerical=check_small
        )
        key = f"{prefix}_{name}_{family}_{row['kind']}"
        for label, value in data.items():
            out.witness(f"{key}_{label}", value)
        attraction = None
        if eligible is True:
            if row["rank_lower"] == dim:
                attraction = True
            elif row["rank_upper"] < dim:
                attraction = False
        out.row(
            "spin_tower_certificates",
            **labels,
            **row,
            arm=name,
            basis_hash=basis_hash,
            target_hash=array_hash(sector.target),
            jump_hashes=jump_hash,
            hamiltonian_hash=hhash,
            target_invariant=eligible,
            global_attraction=attraction,
            witness_key=key,
        )
        if row["numerical_discrepancy"]:
            out.row(
                "spin_case_status",
                **labels,
                arm=name,
                case=family,
                status="needs_review",
                reason="independent adjoint SVD disagrees with rank "
                "bounds or exceeds original-sector closure tolerance",
                witness_key=key,
            )
        return row

    full = record("shared", sector.hamiltonian, "full", False, None, None, dim <= 19)
    if full["rank"] != dim:
        raise ArithmeticError(f"Four jump families do not certify the full sector: {labels}")
    for name, arm in arms.items():
        h = arm.hamiltonian
        hhash = array_hash(h)
        psi = sector.target
        ray_residual = np.linalg.norm(h @ psi - psi * np.vdot(psi, h @ psi))
        invariant = ray_residual <= CHECK_TOL and all(
            np.linalg.norm(j @ psi) <= CHECK_TOL for j in sector.preparation
        )
        if not invariant:
            out.row(
                "spin_tower_certificates",
                **labels,
                arm=name,
                dimension=dim,
                kind="applicability",
                status="target_not_invariant",
                family="full",
                global_attraction=False,
                hamiltonian_hash=hhash,
                basis_hash=basis_hash,
                target_residual=ray_residual,
            )
            continue
        out.row(
            "spin_tower_certificates",
            **labels,
            arm=name,
            kind="jump_only_application",
            family="full",
            method="shared_jump_only_certificate",
            global_attraction=True,
            rank=dim,
            dimension=dim,
            status="exact_full_rank",
            target_residual=ray_residual,
            target_hash=array_hash(psi),
            hamiltonian_hash=hhash,
            basis_hash=basis_hash,
            witness_key=f"{prefix}_shared_full_jump_only",
        )
        check_small = dim <= 19 or (name == "baseline" and dim <= 141 and sector.length <= 6)
        families = ["shell", "bare"]
        if check_small:
            families.append("full")
        for family in families:
            row = record(name, h, family, True, True, hhash, check_small)
            if (
                family == "bare"
                and name == "baseline"
                and sector.boundary == "periodic"
                and sector.length in (4, 6)
                and sector.n * 2 == sector.length
                and row["rank"] != dim - 2
            ):
                raise ArithmeticError(f"Failed uniform ring bare-pump regression: {labels}")
            if (
                family == "shell"
                and name == "baseline"
                and sector.length in (4, 6)
                and sector.n * 2 == sector.length
                and row["rank"] != dim
            ):
                raise ArithmeticError(f"Failed uniform central shell-pair regression: {labels}")
