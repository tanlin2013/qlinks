"""Exact dimer code tests with independent qlinks error-image checks.

All integer tables act on unnormalized, real, equal-norm component columns.
The full nine-dimensional square calculation allows different column norms:
invertible diagonal rescaling preserves both ranks used there.
"""

from __future__ import annotations

import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import shortest_path

from qlinks.basis import Basis
from qlinks.qec import CodeSpace, ErrorOperator, diagnose_knill_laflamme

from ..jump_bridge_p0 import _full_target, _search
from .dimer_model import Dimer, build_dimer, integer_kernel, paired_masks
from .metrics import record_channel, record_kl
from .results import array_hash

TOL = 1e-10


def _gram(images):
    """All ordered pairs of real images, retaining the exact integer dtype."""
    m, n, k = images.shape
    block = images.transpose(0, 2, 1).reshape(m * k, n)
    return (block @ block.T).reshape(m, k, m, k).swapaxes(1, 2)


def _diagonals(gram):
    k = gram.shape[-1]
    if np.any(gram[..., ~np.eye(k, dtype=bool)]):
        raise ArithmeticError("Product has off-diagonal entries in the candidate basis.")
    return gram.diagonal(axis1=-2, axis2=-1).reshape(-1, k)


def _logical_mix(kernel):
    """Turn an exact, zero-sum null vector into disjoint normalized words."""
    if kernel.shape[1] != 1:
        raise ArithmeticError("Expected a unique one-dimensional nullspace.")
    z = kernel[:, 0]
    weights = np.stack([np.maximum(z, 0), np.maximum(-z, 0)], axis=1)
    if z.sum() or not np.all(weights.sum(axis=1) == 1):
        raise ArithmeticError("The null vector does not yield a balanced code.")
    return np.sqrt(weights / weights.sum(axis=0))


def balanced_encoding(dimer: Dimer):
    """Solve the single-link constraints, without choosing logical sets by hand."""
    u = dimer.integer_target
    table = np.vstack([np.ones(u.shape[1], dtype=np.int64), dimer.configs.T @ (u**2)])
    mix = _logical_mix(integer_kernel(table))
    words = dimer.target @ mix
    np.testing.assert_allclose(words.T @ words, np.eye(2), atol=TOL, rtol=0)
    return mix, words


def _errors(dimer, name):
    """Unknown locations share one Kraus span including the identity."""
    yield "I", np.eye(len(dimer.h), dtype=np.int64)
    if name == "occupation":
        for link, n in enumerate(dimer.configs.T):
            yield f"n_{link}", np.diag(n)
    elif name == "resonance":
        for i, flip in enumerate(dimer.flips):
            yield f"K_{i}", flip
    elif name == "flippability":
        for i, flip in enumerate(dimer.flips):
            yield f"V_{i}", np.diag(flip.sum(0))
    elif name == "directed_and_conditioned":
        for i, flip in enumerate(dimer.flips):
            for bit in (0, 1):
                yield f"flip_{i}_{bit}", flip * (dimer.configs[:, dimer.faces[i][0]] == bit)
        for p, q in dimer.pairs:
            masks = paired_masks(dimer.configs, dimer.faces, dimer.flips, p, q)
            for a, b in ((p, q), (q, p)):
                left, right = dimer.flips[a] * masks[0], dimer.flips[b] * masks[1]
                np.testing.assert_array_equal((left + right) @ dimer.integer_target, 0)
                yield f"path_{p}_{q}_10_flip_{a}", left
                yield f"path_{p}_{q}_01_flip_{b}", right
    else:
        raise ValueError(name)


def _native_check(basis, words, errors, expected):
    report = diagnose_knill_laflamme(CodeSpace(basis, words), errors, tolerance=TOL)
    actual = np.stack([pair.matrix for pair in report.pair_reports]).reshape(expected.shape)
    np.testing.assert_allclose(actual, expected, atol=TOL, rtol=0)


def _flag(dimer, region, words):
    """Complete fixed-flag erasure algebra, retaining unphysical-sector outputs.

    Write R_b = |0...0><b|. Every matrix-unit product E_ab^† E_cd
    equals delta_ac R_b^† R_d, and the identity is the sum over b=d.
    Compute every R_b^† R_d including zeros, then check the nonzero images
    with qlinks on the union of the original and reset configurations.
    """
    configs, u = dimer.configs, dimer.integer_target
    outside = np.delete(configs, region, axis=1)
    _, exterior = np.unique(outside, axis=0, return_inverse=True)
    patterns = configs[:, region] @ (1 << np.arange(len(region)))
    count = 1 << len(region)
    images = np.zeros((count, len(configs), u.shape[1]), dtype=np.int64)
    images[patterns, exterior] = u
    raw = _gram(images)
    diagonal = _diagonals(raw)

    # The union also includes outputs which violate the covering constraint.
    reset = configs.copy()
    reset[:, region] = 0
    states, inverse = np.unique(np.vstack([configs, reset]), axis=0, return_inverse=True)
    src, dst = np.split(inverse, 2)
    basis = Basis.from_states(dimer.build_result.layout, states, sort=False)
    expanded = np.zeros((len(states), 2))
    expanded[src] = words
    errors = [ErrorOperator("I", sparse.eye(len(states), format="csr"))]
    occupied = np.unique(patterns[np.any(u, axis=1)])
    for b in occupied:
        selected = patterns == b
        op = sparse.csr_matrix(
            (np.ones(selected.sum()), (dst[selected], src[selected])), shape=(len(states),) * 2
        )
        errors.append(ErrorOperator(f"R_{b}", op, region))

    # Independent logical contraction for all local patterns, including
    # matrix units whose images have zero overlap with every code state.
    direct = np.zeros((count, len(configs), 2))
    direct[patterns, exterior] = words
    gram = _gram(direct)
    expected = np.empty((len(errors), len(errors), 2, 2))
    expected[0, 0] = np.eye(2)
    expected[0, 1:] = gram[0, occupied]
    expected[1:, 0] = gram[occupied, 0]
    expected[1:, 1:] = gram[np.ix_(occupied, occupied)]
    _native_check(basis, expanded, errors, expected)
    return diagonal, gram


def _ninth(dimer):
    u = dimer.integer_target
    shell = dimer.shell == 4
    kernel = integer_kernel(sum(dimer.flips)[:, shell])
    if kernel.shape[1] != u.shape[1] + 1:
        raise ArithmeticError("Expected one square mode outside the paired subspace.")
    full = np.zeros((len(u), kernel.shape[1]), dtype=np.int64)
    full[shell] = kernel
    residual = (u[:, 0] @ u[:, 0]) * full - u @ (u.T @ full)
    extra = residual[:, np.flatnonzero(np.any(residual, axis=0))[0]]
    np.testing.assert_array_equal(u.T @ extra, 0)
    np.testing.assert_array_equal(sum(dimer.flips) @ extra, 0)
    return np.column_stack([u, extra])


def _rank(rows):
    return rows.shape[1] - integer_kernel(rows).shape[1]


def _all_square(out, dimer):
    columns = _ninth(dimer)
    out.array("square_nine_integer", columns)
    for name in ("occupation", "resonance"):
        images = np.stack([op @ columns for _, op in _errors(dimer, name)])
        gram = _gram(images).reshape(-1, 9, 9)
        full = _rank(gram.reshape(-1, 81))
        off = _rank(gram[:, ~np.eye(9, dtype=bool)])
        if full - off != 9:
            raise ArithmeticError("Incomplete diagonal product span on the full shell kernel.")
        out.row(
            "rank_log",
            model="square",
            case=f"nine_{name}",
            length=4,
            full_rank=full,
            offdiagonal_rank=off,
            diagonal_directions=full - off,
            arithmetic="rational",
            status="excludes_qubit_in_span",
        )


def _profile(out, dimer, name, rows, mix, score, expected_pass):
    table = np.unique(np.vstack([np.ones(len(mix), dtype=int), *rows]), axis=0)
    kernel = integer_kernel(table)
    rank = len(mix) - kernel.shape[1]
    if expected_pass:
        np.testing.assert_allclose(_logical_mix(kernel), mix, atol=TOL, rtol=0)
        # The exact signed partition must annihilate *every* ordered product.
        np.testing.assert_array_equal(table @ (mix[:, 0] > 0), table @ (mix[:, 1] > 0))
    elif rank != len(mix):
        raise ArithmeticError(f"{name}: rank does not exclude a qubit")
    if (score < TOL) != expected_pass:
        raise ArithmeticError(f"{name}: measured KL result disagrees with exact rank")
    key = f"{dimer.geometry}_{name}"
    out.array(f"{key}_table", table)
    out.array(f"{key}_kernel", kernel)
    out.row(
        "rank_log",
        model=dimer.geometry,
        case=name,
        length=4,
        rank=rank,
        candidate_dimension=len(mix),
        arithmetic="rational",
        distinct_rows=len(table),
        status="balanced_pair_passes" if expected_pass else "excludes_qubit_in_span",
    )


def _resonance(out, dimer, gram):
    square = dimer.geometry == "square"
    expected = np.zeros((16, 16, 2, 2))
    for j in range(16):
        expected[j, j] = np.eye(2) / 4
    for p, q in dimer.pairs:
        if square:
            i = int(q - p == 8)
            expected[p, q, i, i] = expected[q, p, i, i] = -0.25
        else:
            expected[p, q] = expected[q, p] = -np.eye(2) / 8
    np.testing.assert_allclose(gram, expected, atol=TOL, rtol=0)
    out.array(f"{dimer.geometry}_resonance", gram)
    record_channel(out, gram / 4, model=dimer.geometry, case="uniform_resonance", length=4)


def _phase_channel(out, dimer, words, mix):
    """Cross-check the physical link phase channel by exact spectral moments.

    A signed covering distribution for the two words gives an integer-scaled
    difference D of the two environment states. On these sectors D² has an
    integer spectrum. Use floating point only to propose the roots and their
    multiplicities. An annihilating polynomial and the first r trace moments
    certify them exactly, since the Vandermonde matrix of r roots is invertible.
    """
    signs = 1 - 2 * dimer.configs.T.astype(np.int64)
    phase = signs[:, :, None] * words
    distance = record_channel(
        out, _gram(phase) / len(signs), case="uniform_link_phase", model=dimer.geometry, length=4
    )
    populations = (dimer.integer_target @ (mix > 0)) ** 2
    norm = int(populations[:, 0].sum())
    np.testing.assert_array_equal(populations.sum(axis=0), [norm, norm])
    delta = (signs * (populations[:, 0] - populations[:, 1])) @ signs.T
    roots, counts = np.unique(
        np.rint(np.linalg.eigvalsh(delta) ** 2).astype(int), return_counts=True
    )
    identity = np.eye(len(signs), dtype=object)
    square = delta.astype(object) @ delta.astype(object)
    polynomial = power = identity
    for n, root in enumerate(roots.tolist()):
        moment = sum(int(c) * int(x) ** n for x, c in zip(roots, counts, strict=True))
        np.testing.assert_equal(power.trace(), moment)
        power = power @ square
        polynomial = polynomial @ (square - root * identity)
    np.testing.assert_array_equal(polynomial, 0)
    scale = norm * len(signs)
    np.testing.assert_allclose(distance, counts @ np.sqrt(roots) / (2 * scale), atol=TOL, rtol=0)
    out.metadata(
        f"{dimer.geometry}_phase_spectrum",
        dict(
            squared_singular_values_scaled=roots,
            multiplicities=counts,
            scale_squared=scale**2,
            certified_by="integer polynomial and trace moments",
        ),
    )


def _diameter(dimer):
    """Maximum graph distance between endpoints of one conditioned path."""
    lattice = dimer.model.lattice
    adj = np.zeros((len(lattice.sites),) * 2)
    for edge in lattice.links:
        adj[edge.source, edge.target] = 1
    distances = shortest_path(adj, directed=False, unweighted=True)
    patches = [lattice.plaquettes[p].sites + lattice.plaquettes[q].sites for p, q in dimer.pairs]
    return int(max(distances[np.ix_(patch, patch)].max() for patch in patches))


def _run_geometry(out, geometry):
    start = perf_counter()
    dimer = build_dimer(geometry)
    mix, words = balanced_encoding(dimer)
    u = dimer.integer_target
    count = u.shape[1]
    # Compare the projector, since an IPR optimizer can permute or rephase
    # the sparse components within a degenerate kernel on different machines.
    records = _search(dimer.build_result).value[(0, 4), :count]
    bridge = _full_target(records)
    projector = dimer.target @ dimer.target.T
    residual = np.linalg.norm(projector - bridge @ bridge.conj().T)
    if residual >= TOL:
        raise ArithmeticError(f"{geometry}: paired and bridge projectors differ by {residual}")
    fields = dict(model=geometry, length=4)
    out.metadata(
        f"{geometry}_code",
        dict(
            seed=1234,
            basis="native DFS bitmask, lexicographic occupations",
            boundary="periodic",
            face_index="native y+4*x",
            component_order="increasing first occupied basis row",
            phase="first nonzero positive",
            geometry=geometry,
            t=1,
            v=0.7,
            winding=[0, 0] if geometry == "square" else [-2, 0],
            z=4,
            tolerance=TOL,
            h_hash=array_hash(dimer.h),
            projector_hash=array_hash(projector),
            bridge_projector_residual=residual,
            branch_pairs=dimer.pairs,
            known_erasure="flagged matrix units reduced via E_ab^dagger E_cd = delta_ac E_bd",
        ),
    )
    for key, array in dict(
        basis=dimer.configs,
        faces=dimer.faces,
        cages=dimer.target,
        mix=mix,
        words=words,
        bras=dimer.cancellation_rows,
    ).items():
        out.array(f"{geometry}_{key}", np.asarray(array))
    for name, regions in (
        ("known_link", [(j,) for j in range(dimer.configs.shape[1])]),
        ("known_face", dimer.faces),
    ):
        scores = []
        rows = []
        for flag, region in enumerate(regions):
            table, gram = _flag(dimer, tuple(region), words)
            rows.append(table)
            labels = [f"R_{i}" for i in range(len(gram))]
            scores.append(
                record_kl(
                    out,
                    gram,
                    labels,
                    case=name,
                    flag=flag,
                    **fields,
                    full_matrix_units=len(gram) ** 2,
                    reduction="fixed-output products span matrix units",
                )
            )
        _profile(
            out, dimer, name, rows, mix, max(scores), name == "known_link" or geometry == "square"
        )

    for name in ("occupation", "resonance", "flippability", "directed_and_conditioned"):
        labels, ops = zip(*_errors(dimer, name), strict=True)
        raw = _gram(np.stack([op @ u for op in ops]))
        gram = mix.T @ raw @ mix / (u[:, 0] @ u[:, 0])
        errors = [ErrorOperator(label, op) for label, op in zip(labels, ops, strict=True)]
        _native_check(dimer.basis, words, errors, gram)
        score = record_kl(out, gram, labels, case=name, **fields)
        passes = geometry == "honeycomb" and name in ("resonance", "directed_and_conditioned")
        _profile(out, dimer, name, [_diagonals(raw)], mix, score, passes)
        if name == "resonance":
            _resonance(out, dimer, gram[1:, 1:])

    _phase_channel(out, dimer, words, mix)
    if geometry == "square":
        _all_square(out, dimer)
    out.row(
        "kl_scaling",
        **fields,
        case="paired_kernel",
        width=4,
        sector_dimension=len(words),
        shell_size=np.count_nonzero(dimer.shell == 4),
        z=4,
        candidate_dimension=count,
        logical_dimension=2,
        scope="all shell columns and paired bras",
        status="exact_rational",
        max_error_diameter_edges=_diameter(dimer),
        independent_candidates=count,
        shell=4,
        complete=True,
        winding=(0, 0) if geometry == "square" else (-2, 0),
        rank=np.count_nonzero(dimer.shell == 4) - count,
        runtime_s=perf_counter() - start,
        process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
    )


def compare_archive(dimer, directory):
    """Optional read-only comparison, with rows matched by native link occupations."""
    directory = Path(directory)
    basis = np.load(directory / "basis_configs.npy", allow_pickle=False)
    target = np.load(directory / "target_basis.npy", allow_pickle=False)
    if basis.shape != dimer.configs.shape or target.shape != dimer.target.shape:
        raise ValueError("Archive dimensions disagree with the native sector.")
    order = np.lexsort(basis.T[::-1])
    np.testing.assert_array_equal(basis[order], dimer.configs)
    target = target[order]
    overlap = dimer.target.T @ target
    native = np.argmax(np.abs(overlap), axis=0)
    phases = overlap[native, np.arange(len(native))]
    np.testing.assert_array_equal(np.sort(native), np.arange(len(native)))
    np.testing.assert_allclose(np.abs(phases), 1, atol=TOL, rtol=0)
    np.testing.assert_allclose(dimer.target[:, native] * phases, target, atol=TOL, rtol=0)
    residual = np.linalg.norm(dimer.target @ dimer.target.T - target @ target.conj().T)
    if residual >= TOL:
        raise ArithmeticError(f"Projector mismatch: {residual}")
    mix, _ = balanced_encoding(dimer)
    return dict(
        projector_residual=residual,
        native_column_for_archive=native.tolist(),
        phase_real=phases.real.tolist(),
        phase_imag=phases.imag.tolist(),
        archive_logical_sets=[np.flatnonzero(x).tolist() for x in mix[native].T],
    )


def check_archive(out, root):
    for geometry, folder in (
        ("square", "square_qdm_4x4_degenerate_cage_rec_0-7"),
        ("honeycomb", "honeycomb_qdm_4x4_degenerate_cage"),
    ):
        comparison = compare_archive(build_dimer(geometry), Path(root) / folder)
        out.metadata(f"{geometry}_archive_check", comparison)


def run(out, profile):
    """Both profiles test all 4×4 flags and error spans without truncation."""
    for geometry in ("square", "honeycomb"):
        _run_geometry(out, geometry)
