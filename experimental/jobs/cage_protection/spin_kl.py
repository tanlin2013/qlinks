"""Logical errors on coherent spin-1 tower superpositions at zero longitudinal field.

Finite chains use native tower amplitudes and sparse transitions into the full union
of reached qutrit strings. The separate reduced-state calculation never enumerates
long chains. No magnetization projection or postselection is made.
"""

from __future__ import annotations

from itertools import product
from math import comb
from time import perf_counter

import numpy as np
from scipy import sparse

from qlinks.basis import Basis
from qlinks.models.spin_one_xy import SpinOneXYChainModel, spin_one_xy_scar_tower_states
from qlinks.qec import CodeSpace, ErrorOperator, diagnose_knill_laflamme

from .metrics import record_channel, record_kl
from .results import array_hash

SPINS = (-1, 0, 1)
UNITS = tuple(product(SPINS, repeat=2))
TOL = 1e-10


def tower_coefficients(length: int, n: int | None) -> np.ndarray:
    """Rung amplitudes in logical column order. None selects the four-rung code."""
    coeff = np.zeros((length + 1, 2))
    if n is None:
        if length < 9:
            raise ValueError("Four-rung code requires at least nine sites")
        coeff[[0, 6], 0] = np.array([1, np.sqrt(3)]) / 2
        coeff[[3, 9], 1] = np.array([np.sqrt(3), 1]) / 2
    else:
        if n < 1 or length - 2 * n <= 2:
            raise ValueError("Require interior rungs separated by more than two spin raises")
        coeff[n, 0] = coeff[length - n, 1] = 1
    return coeff


def tower_support(coeff):
    """Return +/- configurations with nonzero weight and both logical words."""
    length = len(coeff) - 1
    sites = np.arange(length)
    binary = (np.arange(1 << length)[:, None] >> sites) & 1
    rungs = np.flatnonzero(np.any(coeff, axis=1))
    configs = 2 * binary[np.isin(binary.sum(axis=1), rungs)] - 1
    tower, labels = spin_one_xy_scar_tower_states(basis_configs=configs)
    if labels != tuple(f"S_{n}" for n in rungs):
        raise ArithmeticError("Tower order disagrees with the logical coefficients")
    words = tower @ coeff[rungs]
    # Each native exchange output has a unique pair of zeros. Thus the two
    # amplitudes per exterior test the full exchange and local darkness at once.
    boundary = "open" if length % 2 else "periodic"
    model = SpinOneXYChainModel(length, boundary_condition=boundary)
    ids = (configs == 1) @ (1 << sites)
    for e in model.lattice.links:
        left = np.flatnonzero((configs[:, e.source] == 1) & (configs[:, e.target] == -1))
        partners = ids[left] ^ (1 << e.source) ^ (1 << e.target)
        right = np.searchsorted(ids, partners)
        np.testing.assert_array_equal(ids[right], partners)
        np.testing.assert_allclose(words[left] + words[right], 0, atol=TOL, rtol=0)
    return configs, words


def _site_transitions(configs):
    for j, spin in enumerate(configs.T):
        for output, source in UNITS:
            cols = np.flatnonzero(spin == source)
            dest = configs[cols].copy()
            dest[:, j] = output
            yield f"site[{j}]|{output}><{source}|", (j,), cols, dest, np.ones(len(cols))


def _bond_transitions(configs, bonds):
    for i, j in bonds:
        cols = np.flatnonzero(configs[:, i] != configs[:, j])
        yield (
            f"gradient[{i},{j}]",
            (i, j),
            cols,
            configs[cols],
            (configs[cols, i] - configs[cols, j]) / 2,
        )
    for i, j in bonds:
        for sign in (1, -1):
            cols = np.flatnonzero((configs[:, i] == sign) & (configs[:, j] == -sign))
            dest = configs[cols].copy()
            dest[:, [i, j]] = 0
            yield f"path[{i},{j};{sign}]", (i, j), cols, dest, np.ones(len(cols))


def physical_gram(model, configs, words, *, bonds=None):
    """Test the ordered error products by two routes in the reached basis.

    Columns outside the source support are unused by E_a C. Applying a second
    *projected* transition there would lose the leakage contribution.
    """
    rules = _site_transitions(configs) if bonds is None else _bond_transitions(configs, bonds)
    radix = 3 ** np.arange(model.length)
    source_ids = (configs + 1) @ radix
    transitions = [
        (label, support, cols, (dest + 1) @ radix, values)
        for label, support, cols, dest, values in rules
    ]
    union = np.unique(np.concatenate([source_ids, *(t[3] for t in transitions)]))
    basis = Basis.from_states(model.layout, (union[:, None] // radix) % 3 - 1)
    source = np.searchsorted(union, source_ids)
    vectors = np.zeros((len(union), 2), complex)
    vectors[source] = words
    code = CodeSpace(basis, vectors)
    errors = [ErrorOperator("I", sparse.eye(len(union), format="csr"))]
    images = [sparse.csr_matrix(vectors)]
    for label, support, cols, ids, values in transitions:
        rows = np.searchsorted(union, ids)
        transition = sparse.csr_matrix((values, (rows, source[cols])), shape=(len(union),) * 2)
        errors.append(ErrorOperator(label, transition, support))
        # Accumulate images directly from the source amplitudes, independent of
        # the matrix multiplication in the qlinks diagnostic.
        image = np.zeros_like(vectors)
        np.add.at(image, rows, values[:, None] * words[cols])
        images.append(sparse.csr_matrix(image))
    block = sparse.hstack(images, format="csc")
    count = len(errors)
    gram = (block.conj().T @ block).toarray().reshape(count, 2, count, 2).swapaxes(1, 2)
    report = diagnose_knill_laflamme(code, errors, tolerance=TOL)
    check = np.stack([p.matrix for p in report.pair_reports]).reshape(gram.shape)
    np.testing.assert_allclose(check, gram, atol=TOL, rtol=0)
    return [e.name for e in errors], gram, code


def pump_compression(configs, words, bonds, p):
    """Evaluate the next directed |d><b| in each normalized gradient image."""
    radix = 3 ** np.arange(configs.shape[1])
    ids = (configs + 1) @ radix
    order = np.argsort(ids)
    values = []
    for (i, j), (u, k) in zip(bonds[:-1], bonds[1:], strict=True):
        if u != j:
            raise ValueError("Expected consistently oriented neighboring bonds")
        image = (configs[:, i] - configs[:, j])[:, None] * words / (2 * np.sqrt(2 * p))
        np.testing.assert_allclose(image.conj().T @ image, np.eye(2), atol=TOL, rtol=0)
        plus = np.flatnonzero((configs[:, j] == 1) & (configs[:, k] == -1))
        dest = ids[plus] + 2 * (radix[k] - radix[j])
        minus = order[np.searchsorted(ids[order], dest)]
        np.testing.assert_array_equal(ids[minus], dest)
        values.append((image[plus] - image[minus]).conj().T @ (image[plus] + image[minus]) / 2)
    return np.stack(values)


def _site_blocks(length, m):
    """Integer one- and two-site products in units of 1/[L(L-1)] on rung m.

    Axis 0 labels coincident sites, odd separation and nonzero even separation.
    Index 0 of each operator axis is identity. Distinct sites have the two-body
    hypergeometric distribution and a staggered coherence between +- and -+.
    """
    counts = np.array([length - m, 0, m])
    one = (length - 1) * np.diag(counts)
    two = np.diag((np.outer(counts, counts) - np.diag(counts)).ravel())
    blocks = np.zeros((3, 10, 10), dtype=np.int64)
    blocks[:, 0, 0] = length * (length - 1)
    blocks[:, 1:, 0] = blocks[:, 0, 1:] = one.ravel()
    blocks[0, 1:, 1:] = np.kron(np.eye(3, dtype=int), one)
    for index, phase in ((1, -1), (2, 1)):
        two[2, 6] = two[6, 2] = phase * m * (length - m)
        blocks[index, 1:, 1:] = two.reshape(3, 3, 3, 3).transpose(0, 2, 3, 1).reshape(9, 9)
    return blocks


def reduced_site_gram(length: int, n: int | None):
    """All matrix-unit products, including spin-zero outputs, via rational counts.

    At most two plus spins are changed. Distinct populated rungs are therefore
    orthogonal under every product in this test. A denominator of four covers
    both the two-rung and four-rung probabilities exactly.
    """
    coeff = tower_coefficients(length, n)
    weights = np.rint(4 * coeff**2).astype(np.int64)
    blocks = sum(
        _site_blocks(length, int(m))[..., None] * weights[m]
        for m in np.flatnonzero(weights.sum(axis=1))
    )
    diff = blocks[..., 1] - blocks[..., 0]
    if n is None:
        np.testing.assert_array_equal(diff, 0)
    else:
        polarized = _site_blocks(length, length) - _site_blocks(length, 0)
        np.testing.assert_array_equal(length * diff, 4 * (length - 2 * n) * polarized)
    # Expand the three classes to all ordered pairs in the physical labeling.
    units = np.r_[0, np.tile(np.arange(1, 10), length)]
    sites = np.r_[0, np.repeat(np.arange(length), 9)]
    shift = sites[:, None] - sites[None, :]
    kind = np.where(shift == 0, 0, np.where(shift % 2, 1, 2))
    diag = blocks[kind, units[:, None], units[None, :]] / (4 * length * (length - 1))
    return diag[..., None] * np.eye(2)


def bond_expectation(length, bonds, p):
    """The incidence formula, including all cross-location and mixed products."""
    edges = len(bonds)
    incidence = np.zeros((edges, length))
    for a, (i, j) in enumerate(bonds):
        incidence[a, i], incidence[a, j] = 1, -1
    block = np.zeros((1 + 3 * edges,) * 2)
    block[0, 0] = 1
    block[1 : edges + 1, 1 : edges + 1] = p * (incidence @ incidence.T)
    block[edges + 1 :, edges + 1 :] = p * np.kron(np.eye(edges), [[1, -1], [-1, 1]])
    return block[..., None, None] * np.eye(2)


def reset_gram(gram, length):
    """Pick |0><s| at every site, omitting the identity and retaining s=0."""
    rows = [1 + 9 * j + a for j in range(length) for a, (r, _) in enumerate(UNITS) if r == 0]
    return gram[np.ix_(rows, rows)] / length


def reduced_bond_gram(length: int, n: int, bonds):
    """Contract the two-site density matrices, distinguishing the two 00 paths.

    A pair of zero spins marks the acted bond uniquely. It cannot overlap a
    gradient image. Nearest neighbors are opposite sublattices on the path
    and even periodic chain, including the closing edge.
    """
    count = len(bonds)
    gram = np.zeros((3 * count + 1, 3 * count + 1, 2, 2))
    gram[0, 0] = np.eye(2)
    if any((i - j) % 2 == 0 for i, j in bonds):
        raise ValueError("Exchange requires opposite sublattices")
    sites = np.array(bonds)
    for a, m in enumerate((n, length - n)):
        rdm = _site_blocks(length, m) / (length * (length - 1))
        minus, plus, raise_spin = (1 + UNITS.index(unit) for unit in ((-1, -1), (1, 1), (1, -1)))
        zz = sum(
            s * t * rdm[1, i, j]
            for i, s in ((minus, -1), (plus, 1))
            for j, t in ((minus, -1), (plus, 1))
        )
        corr = np.full((length, length), zz)
        np.fill_diagonal(corr, rdm[0, minus, minus] + rdm[0, plus, plus])
        i, j = sites.T
        gram[1 : count + 1, 1 : count + 1, a, a] = (
            corr[np.ix_(i, i)] - corr[np.ix_(i, j)] - corr[np.ix_(j, i)] + corr[np.ix_(j, j)]
        ) / 4
        coherence = rdm[1, raise_spin, raise_spin]
        pair = [[rdm[1, plus, minus], coherence], [coherence, rdm[1, minus, plus]]]
        gram[count + 1 :, count + 1 :, a, a] = np.kron(np.eye(count), pair)
    return gram


def _test_bonds(out, key, length, n, boundary, support):
    model = SpinOneXYChainModel(length, boundary_condition=boundary)
    bonds = [(e.source, e.target) for e in model.lattice.links]
    p = n * (length - n) / (length * (length - 1))
    gram = reduced_bond_gram(length, n, bonds)
    np.testing.assert_allclose(gram, bond_expectation(length, bonds, p), atol=TOL, rtol=0)
    pump = (length - 2 * n) / (4 * (length - 2))
    labels = (
        ["I"]
        + [f"gradient[{i},{j}]" for i, j in bonds]
        + [f"path[{i},{j};{s}]" for i, j in bonds for s in (1, -1)]
    )
    if support is not None:
        names, explicit, code = physical_gram(model, *support, bonds=bonds)
        if labels != names:
            raise ArithmeticError("Inconsistent bond labeling")
        np.testing.assert_allclose(explicit, gram, atol=TOL, rtol=0)
        gram = explicit
        out.array(f"{key}_{boundary}_bond_basis", code.basis.states)
        out.array(f"{key}_{boundary}_bond_words", code.vectors)
        neighbors = bonds + bonds[:1] if boundary == "periodic" else bonds
        measured = pump_compression(*support, neighbors, p)
        np.testing.assert_allclose(
            measured, np.tile(np.diag([pump, -pump]), (len(measured), 1, 1)), atol=TOL, rtol=0
        )
        out.array(f"{key}_{boundary}_next_pump", measured)
    # For the reduced calculation condition on the first pair having one plus.
    # The remaining site is minus or plus with the following exact weights.
    minus = comb(length - 3, n - 1)
    plus = comb(length - 3, n - 2) if n > 1 else 0
    conditional = (minus - plus) / (minus + plus)
    np.testing.assert_allclose(conditional / 4, pump, atol=TOL, rtol=0)
    result = record_kl(
        out,
        gram,
        labels,
        model="spin",
        case=f"{key}_gradient_and_paths",
        length=length,
        boundary=boundary,
        lower_rung=n,
        neighbor_pump_z=pump,
        pump_source="gradient_image" if support is not None else "conditional_occupancy",
    )
    np.testing.assert_allclose(result, 0, atol=TOL, rtol=0)


def _test_encoding(out, length, n, encoding, explicit):
    start = perf_counter()
    key = f"spin_{encoding}_{length}"
    coeff = tower_coefficients(length, n)
    out.array(f"{key}_rung_coefficients", coeff)
    support = tower_support(coeff) if explicit else None
    gram = reduced_site_gram(length, n)
    labels = ["I"] + [f"site[{j}]|{r}><{s}|" for j in range(length) for r, s in UNITS]
    if explicit:
        names, reference, code = physical_gram(SpinOneXYChainModel(length), *support)
        if labels != names:
            raise ArithmeticError("Inconsistent site labeling")
        np.testing.assert_allclose(reference, gram, atol=TOL, rtol=0)
        gram = reference
        out.array(f"{key}_site_basis", code.basis.states)
        out.array(f"{key}_site_words", code.vectors)
    boundary = "open" if length % 2 else "open,periodic"
    meta = dict(model="spin", length=length, boundary=boundary, encoding=encoding)
    delta = 0 if n is None else (length - 2 * n) / length
    residual = record_kl(out, gram, labels, case=f"{key}_all_site_units", **meta)
    np.testing.assert_allclose(residual, delta / 2, atol=TOL, rtol=0)
    distance = record_channel(out, reset_gram(gram, length), case=f"{key}_uniform_reset", **meta)
    np.testing.assert_allclose(distance, delta, atol=TOL, rtol=0)
    if n is not None:
        for bc in boundary.split(","):
            _test_bonds(out, key, length, n, bc, support)
    out.row(
        "operators",
        case=key,
        **meta,
        logical_rung_sha256=array_hash(coeff),
        gram_sha256=array_hash(gram),
        all_unit_pairs=len(labels) ** 2,
        exchange_cancellation="every opposite-spin parent pair, including ring seam on even L"
        if explicit
        else "opposite sublattice phase on every bond",
        site_errors="I and |r><s| on every site; reset r=0, amplitude L^(-1/2)",
        bond_errors="I, (Sz_i-Sz_j)/2 and separate |00><+-|, |00><-+|" if n else None,
        physical_output="union of reached ternary configurations"
        if explicit
        else "all one- and two-site reduced products",
    )
    out.row(
        "kl_scaling",
        case=key,
        **meta,
        logical_dimension=2,
        lower_rung=n,
        scope="explicit + integer reduced" if explicit else "integer reduced",
        status="verified",
        site_kl="pass" if residual < TOL else "fail",
        measured_reset_distance=distance,
        central_bound=4 / length if encoding == "central" else None,
        neighbor_pump_z=(length - 2 * n) / (4 * (length - 2)) if n else None,
        site_spectral_residual=residual,
        diameter=1 if n else 0,
        complete=True,
        elapsed_s=perf_counter() - start,
    )


def run(out, profile: str):
    """Regress the explicit qutrit images and the independent reduced-state predictions."""
    server = profile == "server"
    out.metadata(
        "spin_kl",
        dict(
            exchange=1,
            h_z=0,
            d_z=0,
            total_sz="coherent superposition of 2m-L",
            basis="ascending sum_j (Sz_j+1)*3**j on reached union; site 0 least significant",
            compact_basis="row m = normalized native staggered rung S_m",
            one_site_order="site then output then input, each spin -1,0,+1",
            rotation_tolerance=TOL,
            central="L/2-2, L/2+2",
            fixed="L/4, 3L/4",
            four_rung="(S0+sqrt(3)S6)/2, (sqrt(3)S3+S9)/2",
            decoder="none; compression and complementary channel only",
        ),
    )
    for length in (6, 8, 10, 12, 16, 32, 64):
        for encoding, n in [("central", length // 2 - 2), ("quarter", length // 4)]:
            if encoding == "quarter" and length % 4:
                continue
            if server or length == 6:
                _test_encoding(out, length, n, encoding, explicit=length <= 12)
            else:
                out.row(
                    "kl_scaling",
                    model="spin",
                    case=f"spin_{encoding}_{length}",
                    length=length,
                    status="skipped_smoke",
                    complete=False,
                )
    for length in (9, 10, 12):
        if server or length == 9:
            _test_encoding(out, length, None, "four_rung", explicit=True)
        else:
            out.row(
                "kl_scaling",
                model="spin",
                case=f"spin_four_rung_{length}",
                length=length,
                status="skipped_smoke",
                complete=False,
            )
