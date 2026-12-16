"""Independent strip rank and local channel tests at fixed periodic width four."""

from __future__ import annotations

import itertools
import resource
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse

from qlinks.basis import Basis
from qlinks.caging.local_search.core import LocalCageSearcher
from qlinks.caging.local_search.padding import make_qdm_cage_block
from qlinks.caging.local_search.qdm import build_qdm_local_region_from_plaquettes
from qlinks.caging.local_search.types import FactorizedLocalQDMPadding, LocalQDMCageSearchConfig
from qlinks.caging.periodic_sequence import (
    SquareQDMPeriodicProductUnitCell,
    certify_square_qdm_periodic_product_sequence,
)
from qlinks.models.qdm import HoneycombQDMModel, SquareQDMModel
from qlinks.qec import CodeSpace, ErrorOperator, diagnose_knill_laflamme

from .dimer_model import build_dimer
from .metrics import record_channel, record_kl
from .strip_rank import Transfer, face_masks, integer_pivots, ranks


def _paired_faces(length, dx, dy, horizontal):
    def face(x, y):
        return 4 * ((x + dx) % length) + (y + dy) % 4

    if horizontal:
        return [
            (face(x + i, 2 * i), face(x + i + 2, 2 * i))
            for x in range(0, length, 4)
            for i in (0, 1)
        ]
    return [(face(2 * i, i % 2), face(2 * i, i % 2 + 2)) for i in range(length // 2)]


def square_products(length: int, horizontal: bool = False) -> list[dict[int, int]]:
    """Four integer-amplitude singlet products in native link bit order."""
    if length < 4 or length % 4:
        raise ValueError("square products repeat every four columns")
    masks = face_masks("square", length)
    products = []
    for dx, dy in itertools.product((0, 1), repeat=2):
        factors = _paired_faces(length, dx, dy, horizontal)
        choices = [(masks[a][0] | masks[b][1], masks[a][1] | masks[b][0]) for a, b in factors]
        state = {0: 1}
        for plus, minus in choices:
            state = {
                s | bits: coefficient * sign
                for s, coefficient in state.items()
                for bits, sign in ((plus, 1), (minus, -1))
            }
        products.append(state)
    return products


@lru_cache(maxsize=1)
def _periodic_motif():
    """Recover the two local antisymmetric factors using the native local solver."""
    model = SquareQDMModel(
        lx=4,
        ly=4,
        boundary_condition="periodic",
        winding_x=0,
        winding_y=0,
        coup_kin=1.0,
        coup_pot=1.0,
    )
    blocks = []
    for a, b in _paired_faces(4, 0, 0, False):
        region = build_qdm_local_region_from_plaquettes(
            model, plaquette_ids=(a, b), halo_layers=0, boundary_mode="relaxed"
        )
        config = LocalQDMCageSearchConfig(
            halo_layers=0,
            boundary_mode="relaxed",
            degenerate_basis_strategy="ipr",
            ipr_random_seed=1234,
        )
        batch = LocalCageSearcher(model=model, region=region, config=config).run()
        # Select the mixed horizontal/vertical support from the degenerate shell.
        mask_a, mask_b = face_masks("square", 4)[a], face_masks("square", 4)[b]
        wanted = {mask_a[0] | mask_b[1], mask_a[1] | mask_b[0]}
        for record in batch.records:
            actual = {
                sum(1 << int(i) for i in record.local_link_ids[row.astype(bool)])
                for row in record.support_configs
            }
            if actual == wanted and record.signature == (0, 2):
                block = make_qdm_cage_block(model, record, block_id=len(blocks))
                if abs(sum(block.amplitudes)) > 1e-10:
                    raise ArithmeticError("local singlet has incorrect relative phase")
                blocks.append(block)
                break
        else:
            raise ArithmeticError("local singlet missing from native search")
    exterior = np.setdiff1d(np.arange(32), np.concatenate([b.link_ids for b in blocks]))
    padding = FactorizedLocalQDMPadding((0, 1), exterior, np.zeros_like(exterior))
    unit = SquareQDMPeriodicProductUnitCell.from_padding(model, blocks, padding, repeat_axis="x")
    certificate = certify_square_qdm_periodic_product_sequence(unit)
    if not certificate.is_certified or certificate.minimum_proven_repeats != 1:
        raise ArithmeticError("native periodic product certificate failed")
    return certificate


def _resources(start):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        runtime_s=time.perf_counter() - start,
        process_peak_mib=rss / (1024**2 if sys.platform == "darwin" else 1024),
    )


def _unpack(configs, length):
    raw = b"".join(state.to_bytes(length, "little") for state in configs)
    return np.unpackbits(
        np.frombuffer(raw, dtype=np.uint8).reshape(-1, length), axis=1, bitorder="little"
    )


def _product_images(products, masks):
    """Keep the signed amplitude at every distinct output, including exterior rows."""
    activation = np.zeros((len(masks), len(products)), dtype=int)
    residuals = []
    shells = []
    for j, word in enumerate(products):
        sums = Counter()
        observed = set()
        for state, sign in word.items():
            z = 0
            for p, (a, b) in enumerate(masks):
                if state & (a | b) in (a, b):
                    z += 1
                    activation[p, j] += 1
                    sums[state ^ a ^ b] += sign
            observed.add(z)
        shells.append(sorted(observed))
        residuals.append(sum(v * v for v in sums.values()) / sum(v * v for v in word.values()))
    return activation, residuals, shells


def _check_paired_darkness(products, masks, length):
    # A flip on either of the two faces has the same child and opposite sign.
    # Every complementary exterior is checked, without summing over exteriors.
    for word in products:
        for state, sign in word.items():
            for p in range(4 * length):
                a, b = masks[p]
                if state & (a | b) not in (a, b):
                    continue
                c, d = masks[p ^ 2]
                partner = state ^ a ^ b ^ c ^ d
                if state & (c | d) not in (c, d) or word.get(partner) != -sign:
                    raise ArithmeticError("paired face cancellation failed on an exterior")


def product_support(products, length):
    """Validate four disjoint translates and normalize on their support union."""
    configs = _unpack(itertools.chain.from_iterable(products), length)
    support = len(products[0])
    if np.unique(configs, axis=0).shape[0] != 4 * support:
        raise ArithmeticError("translated supports overlap or have inconsistent sizes")
    model = SquareQDMModel(lx=length, ly=4, boundary_condition="periodic", winding_x=0, winding_y=0)
    for site in model.lattice.sites:
        if not np.all(configs[:, model.lattice.incident_links(site.id)].sum(axis=1) == 1):
            raise ArithmeticError("invalid matching in translated support")
    for sector in model.make_sectors():
        if np.any((2 * configs[:, sector.variable_indices].astype(int) - 1) @ sector.signs):
            raise ArithmeticError("nonzero electric winding in translated support")
    vectors = np.zeros((len(configs), 4))
    for i, word in enumerate(products):
        vectors[i * support : (i + 1) * support, i] = np.asarray(list(word.values())) / np.sqrt(
            support
        )
    return configs, vectors, model


def _link_table(products, length, out):
    """All reduced one-link matrices are diagonal by the dimer constraint."""
    configs, vectors, model = product_support(products, length)
    support = len(products[0])
    counts = configs.reshape(4, support, -1).sum(axis=1).T.astype(int)
    table = np.vstack([np.full((1, 4), support), counts])
    pivots = integer_pivots({i: int(c) for i, c in enumerate(row) if c} for row in table)
    if len(pivots) != 4:
        raise ArithmeticError("translated one-link table lost full column rank")
    out.array(f"square_strip_{length}_link_table", table)
    out.array(f"square_strip_{length}_supports", configs)
    out.array(f"square_strip_{length}_translates", vectors)
    out.array(f"square_strip_{length}_code", vectors[:, :2])

    # C† |a><b| C=0 for a!=b since changing just one link violates matching.
    # Multiplication of the complete matrix units precedes compression.
    local = [np.eye(2), *np.eye(4).reshape(4, 2, 2)]
    weights = np.einsum("ars,brs->abs", local, local)
    for link, row in enumerate(counts):
        gram = np.zeros((5, 5, 2, 2))
        for j in range(2):
            gram[:, :, j, j] = weights @ np.array([support - row[j], row[j]]) / support
        record_kl(
            out,
            gram,
            ["I", "00", "01", "10", "11"],
            model="square",
            case="strip_flagged_link",
            length=length,
            link=link,
        )
    return len(pivots), model


def _square_channel(out, length, products, masks, model):
    # Embed the first two translates into the union of their initial and
    # one-flip outputs. The other two enter the independent rank-one proof.
    supported = [*products[0], *products[1]]
    basis_ids = dict.fromkeys(supported)
    transitions = []
    for a, b in masks:
        cols = [j for j, s in enumerate(supported) if s & (a | b) in (a, b)]
        dest = [supported[j] ^ a ^ b for j in cols]
        basis_ids.update(dict.fromkeys(dest))
        transitions.append((cols, dest))
    index = {s: i for i, s in enumerate(basis_ids)}
    basis = Basis.from_states(model.layout, _unpack(index, length))
    support = len(products[0])
    logical = np.zeros((len(index), 2))
    for j in (0, 1):
        logical[j * support : (j + 1) * support, j] = list(products[j].values())
    code = CodeSpace(basis, logical / np.sqrt(support))
    errors = [ErrorOperator("I", sparse.eye(len(index), format="csr"))]
    for p, (cols, dest) in enumerate(transitions):
        rows = [index[s] for s in dest]
        mat = sparse.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(index),) * 2)
        errors.append(ErrorOperator(f"K[{p}]", mat))
    report = diagnose_knill_laflamme(code, errors)
    gram = np.array([pair.matrix for pair in report.pair_reports]).reshape(
        len(errors), len(errors), 2, 2
    )
    labels = [e.name for e in errors]
    kw = dict(model="square", length=length)
    raw = record_kl(out, gram, labels, **kw, case="strip_resonance")
    amplitudes = np.full(len(errors), 1 / np.sqrt(length))
    amplitudes[0] = 1
    normalized = gram * np.outer(amplitudes, amplitudes)[:, :, None, None]
    scaled = record_kl(out, normalized, labels, **kw, case="strip_normalized_resonance")
    channel = normalized[1:, 1:]
    distance = record_channel(
        out,
        channel,
        **kw,
        case="strip_resonance",
        decoder="any system-only CPTP",
        bell_overlap_upper=0.5,
        max_kraus_rank_on_four_translates=1,
        code="first two translates",
        kraus="K_p/sqrt(L)",
    )
    np.testing.assert_allclose(
        [raw, scaled, distance], [0.5, 0.5 / length, 1.0], rtol=0, atol=1e-10
    )


def square_product_checks(length):
    """Check all kinetic output rows and paired cancellation on every translate."""
    masks = face_masks("square", length)
    certificate = _periodic_motif()
    repeats = length // 4
    support = 1 << (length // 2)
    if (
        certificate.formal_support_size(repeats) != support
        or certificate.winding_sector_for_repeats(repeats) != (0, 0)
        or abs(certificate.energy_for_repeats(repeats) - length) > 1e-10
    ):
        raise ArithmeticError("native periodic product disagrees with local rule")
    vertical = square_products(length)
    active, resid, shells = _product_images(vertical, masks)
    if any(resid) or any(z != [length] for z in shells):
        raise ArithmeticError("unstable square product or incorrect shell")
    _check_paired_darkness(vertical, masks, length)
    # Each K_p acts as an isometry on the unique active column, and
    # annihilates all others. The shell sum gives TP on the four columns.
    if not (
        np.all(active.sum(axis=1) == support)
        and np.all(active.max(axis=1) == support)
        and np.all(active.sum(axis=0) == length * support)
    ):
        raise ArithmeticError("incomplete rank-one Kraus certificate")
    return vertical, active, resid


def square_trial(out, length):
    """Check exact product evidence separately from a complete sector search."""
    start = time.perf_counter()
    masks = face_masks("square", length)
    vertical, active, resid = square_product_checks(length)
    support = len(vertical[0])
    out.array(f"square_strip_{length}_active_counts", active)
    rank, model = _link_table(vertical, length, out)
    _square_channel(out, length, vertical, masks, model)
    common = dict(
        model="square",
        length=length,
        width=4,
        winding=(0, 0),
        scope="four translated products",
        complete=False,
        support_per_state=support,
    )
    out.row(
        "kl_scaling",
        **common,
        case="vertical",
        shell=length,
        independent_candidates=4,
        logical_dimension=2,
        link_table_rank=rank,
        kinetic_residual_sq=resid,
        max_error_diameter_edges=2,
        max_check_diameter_edges=3,
        paired_darkness_residual=0,
        status="exact_product",
        **_resources(start),
    )
    start = time.perf_counter()
    horizontal = square_products(length, horizontal=True)
    _, resid, shells = _product_images(horizontal, masks)
    if any(x != (0 if length == 4 else length / 8) for x in resid):
        raise ArithmeticError("unexpected kinetic leakage of horizontal products")
    out.row(
        "kl_scaling",
        **common,
        case="horizontal",
        observed_shells=shells,
        kinetic_residual_sq=resid,
        independent_candidates=4 if length == 4 else 0,
        logical_dimension=0,
        status="covered_by_4x4_codes" if length == 4 else "not_a_cage",
        **_resources(start),
    )


def _alternative(out, transfer, z, words):
    """Search one other winding. Test same-orientation pairs at offset (1,2)."""
    length = transfer.length
    masks = face_masks("honeycomb", length)
    keys = dict.fromkeys(itertools.chain.from_iterable(words))
    configs = _unpack(keys, 3 * length // 2)
    coeff = np.array([[word.get(s, 0) for word in words] for s in keys], dtype=np.int64)
    label = f"honeycomb_cut11_{length}_z{z}"
    out.array(label + "_support", configs)
    out.array(label + "_kernel", coeff)
    _, residuals, shells = _product_images(words, masks)
    if any(residuals) or any(shell != [z] for shell in shells):
        raise ArithmeticError("integer honeycomb witness failed")
    active = 0
    max_bright = 0
    for p, (a, b) in enumerate(masks):
        q = 4 * ((p // 4 + 1) % length) + (p + 2) % 4
        c, d = masks[q]
        if (a | b) & (c | d):
            raise ArithmeticError("paired local checks share links")
        for word in words:
            for s, v in word.items():
                if s & (a | b | c | d) in (a | c, b | d):
                    active += 1
                    max_bright = max(max_bright, abs(v + word.get(s ^ a ^ b ^ c ^ d, 0)))
    status = dict(
        kinetic_residual_sq=residuals,
        common_darkness=max_bright == 0 and active > 0,
        active_parent_count=active,
        max_bright_integer=max_bright,
        support_sizes=[len(w) for w in words],
        native_pair_offset=(1, 2),
        paired_orientation="same",
        logical_dimension=0,
    )
    if len(words) < 2 or not status["common_darkness"]:
        return status
    # Retain a fixed qubit in the verified dark space, without a claim of
    # optimal encoding. The phase channel acts diagonally on the union basis.
    model = HoneycombQDMModel(
        lx=length,
        ly=4,
        boundary_condition="periodic",
        winding_x=transfer.winding[0],
        winding_y=transfer.winding[1],
    )
    basis = Basis.from_states(model.layout, configs)
    for sector in model.make_sectors():
        if any(not sector.check(s).satisfied for s in basis.states):
            raise ArithmeticError("alternative witness has incorrect winding")
    code = CodeSpace(basis, np.linalg.qr(coeff[:, :2].astype(float))[0])
    out.array(label + "_code", code.vectors)
    errors = [ErrorOperator("I", sparse.eye(len(keys), format="csr"))]
    for j, occ in enumerate(basis.states.T):
        errors.append(ErrorOperator(f"phase[{j}]", sparse.diags(1 - 2 * occ, dtype=float)))
    report = diagnose_knill_laflamme(code, errors)
    gram = np.array([p.matrix for p in report.pair_reports]).reshape(len(errors), len(errors), 2, 2)
    kw = dict(
        model="honeycomb",
        case="alternative_cut11_phase",
        length=length,
        winding=transfer.winding,
        shell=z,
    )
    record_kl(out, gram, [e.name for e in errors], **kw)
    record_channel(out, gram[1:, 1:] / configs.shape[1], **kw, kraus="uniform random link phase")
    # Diameter in nearest-neighbor edges on the physical periodic graph.
    # Every translated monitor has this same support up to translation.
    lattice = model.lattice
    vertices = sorted(set(lattice.plaquettes[0].sites + lattice.plaquettes[6].sites))
    edges = [(link.source, link.target) for link in lattice.links]
    graph = sparse.csr_matrix(
        (np.ones(len(edges)), tuple(zip(*edges))), shape=(lattice.num_sites, lattice.num_sites)
    )
    distances = sparse.csgraph.shortest_path(graph, directed=False, indices=vertices)
    status.update(
        logical_dimension=2,
        max_error_diameter_edges=1,
        max_check_diameter_edges=int(distances[:, vertices].max()),
    )
    return status


def available_bytes():
    """Linux host and cgroup v2 headroom. No lower bound is inferred on other hosts."""
    values = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                values.append(1024 * int(line.split()[1]))
    except OSError:
        pass
    try:
        cgroup = Path("/sys/fs/cgroup")
        cap = (cgroup / "memory.max").read_text().strip()
        if cap != "max":
            values.append(int(cap) - int((cgroup / "memory.current").read_text()))
    except OSError:
        pass
    return min(values) if values else None


def _check_native(geometry, transfer):
    dimer = build_dimer(geometry)
    if {sum(1 << int(j) for j in np.flatnonzero(c)) for c in dimer.configs} != set(transfer):
        raise ArithmeticError("transfer basis disagrees with native winding sector")
    kinetic = sum(dimer.flips)
    return {int(z): np.linalg.matrix_rank(kinetic[:, dimer.shell == z]) for z in set(dimer.shell)}


def complete_scan(out, geometry, length, *, alternative=False):
    """The rank claim is for a single square shell or every honeycomb shell."""
    start = time.perf_counter()
    square = geometry == "square"
    transfer = Transfer(geometry, length, (-2, 2 - length) if alternative else None)
    available = available_bytes()
    # Budget for the sector dictionary and packed state/degree arrays plus
    # scratch copies of incident row IDs in the largest possible peeling round.
    estimate = transfer.size * (256 + 20 * (length if square else 4 * length))
    common = dict(
        model=geometry,
        length=length,
        width=4,
        winding=transfer.winding,
        case="alternative_cut11" if alternative else "strip_rank",
        scope="all rows, Z=L" if square else "all rows, all nonempty shells",
        sector_size=transfer.size,
        estimated_bytes=estimate,
        available_bytes=available,
    )
    if not square:
        common["cut_occupations"] = (
            (transfer.winding[0] + 4) // 2,
            (transfer.winding[1] + length) // 2,
        )
    if available is not None and estimate > available:
        out.row(
            "kl_scaling",
            **common,
            status="resource_limit",
            complete=False,
            kl_status="untested",
            **_resources(start),
        )
        return
    native = _check_native(geometry, transfer) if length == 4 and not alternative else None
    witnesses = {} if alternative else None
    counted = 0
    discrepancies = []
    for detail in ranks(geometry, transfer, [length] if square else None, witnesses):
        z = detail["shell"]
        counted += detail["shell_size"]
        nullity = detail["nullity"]
        if native is not None and native[z] != detail["rank"]:
            raise ArithmeticError("exact strip rank disagrees with native all-row calculation")
        if square and (nullity < 4 or (length == 8 and nullity != 4)):
            raise ArithmeticError("rank incompatible with verified square translates")
        if not square and length > 4 and not alternative and nullity:
            discrepancies.append(z)
        out.row("rank_log", **common, **detail)
        status = "kernel_found" if nullity else "empty_kernel"
        if z in discrepancies:
            # Preserve the exact rank and all subsequent shell rows for investigation.
            status = "unexpected_kernel"
        extra = dict(logical_dimension=0)
        if alternative and nullity:
            extra = _alternative(out, transfer, z, witnesses[z])
        applicability = "inapplicable_empty_kernel" if not nullity else "rank_only"
        if extra["logical_dimension"]:
            applicability = "tested"
        elif nullity and not alternative and z == length:
            applicability = "see_separate_code_test"
        out.row(
            "kl_scaling",
            **common,
            shell=z,
            shell_size=detail["shell_size"],
            rank=detail["rank"],
            nullity=nullity,
            independent_candidates=nullity,
            complete=True,
            status=status,
            certification=detail["method"],
            kl_status=applicability,
            **extra,
            **_resources(start),
        )
    if discrepancies:
        out.metadata(f"honeycomb_{length}_unexpected_kernels", discrepancies)
    if (not square and counted != transfer.size) or not counted:
        raise ArithmeticError("incomplete shell partition")


def run(out, profile):
    out.metadata(
        "strips",
        dict(
            width=4,
            boundaries="periodic",
            kinetic="real unit flip",
            basis="native qlinks link bits, x-major, y minor, little-endian",
            square_logical="translations (dx,dy)=(0,0),(0,1)",
            square_product_certificate=_periodic_motif().to_summary_dict(),
            local_search_seed=1234,
            omitted_product_lengths=[] if profile == "server" else [8, 12, 16, 20],
            omitted_full_rank_lengths=[] if profile == "server" else [8, 12],
            alternative_winding="honeycomb (-2,2-L), same orientation at (dx,dy)=(1,2)",
            elimination="transfer order, sector row IDs in native face order, then "
            "ascending forced column IDs per batch, little-endian int32 SHA256",
            limits="finite width only, conditional alternative search varies Wy",
        ),
    )
    for length in (4,) if profile == "smoke" else (4, 8, 12, 16, 20):
        print(f"Checking translated square products at {length}x4", flush=True)
        square_trial(out, length)
    for length in (4,) if profile == "smoke" else (4, 8, 12):
        for geometry in ("square", "honeycomb"):
            print(f"Ranking {geometry} {length}x4 shell columns", flush=True)
            complete_scan(out, geometry, length)
        if length > 4:
            print(f"Separate honeycomb cut (1,1) search at {length}x4", flush=True)
            complete_scan(out, "honeycomb", length, alternative=True)
