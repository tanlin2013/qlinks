"""Select fixed-width target families before constructing a sector evolution."""

from __future__ import annotations

from functools import cache

import numpy as np

from ..dimer_controls import embed_control
from ..results import Results, array_hash
from ..strip_rank import Transfer
from ..strips import available_bytes, complete_scan, product_support, square_product_checks
from . import dimer

# The rank, support and evolution workspaces do not coexist. Even when the host
# reports plentiful memory, only attempt the sizes in the tested method grids.
_ALLOWANCE = 64 << 20
_DYNAMIC = ("recovery", "monitoring", "logical")


def _budget(work):
    """Use at most 75% of host/cgroup headroom, with 64 MiB for fixed scratch."""
    available = available_bytes()
    limit = (1 << 30) if available is None else max(0, 3 * available // 4)
    return dict(estimated_bytes=work + _ALLOWANCE, available_bytes=available, budget_bytes=limit)


def _gap(out, labels, experiments, status, reason, **extra):
    for experiment in experiments:
        out.row(
            "size_coverage",
            **labels,
            experiment=experiment,
            method="not_run",
            status=status,
            reason=reason,
            **extra,
        )


def _pattern_count(transfer, mask, bits):
    """Count compatible exteriors by fixing the patch in the column transfer."""

    @cache
    def count(x, left, seam, wy):
        shift = x * transfer.width_bits
        if (mask >> shift) == 0:
            return transfer.suffix(x, left, seam, wy)
        local = (mask >> shift) & ((1 << transfer.width_bits) - 1)
        return sum(
            count(x + 1, right, seam, wy + transfer.delta(x, cut))
            for right, word, cut in transfer.steps[left]
            if (word ^ (bits >> shift)) & local == 0
        )

    return sum(count(0, seam, seam, transfer.start_y) for seam in transfer.seams)


def _product_rule(out, case, transfer, products):
    """Check the selected physical rule without constructing the full strip basis."""
    rule = dimer.square_rule(case.length)
    patch, output = tuple(rule["support"]), tuple(rule["output"])
    configs, target, model = product_support(products, case.length)

    # The two local patterns give identical site occupations and winding for
    # every exterior. Count both domains independently, even off the target.
    delta = np.zeros(configs.shape[1], dtype=int)
    delta[list(patch)] = 2 * np.asarray(output, dtype=int) - 1
    for site in model.lattice.sites:
        if delta[model.lattice.incident_links(site.id)].sum():
            raise ArithmeticError("Square patch changes a site occupation")
    for sector in model.make_sectors():
        if delta[sector.variable_indices] @ sector.signs:
            raise ArithmeticError("Square patch changes a winding")
    mask = sum(1 << int(i) for i in patch)
    bits = sum(int(v) << int(i) for v, i in zip(output, patch, strict=True))
    count = _pattern_count(transfer, mask, bits)
    if not count or count != _pattern_count(transfer, mask, mask ^ bits):
        raise ArithmeticError("Unequal parent counts in the winding sector")

    # Pair cancellation closes the union of product supports under both
    # parent substitutions. J†T and QVT therefore need no off-support rows.
    jump, phase, active = embed_control(configs, patch, output)
    monitor = jump.T @ jump
    source = phase[:, None] * target
    inflow = np.linalg.norm(jump.T @ target)
    response = np.linalg.norm(monitor @ source)
    darkness = np.linalg.norm(jump @ target)
    if active > count or not (inflow > 1e-10 and response > 1e-10 and darkness <= 1e-10):
        raise ArithmeticError("Invalid product patch or target coupling")
    np.testing.assert_allclose(monitor @ source, source, atol=1e-10, rtol=0)
    out.row(
        "size_rules",
        **case.fields,
        **rule,
        method="support_and_transfer",
        sector_dimension=transfer.size,
        allowed_outputs=True,
        exteriors=count,
        target_exteriors=active,
        direct_inflow=inflow,
        monitor_response=response,
        darkness=darkness,
        support_hash=array_hash(configs),
        target_hash=array_hash(target),
    )
    out.row(
        "size_coverage",
        **case.fields,
        experiment="rules",
        method="support_and_transfer",
        sector_dimension=transfer.size,
        target_dimension=4,
        status="complete",
    )


def _rank(out, labels, budget):
    """Keep every kinetic output row and distinguish a selected target from its shell."""
    geometry = labels["geometry"]
    length = labels["length"]
    square = geometry == "square"
    cut = labels["sequence"] == "honeycomb_cut"
    selected = length if square else (6 if cut else 4)
    # Isolate legacy KL arrays/metadata from any separately requested strips stage.
    scan = Results(out.directory)
    complete_scan(scan, geometry, length, alternative=cut)
    rows = {r["shell"]: r for r in scan.rows["kl_scaling"] if r["complete"]}
    if not rows:  # Headroom can drop between our preflight and complete_scan.
        return None
    for detail in scan.rows["rank_log"]:
        z = detail["shell"]
        entry = rows[z]
        out.row(
            "size_ranks",
            **(detail | labels),
            selected=z == selected,
            status=entry["status"],
            common_darkness=entry.get("common_darkness"),
            active_parent_count=entry.get("active_parent_count"),
            max_bright_integer=entry.get("max_bright_integer"),
        )
    row = rows.get(selected, {})
    dimension = 4 if square else row.get("nullity", 0)
    out.row(
        "size_coverage",
        **labels,
        **budget,
        experiment="rank",
        method="all_rows_integer",
        status="complete",
        shell=selected,
        shell_size=row.get("shell_size", 0),
        shell_nullity=row.get("nullity", 0),
        target_dimension=dimension,
        shells_checked=len(rows),
        nonempty_kernels=sum(r["nullity"] > 0 for r in rows.values()),
    )
    return dimension, row


def run(out, case):
    """One strip length, with independent gates for products, rank and dynamics."""
    length = case.length
    square = case.sequence == "square"
    cut = case.sequence == "honeycomb_cut"
    geometry = "square" if square else "honeycomb"
    transfer = Transfer(geometry, length, (-2, 2 - length) if cut else None)
    labels = dict(
        **case.fields,
        geometry=geometry,
        width=4,
        boundary="periodic",
        winding=transfer.winding,
        sector_dimension=transfer.size,
    )
    if not square:
        labels["cut_occupations"] = (1, 1 if cut else length // 2)

    if square:
        # Four supports with amplitudes, output dictionaries, packed links,
        # uniqueness checks and local sparse matrices. No sector-size factor.
        product = _budget(4 * (1 << (length // 2)) * (4096 + 512 * length))
        if product["estimated_bytes"] > product["budget_bytes"]:
            _gap(
                out,
                labels,
                ("product", "rank", "rules", *_DYNAMIC),
                "resource_limit",
                "product workspace",
                **product,
            )
            return
        products, active, residuals = square_product_checks(length)
        out.row(
            "size_coverage",
            **labels,
            **product,
            experiment="product",
            method="translated_products",
            status="complete",
            target_dimension=4,
            support_per_state=len(products[0]),
            kinetic_residual_sq=residuals,
            paired_darkness_residual=0,
            active_hash=array_hash(active),
        )
    # Sector dictionary, packed configurations and peeling work arrays,
    # following strips.complete_scan. Full square work stops at 12x4.
    rank = _budget(transfer.size * (256 + 20 * (length if square else 4 * length)))
    if square and length > 12:
        _product_rule(out, case, transfer, products)
        labels["target_dimension"] = 4
        reason = "full-sector grid ends at 12x4"
        _gap(out, labels, ("rank",), "product_only", reason, **rank)
        _gap(out, labels, _DYNAMIC, "product_only", reason, **_budget(4096 * transfer.size))
        return

    result = None
    if rank["estimated_bytes"] <= rank["budget_bytes"]:
        result = _rank(out, labels, rank)
    if result is None:
        skipped = ("rank", *_DYNAMIC)
        if square:
            _product_rule(out, case, transfer, products)
        else:
            skipped = ("rules", *skipped)
        _gap(out, labels, skipped, "resource_limit", "rank workspace", **rank)
        return

    dimension, selected = result
    labels["target_dimension"] = dimension
    if not dimension:
        _gap(out, labels, ("rules", *_DYNAMIC), "empty_kernel", "selected shell has zero nullity")
        return
    if (cut and not selected["common_darkness"]) or (
        case.sequence == "honeycomb_winding" and length != 4
    ):
        _gap(
            out,
            labels,
            ("rules", "monitoring", "recovery"),
            "unsupported_control",
            "no verified active, dark patch on this target",
        )
        _gap(
            out,
            labels,
            ("logical",),
            "no_encoding" if dimension < 2 else "unsupported_control",
            "no paired control or qubit",
        )
        return

    dynamic = _budget(4096 * transfer.size)
    if dynamic["estimated_bytes"] > dynamic["budget_bytes"]:
        if square:
            _product_rule(out, case, transfer, products)
        else:
            _gap(out, labels, ("rules",), "resource_limit", "sector workspace", **dynamic)
        _gap(out, labels, _DYNAMIC, "resource_limit", "sector workspace", **dynamic)
        return

    start = len(out.rows["size_coverage"])
    dimer.run(out, case, dimension)
    for row in out.rows["size_coverage"][start:]:
        row.update(dynamic)
