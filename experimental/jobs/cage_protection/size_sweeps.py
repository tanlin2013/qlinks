"""Run opt-in size comparisons, committing complete cases independently."""

from __future__ import annotations

import hashlib
import resource
import shutil
import sys
import time
import traceback
from pathlib import Path

from .results import Results, encode
from .scaling.common import Case
from .scaling.comparisons import record_effects
from .strips import available_bytes

_SPIN = ("spin_central", "spin_n1", "spin_code")
_DIMERS = ("square", "honeycomb_winding", "honeycomb_cut")
_GROUPS = {"spin": _SPIN, "dimers": _DIMERS}


def plan(profile, selectors=()):
    """Accept a group, a sequence, or an exact case key. Preserve canonical order."""
    if profile not in ("smoke", "server"):
        raise ValueError(f"Unknown size profile {profile!r}")
    cases = []
    for sequence in _SPIN + _DIMERS:
        if profile == "smoke":
            lengths = (4, 6) if sequence == "spin_code" else (4,)
        elif sequence in _SPIN:
            lengths = range(4, 15, 2)
        else:
            lengths = range(4, 21 if sequence == "square" else 13, 4)
        cases.extend(Case(sequence, length, profile) for length in lengths)
    choices = {c.key for c in cases} | set(_SPIN + _DIMERS) | _GROUPS.keys()
    unknown = set(selectors) - choices
    if unknown:
        raise ValueError(
            f"Unknown {profile} sweep selection {sorted(unknown)}. Choose from {sorted(choices)}"
        )
    wanted = {name for key in selectors for name in _GROUPS.get(key, (key,))}
    return [c for c in cases if not wanted or c.sequence in wanted or c.key in wanted]


def _spin_workspace(case):
    # Incremental headroom for sparse copies, exponential actions and solver work arrays.
    if case.sequence == "spin_code":
        dimension = case.length * (case.length + 1)
        return (128 << 20) + 8192 * dimension**2
    if case.sequence == "spin_central" and case.length >= 8:
        return (6 if case.length == 14 else 2) << 30
    return 1 << 30


def _compute(out, case):
    if case.sequence in _DIMERS:
        from .scaling import targets

        # Products, ranks and dynamics have different preflight budgets.
        targets.run(out, case)
    elif case.sequence == "spin_code":
        from .scaling import logical

        logical.run(out, case)
    else:
        from .scaling import spin

        spin.run(out, case)


def _compare_rules(rows, references):
    """Compare dimensionless local data, without sector-dependent embedding details."""
    for row in rows:
        key = (row["sequence"], row["rule_id"])
        digest = hashlib.sha256(encode(row["rule_signature"]).encode()).hexdigest()
        first, expected = references.setdefault(key, (row["case"], digest))
        row.update(rule_sha256=digest, reference_case=first, rule_changed=digest != expected)


def _run_case(out, case, references):
    start = time.perf_counter()
    available = available_bytes()
    budget = (1 << 30) if available is None else max(0, 3 * available // 4)
    need = _spin_workspace(case) if case.sequence in _SPIN else None
    status = "complete"
    new = Results(out.directory)
    try:
        if need is not None and need > budget:
            new.row(
                "size_coverage",
                **case.fields,
                experiment="case",
                method="preflight",
                status="resource_limit",
                estimated_bytes=need,
                available_bytes=available,
                budget_bytes=budget,
                reason="spin workspace exceeds memory budget",
            )
        else:
            _compute(new, case)
        coverage = new.rows["size_coverage"]
        if not coverage:
            raise ValueError(f"No method coverage for {case.key}")
        if any(r["status"] == "resource_limit" for r in coverage):
            status = "limited"
        record_effects(new, case)
        _compare_rules(new.rows.get("size_rules", []), references)
    except Exception as exc:
        # Discard incomplete curves. Retain the traceback and finish independent sizes.
        traceback.print_exc()
        status = "failed"
        new = Results(out.directory)
        new.row(
            "size_coverage",
            **case.fields,
            experiment="case",
            method="execution",
            status=status,
            reason=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
    elapsed = time.perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    for table, rows in new.rows.items():
        for row in rows:
            if table == "size_coverage":
                row.update(case_elapsed_s=elapsed, process_peak_rss_bytes=rss)
            out.row(table, **row)
    for key, value in new.arrays["witnesses"].items():
        out.witness(key, value)
    out.row(
        "size_cases",
        **case.fields,
        status=status,
        elapsed_s=elapsed,
        process_peak_rss_bytes=rss,
        available_bytes=available,
        estimated_bytes=need,
    )
    print(f"  {case.key} {status} in {elapsed:.2f}s", flush=True)


def run(out, profile, selectors=()):
    """Use the same evidence archive contract for entire sweeps and individual retries."""
    cases = plan(profile, selectors)
    out.metadata(
        "size_sweeps",
        dict(
            profile=profile,
            cases=[case.key for case in cases],
            seed=1234,
            strip_width=4,
            spin_hamiltonian=dict(exchange=1, anisotropy=0.35, field=0),
            dimer_hamiltonian=dict(flip=-1, potential=0.7),
            threshold=0.99,
            rule_tolerance=1e-10,
            spin_relaxation_tolerance=2e-8,
            spin_drive=dict(epsilon=0.05, kappa=8, time=1),
            strip_drive=dict(epsilon=0.1, kappa=64, time=1),
            population="Tr(P rho), drive loss 1 - Tr(P rho)",
            reference="Trace-preserving erasure decoder, no division by code success",
            spin="Periodic, n=L/2 or n=1. Encoded inputs use a separate pair of sectors.",
            dimers="Periodic strips of fixed width four. Compare lengths within each sequence.",
            interpretation="Finite-time populations and unconditional decoded Bell overlaps. "
            "A population curve alone cannot certify attraction.",
            rule_comparison="First available size per sequence and rule in this selection.",
            memory="Estimated incremental bytes. Peak RSS is cumulative across the process.",
            bounds="Bounds exclude roundoff. Sampling intervals are pointwise.",
        ),
    )
    out.directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        Path(__file__).with_name("scaling") / "plots.py", out.directory / "size_plots.py"
    )
    references = {}
    for case in cases:
        print(f"  starting {case.key}", flush=True)
        _run_case(out, case, references)
        out.save()
