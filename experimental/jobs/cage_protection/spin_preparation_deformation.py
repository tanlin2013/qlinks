"""Preparation in full spin-one magnetization sectors with fixed local controls."""

from __future__ import annotations

import shutil
from functools import partial
from pathlib import Path
from time import monotonic, perf_counter

from . import spin_deformation_central, spin_deformation_monitor, spin_deformation_recovery
from .results import array_hash
from .spin_deformation_model import arm_names, build_arm, build_sector, record_arm, record_sector
from .spin_deformation_rank import record_ranks


def sectors(profile):
    if profile == "smoke":
        return [(4, n, bc) for n in (1, 2) for bc in ("open", "periodic")] + [(6, 3, "periodic")]
    if profile != "server":
        raise ValueError(f"Unknown profile {profile!r}")
    grid = [
        (length, n, boundary)
        for length in (3, 4, 5, 6, 8)
        for n in range(length + 1)
        for boundary in (("open",) if length % 2 else ("open", "periodic"))
    ]
    return grid + [(size, 1, bc) for size in (10, 12, 14, 16) for bc in ("open", "periodic")]


class _Evidence:
    """Keep this stage's basis and witness maps in their own NPZ in a combined run."""

    def __init__(self, out):
        self.row = out.row
        self.witness = partial(out.witness, group="spin_witnesses")
        self.metadata = out.metadata


def _summary(out):
    ranks = out.rows.get("spin_tower_certificates", [])
    certified = [
        {k: r[k] for k in ("length", "n", "boundary", "dimension", "rank", "method")}
        for r in ranks
        if r.get("kind") == "jump_only"
        and r.get("family") == "full"
        and r.get("rank") == r["dimension"]
    ]
    largest = {}
    for table in (
        "spin_preparation_deformation",
        "spin_shell_recovery",
        "spin_shell_monitoring",
        "spin_central_bounds",
        "spin_central_recovery",
        "spin_size_checks",
    ):
        for row in out.rows.get(table, []):
            method = row.get("solver")
            if table == "spin_central_bounds" and row.get("status") == "bounded":
                method = "first_click_interval" if row["kappa"] else "unitary_vector_exponential"
            if not method:
                continue
            filling = "central" if 2 * row["n"] == row["length"] else "near_polarized"
            key = (table, method, filling)
            if row["length"] > largest.get(key, {}).get("length", 0):
                largest[key] = {k: row[k] for k in ("length", "n", "boundary", "dimension")}
    return dict(
        full_jump_only_certificates=certified,
        largest_observed=[
            dict(table=tab, solver=m, filling=f, **v) for (tab, m, f), v in sorted(largest.items())
        ],
        missing_or_flagged=[
            row
            for row in out.rows.get("spin_case_status", [])
            if row.get("status") not in ("complete", "checked")
        ],
        incomplete_rank_bounds=[
            {
                k: row[k]
                for k in (
                    "length",
                    "n",
                    "boundary",
                    "arm",
                    "family",
                    "rank_lower",
                    "rank_upper",
                    "witness_key",
                )
                if k in row
            }
            for row in ranks
            if row.get("rank_lower") is not None and row["rank_lower"] != row["rank_upper"]
        ],
    )


def _size_check(out, length):
    """A two-time exact density check in a small, near-polarized physical sector."""
    from .spin_deformation_solver import curve

    sector = build_sector(length, 1, "periodic")
    arm = build_arm(sector, "inhom_plus")
    start = sector.sources["potential"]
    times = (0.0, 2.0)
    for row in curve(sector, arm.hamiltonian, sector.preparation, start, times, check_step=True):
        out.row(
            "spin_size_checks",
            **sector.labels,
            arm=arm.name,
            protocol="full",
            source="potential",
            initial_hash=array_hash(start),
            hamiltonian_hash=arm.metadata["hamiltonian_hash"],
            **row,
        )
    key = f"size_L{length}_n1"
    out.witness(key + "_configs", sector.configs)
    out.witness(key + "_target", sector.target)
    out.witness(key + "_source", start)
    out.metadata(
        key,
        dict(
            couplings=arm.metadata,
            fixed_hashes=sector.fixed_hashes,
            time_grid=times,
            unit_rate_per_jump=True,
            initial_state="normalized potential-defect source",
        ),
    )


def run(out, profile):
    grid = sectors(profile)
    data = _Evidence(out)
    central = (4,) if profile == "smoke" else (4, 10, 12, 14)
    records = dict(
        units="J_ref=1, times in inverse reference exchange",
        generator="D[J]rho = J rho J† - {J†J,rho}/2",
        basis="full fixed total Sz, no translation resolution",
        sectors=[],
        central_ring_lengths=central,
        central_proof="Comparator algebra over F_65537 on binary words, then reverse R and T "
        "adjoint paths on configurations containing zeros.",
        central_drive="Unitary and first-click bounds at finite drive, excluding rounding error. "
        "The full preparation grid ends at L=8. The selected central recovery at L=10,12 "
        "starts from the normalized potential-defect source and follows all pumps to t=5.",
    )
    out.documents["spin_deformations"] = records
    data.metadata(
        "spin_preparation_deformation",
        dict(
            profile=profile,
            sector_grid=grid,
            central_ring_lengths=central,
            solver_seed_base=1234,
            static_tolerance=1e-10,
            rank_prime=65537,
            couplings="spin_deformations.json",
            case_status="spin_case_status.csv",
            first_passage="first observed crossing at sampled times",
        ),
    )
    out.directory.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("spin_deformation_plots.py")
    shutil.copyfile(script, out.directory / script.name)
    last = monotonic()

    def checkpoint(force=False):
        nonlocal last
        if force or monotonic() - last >= 60:
            out.save()
            last = monotonic()

    def attempt(label, work, **case):
        start = perf_counter()
        previous = len(out.rows.get("spin_case_status", ()))
        try:
            work()
        except (ArithmeticError, ValueError, RuntimeError, AssertionError, MemoryError) as exc:
            status = "resource_limit" if isinstance(exc, MemoryError) else "failed"
            data.row(
                "spin_case_status",
                case=label,
                status=status,
                reason=repr(exc),
                elapsed_s=perf_counter() - start,
                **case,
            )
            print(f"{label} {case}: {status} ({exc})", flush=True)
        else:
            children = out.rows.get("spin_case_status", [])[previous:]
            flagged = sum(row["status"] not in ("complete", "checked") for row in children)
            data.row(
                "spin_case_status",
                case=label,
                status="completed_with_flagged_cases" if flagged else "complete",
                flagged_cases=flagged,
                elapsed_s=perf_counter() - start,
                **case,
            )
        checkpoint()

    for length, n, boundary in grid:
        case = dict(length=length, n=n, boundary=boundary)

        def static(length=length, n=n, boundary=boundary):
            sector = build_sector(length, n, boundary)
            summary = record_sector(data, sector)
            arms = {}
            arm_records = []
            for name in dict.fromkeys((*arm_names(sector), "h_off", "d_zero")):
                arm = build_arm(sector, name)
                row = record_arm(data, sector, arm)
                arms[name] = arm
                arm_records.append(row)
                data.row(
                    "spin_tower_certificates",
                    **sector.labels,
                    arm=name,
                    kind="static",
                    method="native_hamiltonian",
                    target_dimension=1,
                    status="checked",
                    **{
                        k: row[k]
                        for k in (
                            "compatible",
                            "eigen_residual",
                            "hamiltonian_hash",
                            "target_energy",
                        )
                        if k in row
                    },
                )
            records["sectors"].append(dict(sector=summary, arms=arm_records))
            if length != 8 or n in (0, 1, 4, 7, 8):
                record_ranks(data, sector, arms, profile)

        attempt("sector_and_ranks", static, **case)
    checkpoint(True)
    # Independent numerical failures are recorded per case. The outer runner
    # archives all completed cases, marks the stage failed and exits nonzero.
    attempt(
        "preparation_and_recovery", lambda: spin_deformation_recovery.run(data, profile, checkpoint)
    )
    checkpoint(True)
    attempt("monitoring", lambda: spin_deformation_monitor.run(data, profile, checkpoint))
    checkpoint(True)
    if profile == "smoke":
        for length in (12, 14):
            attempt(
                "near_polarized_size_check",
                partial(_size_check, data, length),
                length=length,
                n=1,
                boundary="periodic",
            )
    for length in central:
        attempt(
            "central_ring_bounds",
            partial(spin_deformation_central.record, data, length, recovery=length in (10, 12)),
            length=length,
            n=length // 2,
            boundary="periodic",
        )
    out.documents["spin_run_summary"] = _summary(out)
    checkpoint(True)
