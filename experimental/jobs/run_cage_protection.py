"""Run independent local protection experiments and assemble a return archive."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import platform
import re
import resource
import shlex
import subprocess
import sys
import tarfile
import time
import traceback
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experimental.jobs.cage_protection.results import Results, encode  # noqa: E402

DEFAULT_STAGES = (
    "spin_kl",
    "dimer_codes",
    "obstruction",
    "spin_dynamics",
    "dimer_dynamics",
    "logical_dynamics",
    "strips",
    "strip_dynamics",
)
STAGES = (*DEFAULT_STAGES, "spin_preparation_deformation", "size_sweeps")


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _provenance():
    sha = os.environ.get("QLINKS_SOURCE_COMMIT")
    dirty = os.environ.get("QLINKS_SOURCE_DIRTY")
    if not sha:
        try:
            sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            dirty = len(
                subprocess.check_output(
                    [
                        "git",
                        "status",
                        "--porcelain",
                        "--",
                        "qlinks",
                        "experimental/jobs",
                        "scripts/docker",
                    ],
                    cwd=ROOT,
                    text=True,
                ).splitlines()
            )
        except (OSError, subprocess.CalledProcessError):
            sha = None
    files = [
        *Path(__file__).with_name("cage_protection").rglob("*.py"),
        Path(__file__),
        ROOT / "scripts/docker/docker_run_evidence_job.sh",
        ROOT / "uv.lock",
        ROOT / "experimental/jobs/jump_bridge_p0.py",
        *(ROOT / "qlinks").rglob("*.py"),
    ]
    versions = {}
    for name in ("numpy", "scipy", "matplotlib", "pandas", "networkx", "qlinks"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "source tree"
    return dict(
        commit=sha,
        dirty_paths=int(dirty) if dirty is not None else None,
        source_sha256={str(p.relative_to(ROOT)): _hash(p) for p in sorted(files)},
        python=sys.version,
        libraries=versions,
        platform=platform.platform(),
        command=shlex.join([sys.executable, *sys.argv]),
        environment={
            k: os.getenv(k)
            for k in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "QLINKS_DOCKER_MEMORY_LIMIT",
                "QLINKS_IMAGE",
            )
        },
        generator="-i[H,rho] + sum rate (J rho J† - {J†J,rho}/2), hbar=1",
        units="unit exchange or hopping, time in inverse energy, rates per channel",
        kl_tolerance=1e-10,
        kl_norms="operator 2-norm and Frobenius of traceless compression",
        interpretation="Unconditional population is distinct from logical entanglement fidelity. "
        "All strip results hold at fixed periodic width four.",
    )


def _manifest(out, info):
    path = out.directory / "manifest.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(encode({**info, "parameters": out.meta}, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _archive(directory):
    dest = Path(f"{directory}.tar.gz")
    tmp = Path(f"{dest}.tmp")
    with tarfile.open(tmp, "w:gz") as bundle:
        bundle.add(directory, arcname=directory.name)
    tmp.replace(dest)
    print(f"Archive: {dest}  sha256={_hash(dest)}", flush=True)


def execute(directory, profile, stages, compare_root=None, *, figures=True, sweep_cases=()):
    """Write durable stage snapshots. A failed check cannot produce a success manifest."""
    if (directory.exists() and any(directory.iterdir())) or Path(f"{directory}.tar.gz").exists():
        raise FileExistsError(f"Choose a fresh output directory: {directory}")
    directory.mkdir(exist_ok=True, parents=True)
    out = Results(directory)
    info = dict(
        **_provenance(),
        profile=profile,
        status="running",
        requested=stages,
        omitted=[s for s in STAGES if s not in stages],
        stages={},
        started=datetime.now(timezone.utc).isoformat(),
    )
    _manifest(out, info)
    failures = []
    for stage in stages:
        print(f"[{profile}] starting {stage}", flush=True)
        start = time.perf_counter()
        entry = info["stages"][stage] = {"status": "running"}
        _manifest(out, info)
        try:
            module = importlib.import_module(f"experimental.jobs.cage_protection.{stage}")
            pending = out.next_stage()
            if stage == "size_sweeps":
                module.run(pending, profile, sweep_cases)
            else:
                module.run(pending, profile)
            if stage == "dimer_codes" and compare_root is not None:
                module.check_archive(pending, compare_root)
        except Exception:
            entry.update(status="failed", traceback=traceback.format_exc())
            failures.append(stage)
            traceback.print_exc()
        else:
            # A failed scientific check must not discard independent experiments.
            # A storage failure, on the other hand, should stop this run.
            pending.save()
            out = pending
            case_table = {
                "spin_preparation_deformation": "spin_case_status",
                "size_sweeps": "size_coverage",
            }.get(stage)
            case_failures = [
                row for row in pending.rows.get(case_table, []) if row.get("status") == "failed"
            ]
            if case_failures:
                entry.update(status="failed", case_failures=case_failures)
                failures.append(stage)
            else:
                entry["status"] = "complete"
        finally:
            entry["elapsed_s"] = time.perf_counter() - start
            entry["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                1 if sys.platform == "darwin" else 1024
            )
            print(f"{stage}: {entry['status']} in {entry['elapsed_s']:.2f}s", flush=True)
            _manifest(out, info)
    try:
        from experimental.jobs.cage_protection.plot import render

        if figures:
            render(directory)
    except Exception:
        failures.append("plot")
        info["plot_failure"] = traceback.format_exc()
        traceback.print_exc()
    limited = [
        {
            k: row[k]
            for k in ("model", "length", "n", "case", "arm", "boundary", "winding", "reason")
            if k in row
        }
        for rows in out.rows.values()
        for row in rows
        if row.get("status") in {"resource_limit", "resource_limited"}
    ]
    discrepancies = [k for k in out.meta if k.endswith("_unexpected_kernels")]
    discrepancies.extend(
        {
            k: row[k]
            for k in ("case", "length", "n", "arm", "boundary", "reason", "witness_key")
            if k in row
        }
        for row in out.rows.get("spin_case_status", [])
        if row.get("status") == "needs_review"
    )
    discrepancies.extend(
        {k: row[k] for k in ("case", "rule_id", "reference_case")}
        for row in out.rows.get("size_rules", [])
        if row["rule_changed"]
    )
    if discrepancies:
        print(f"Cases requiring review: {discrepancies}", flush=True)
    info.update(
        status="failed"
        if failures
        else ("resource_limited" if limited else ("needs_review" if discrepancies else "complete")),
        discrepancies=discrepancies,
        resource_limits=limited,
        failed=failures,
        pending=[s for s in stages if s not in info["stages"]],
        finished=datetime.now(timezone.utc).isoformat(),
        files={
            p.name: _hash(p)
            for p in directory.iterdir()
            if p.is_file() and p.name != "manifest.json"
        },
    )
    _manifest(out, info)
    _archive(directory)
    if failures:
        raise RuntimeError(f"Failed stages: {', '.join(failures)}. See {directory}/manifest.json")
    if limited:
        print(f"Resource-limited cases: {limited}", flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "compute"), default="all")
    parser.add_argument(
        "--profile",
        choices=("smoke", "server"),
        help="Defaults to smoke or the source run's profile.",
    )
    parser.add_argument(
        "--only", nargs="+", choices=STAGES, help="Run just these independent stages."
    )
    parser.add_argument(
        "--run-id", default=datetime.now(timezone.utc).strftime("cage_protection_%Y%m%dT%H%M%SZ")
    )
    parser.add_argument("--data-dir", type=Path, help="Fresh destination, archived alongside it.")
    parser.add_argument(
        "--source-data-dir",
        type=Path,
        help="Retry failed continuing-monitoring cases from a saved spin run.",
    )
    parser.add_argument(
        "--compare-root", type=Path, help="Optional parent of both native 4x4 archives."
    )
    parser.add_argument(
        "--sweep-case",
        nargs="+",
        action="extend",
        help="Select spin, dimers, a sequence, or individual keys such as square-8.",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.run_id):
        parser.error("Expected a single run-id component")
    stages = tuple(dict.fromkeys(args.only or DEFAULT_STAGES))
    if args.sweep_case:
        if "size_sweeps" not in stages or args.source_data_dir:
            parser.error("--sweep-case requires --only size_sweeps")
        from experimental.jobs.cage_protection.size_sweeps import plan

        try:
            plan(args.profile or "smoke", args.sweep_case)
        except ValueError as error:
            parser.error(str(error))
    if args.compare_root and "dimer_codes" not in stages:
        parser.error("--compare-root needs the dimer_codes stage")
    path = args.data_dir or ROOT / "experimental/data/evidence_jobs" / args.run_id
    if args.source_data_dir:
        if args.compare_root or (args.only and stages != ("spin_preparation_deformation",)):
            parser.error("--source-data-dir retries the spin_preparation_deformation stage only")
        from experimental.jobs.cage_protection.spin_monitor_retry import repair

        repair(
            args.source_data_dir.resolve(),
            path.resolve(),
            figures=args.stage == "all",
            expected_profile=args.profile,
        )
    else:
        execute(
            path.resolve(),
            args.profile or "smoke",
            stages,
            args.compare_root,
            figures=args.stage == "all",
            sweep_cases=args.sweep_case or (),
        )


if __name__ == "__main__":
    main()
