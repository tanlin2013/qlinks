"""Recompute failed continuing-monitoring cases in a separate evidence archive."""

from __future__ import annotations

import csv
import json
import os
import re
import resource
import shutil
import sys
import tarfile
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from ..run_cage_protection import _hash, _provenance
from .results import Results, _cell, encode
from .spin_deformation_model import build_arm, build_sector
from .spin_deformation_monitor import _MonitoringPointError, cases, monitored_case
from .spin_deformation_plots import render
from .spin_preparation_deformation import _summary

STAGE = "spin_preparation_deformation"
KEY_FIELDS = ("length", "n", "boundary", "arm")
MONITOR = "spin_shell_monitoring"
CHECKS = "spin_control_checks"
STATUS = "spin_case_status"
FIGURES = {
    f"{stem}.{ext}"
    for stem in ("spin_preparation_deformation", "spin_shell_recovery", MONITOR)
    for ext in ("pdf", "png")
}
REQUIRED = {
    f"{MONITOR}.csv",
    f"{CHECKS}.csv",
    f"{STATUS}.csv",
    "spin_run_summary.json",
    "spin_tower_certificates.csv",
    "spin_shell_recovery.csv",
    "spin_preparation_deformation.csv",
    "spin_witnesses.npz",
    "spin_deformations.json",
}


def _key(row):
    if not all(row.get(k) not in ("", None) for k in KEY_FIELDS):
        return None
    return int(row["length"]), int(row["n"]), row["boundary"], row["arm"]


def _failures(rows, profile):
    eligible = set(cases(profile))
    found = set()
    for row in rows:
        if row.get("status") != "failed":
            continue
        key = _key(row)
        if row.get("case") != "continuing_monitoring" or key not in eligible:
            raise ValueError(f"Unsupported failed case in source: {row}")
        if key in found:
            raise ValueError(f"Duplicate failed case in source: {key}")
        found.add(key)
    if not found:
        raise ValueError("Source contains no eligible failed monitoring cases")
    return found


def _source(source, expected_profile):
    path = source / "manifest.json"
    if path.is_symlink():
        raise ValueError("Expected a regular manifest in the extracted run directory")
    raw = path.read_bytes()
    info = json.loads(raw)
    profile = info.get("profile")
    if expected_profile is not None and profile != expected_profile:
        raise ValueError(f"Source profile {profile!r} differs from requested {expected_profile!r}")
    if (
        info.get("requested") != [STAGE]
        or info.get("failed") != [STAGE]
        or info.get("pending")
        or info.get("status") != "failed"
        or not info.get("commit")
        or set(info.get("stages", {})) != {STAGE}
        or info["stages"][STAGE].get("status") != "failed"
    ):
        raise ValueError("Expected a finished failed run of just spin_preparation_deformation")
    failed = _failures(info["stages"][STAGE].get("case_failures", ()), profile)
    files = info.get("files", {})
    missing = REQUIRED.difference(files)
    if missing:
        raise ValueError(f"Source manifest is missing required files: {sorted(missing)}")
    for name, digest in files.items():
        if (
            Path(name).name != name
            or name in (".", "..", "manifest.json", "source_manifest.json")
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
        ):
            raise ValueError(f"Invalid file declaration in source manifest: {name!r}")
    return info, raw, failed


def _verified_copy(source, work, files):
    for name, digest in files.items():
        path = source / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or non-regular declared source file: {name}")
        shutil.copyfile(path, work / name)
        if _hash(work / name) != digest:
            raise ValueError(f"Source SHA-256 mismatch for {name}")


def _csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def _replace_rows(path, drop, added):
    """Preserve input cell strings, including floating-point precision."""
    temp = path.with_suffix(".new")
    with (
        path.open(encoding="utf-8", newline="") as old,
        temp.open("w", encoding="utf-8", newline="") as new,
    ):
        reader = csv.DictReader(old)
        keys = dict.fromkeys((*reader.fieldnames, *(k for r in added for k in r)))
        writer = csv.DictWriter(new, fieldnames=list(keys))
        writer.writeheader()
        removed = 0
        for row in reader:
            if drop(row):
                removed += 1
            else:
                writer.writerow(row)
        for row in added:
            writer.writerow({k: _cell(v) for k, v in row.items()})
    temp.replace(path)
    return removed


def rerun_case(out, key, original_arm):
    length, n, boundary, arm_name = key
    sector = build_sector(length, n, boundary)
    arm = build_arm(sector, arm_name)
    if arm.metadata["hamiltonian_hash"] != original_arm.get("hamiltonian_hash") or encode(
        sector.fixed_hashes
    ) != encode(original_arm.get("fixed_hashes")):
        raise ValueError(
            f"Rebuilt Hamiltonian, basis or controls differ from the original for {key}"
        )
    probes = dict(gradient=sector.probes["kinetic"], shell_defect=sector.probes["potential"])
    monitored_case(out, sector, arm.hamiltonian, probes, arm_name)


def _expected_rows(key):
    """Independently enumerate every observation requested by the archived grid."""
    length, n, boundary, arm = key
    rates = (16, 64) if length >= 8 else (8, 16, 32, 64)
    pairs = [("none", 0), *((s, r) for s in ("kinetic", "shell", "joint") for r in rates)]
    if boundary == "open":
        pairs.extend((("shell_left_endpoints", 32), ("joint_left_endpoints", 32)))
    epsilons = (0.05,) if length >= 8 and 2 * n == length else (0.025, 0.05)
    expected = set()
    for probe in ("gradient", "shell_defect"):
        for schedule, kappa in pairs:
            extended = (length, n, boundary, arm, probe) == (
                6,
                3,
                "open",
                "baseline",
                "gradient",
            ) and (schedule == "none" or (schedule, kappa) == ("joint", 32))
            for eps in epsilons:
                expected.update(
                    (probe, schedule, eps, kappa, i / 10) for i in range(31 if extended else 11)
                )
    return expected


def _replacements(work, keys):
    """Finish all numerical work before editing the copied results."""
    out = Results(work)
    deformations = json.loads((work / "spin_deformations.json").read_text(encoding="utf-8"))
    fixed = {_key(a): a for sector in deformations["sectors"] for a in sector["arms"]}
    status = []
    for key in sorted(keys):
        print(f"Retrying continuing monitoring {key}", flush=True)
        start = perf_counter()
        data = Results(work)
        if key not in fixed:
            raise ValueError(f"Missing archived Hamiltonian and fixed operator hashes for {key}")
        try:
            rerun_case(data, key, fixed[key])
        except _MonitoringPointError as exc:
            raise RuntimeError(
                f"Continuing-monitoring retry failed for {key} at {exc.point}: {exc}"
            ) from exc
        except (ValueError, ArithmeticError, RuntimeError, AssertionError, MemoryError) as exc:
            raise RuntimeError(f"Continuing-monitoring retry failed for {key}: {exc}") from exc
        traces = data.rows[MONITOR]
        expected = _expected_rows(key)
        obs = Counter(
            (r["probe"], r["schedule"], r["epsilon"], r["kappa"], r["time"]) for r in traces
        )
        if set(obs) != expected or any(v != 1 for v in obs.values()):
            raise ValueError(
                f"Incomplete or duplicated monitoring grid for {key}: "
                f"got {len(traces)} rows, expected {len(expected)}"
            )
        if any(_key(r) != key for r in traces) or any(
            _key(r) != key or r.get("category") != "monitoring_calibration"
            for r in data.rows[CHECKS]
        ):
            raise ValueError(f"Unexpected case or category in replacement rows for {key}")
        out.rows[MONITOR].extend(traces)
        out.rows[CHECKS].extend(data.rows[CHECKS])
        status.append(
            dict(
                zip(KEY_FIELDS, key, strict=True),
                case="continuing_monitoring",
                status="complete",
                elapsed_s=perf_counter() - start,
            )
        )
    return out, status


def _typed(value):
    if value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        return json.loads(value)
    except ValueError:
        return value


def _summary_from_files(work):
    fields = {
        "length",
        "n",
        "boundary",
        "dimension",
        "kappa",
        "status",
        "solver",
        "arm",
        "family",
        "kind",
        "rank",
        "rank_lower",
        "rank_upper",
        "method",
        "witness_key",
    }
    data = {}
    for name in (
        "spin_tower_certificates",
        "spin_preparation_deformation",
        "spin_shell_recovery",
        MONITOR,
        "spin_central_bounds",
        "spin_central_recovery",
        "spin_size_checks",
        STATUS,
    ):
        path = work / f"{name}.csv"
        if path.is_file():
            data[name] = [
                {k: _typed(v) for k, v in r.items() if v != "" and (k in fields or name == STATUS)}
                for r in _csv(path)
            ]
    return _summary(SimpleNamespace(rows=data))


def _update_tables(work, keys, old_status, out, status):
    old_cases = [r for r in old_status if r.get("case") == "continuing_monitoring"]
    derived = [r for r in old_status if r.get("case") == "monitoring"]
    if len(derived) != 1 or derived[0]["status"] != "completed_with_flagged_cases":
        raise ValueError("Cannot reconcile original monitoring phase status")
    original_phase = derived[0]
    remaining_flags = sum(
        r["status"] not in ("complete", "checked") and _key(r) not in keys for r in old_cases
    )
    prior = [r.get("elapsed_s") or r.get("elapsed_seconds") for r in old_cases if _key(r) in keys]
    duration = original_phase.get("elapsed_s") or original_phase.get("elapsed_seconds")
    elapsed = None
    if duration and all(prior):
        elapsed = max(0.0, float(duration) - sum(map(float, prior))) + sum(
            r["elapsed_s"] for r in status
        )
    aggregate = dict(
        original_phase,
        flagged_cases=remaining_flags,
        status="completed_with_flagged_cases" if remaining_flags else "complete",
        elapsed_s=elapsed,
    )
    edits = {}
    for name, drop, added in (
        (MONITOR, lambda r: _key(r) in keys, out.rows[MONITOR]),
        (
            CHECKS,
            lambda r: _key(r) in keys and r.get("category") == "monitoring_calibration",
            out.rows[CHECKS],
        ),
        (
            STATUS,
            lambda r: (
                r.get("case") == "monitoring"
                or (r.get("case") == "continuing_monitoring" and _key(r) in keys)
            ),
            [*status, aggregate],
        ),
    ):
        removed = _replace_rows(work / f"{name}.csv", drop, added)
        edits[name] = dict(removed=removed, inserted=len(added))
    return edits


def _publish(work, dest):
    """Reserve both names without overwriting or exposing a partial archive."""
    final_archive = Path(str(dest) + ".tar.gz")
    temp_archive = work.parent / "return.tar.gz"
    with tarfile.open(temp_archive, "w:gz") as bundle:
        bundle.add(work, arcname=dest.name)
    digest = _hash(temp_archive)
    dest.mkdir()
    try:
        os.link(temp_archive, final_archive)
        try:
            work.replace(dest)
        except OSError:
            final_archive.unlink()
            raise
    except OSError:
        dest.rmdir()
        raise
    print(f"Archive: {final_archive}  sha256={digest}", flush=True)


def repair(source, destination, *, figures=True, expected_profile=None):
    """Verify a failed run, replace its affected monitoring cases and publish a fresh run."""
    source = Path(source).resolve(strict=True)
    dest = Path(destination).absolute()
    final_archive = Path(str(dest) + ".tar.gz")
    if (
        dest.resolve() == source
        or dest.resolve().is_relative_to(source)
        or source.is_relative_to(dest.resolve())
    ):
        raise ValueError("Original and retry directories must be separate")
    if os.path.lexists(dest) or os.path.lexists(final_archive):
        raise FileExistsError(f"Fresh output directory and archive required: {dest}")
    info, raw, keys = _source(source, expected_profile)
    dest.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    now = datetime.now(timezone.utc).isoformat()
    original_commit = info["commit"]
    with tempfile.TemporaryDirectory(prefix=".spin-retry-", dir=dest.parent) as tmp:
        work = Path(tmp) / "results"
        work.mkdir()
        _verified_copy(source, work, info["files"])
        (work / "source_manifest.json").write_bytes(raw)
        old_status = list(_csv(work / f"{STATUS}.csv"))
        if _failures(old_status, info["profile"]) != keys:
            raise ValueError("CSV and manifest disagree on the failed cases")
        out, status = _replacements(work, keys)
        edits = _update_tables(work, keys, old_status, out, status)
        summary = _summary_from_files(work)
        (work / "spin_run_summary.json").write_text(
            encode(summary, indent=2) + "\n", encoding="utf-8"
        )
        shutil.copyfile(
            Path(__file__).with_name("spin_deformation_plots.py"),
            work / "spin_deformation_plots.py",
        )
        for filename in FIGURES:
            (work / filename).unlink(missing_ok=True)
        if figures:
            render(work)
            if any(not (work / f).is_file() for f in FIGURES):
                raise ValueError("Missing regenerated figures")
        files = {p.name: _hash(p) for p in sorted(work.iterdir()) if p.is_file()}
        retried = sorted(
            (
                {f"{name}.csv" for name in (MONITOR, CHECKS, STATUS)}
                | {"spin_run_summary.json", "spin_deformation_plots.py"}
                | (FIGURES if figures else set())
            )
        )
        inherited = sorted(files.keys() - set(retried) - {"source_manifest.json"})
        if any(files[name] != info["files"].get(name) for name in inherited):
            raise ValueError("A file outside the retry scope changed")
        original_stage = info["stages"][STAGE]
        elapsed = perf_counter() - start
        info.update(_provenance())
        info.update(
            started=now,
            finished=datetime.now(timezone.utc).isoformat(),
            files=files,
            status="resource_limited"
            if info.get("resource_limits")
            else ("needs_review" if info.get("discrepancies") else "complete"),
            failed=[],
            pending=[],
            stages={
                STAGE: dict(
                    status="complete",
                    elapsed_s=elapsed,
                    process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    * (1 if sys.platform == "darwin" else 1024),
                    scope="targeted monitoring retry",
                    inherited_elapsed_s=original_stage.get("elapsed_s"),
                    inherited_process_peak_rss_bytes=original_stage.get("process_peak_rss_bytes"),
                )
            },
            retry=dict(
                original_directory=source.name,
                original_commit=original_commit,
                original_manifest_sha256=_hash(work / "source_manifest.json"),
                inherited_files=inherited,
                recomputed_files=retried,
                cases=status,
                table_changes=edits,
                figures_regenerated=figures,
                provenance=(
                    "Current revision and environment cover the retried monitoring cases and "
                    "regenerated files. source_manifest.json records the original calculation, "
                    "including retained rows in edited tables."
                ),
            ),
        )
        (work / "manifest.json").write_text(encode(info, indent=2) + "\n", encoding="utf-8")
        _publish(work, dest)
    return info
