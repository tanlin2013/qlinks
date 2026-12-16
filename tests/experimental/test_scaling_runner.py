"""Opt-in dispatch, replay and archive contracts for the size sweep."""

import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from experimental.jobs.cage_protection import size_sweeps
from experimental.jobs.cage_protection.results import Results
from experimental.jobs.cage_protection.scaling.comparisons import record_effects
from experimental.jobs.run_cage_protection import DEFAULT_STAGES, execute


def test_sequence_and_size_selection_is_stable():
    assert "size_sweeps" not in DEFAULT_STAGES
    assert len(size_sweeps.plan("smoke")) == 7
    cases = size_sweeps.plan("server", ["square-12", "spin_code", "spin_code-6"])
    assert [c.length for c in cases] == [4, 6, 8, 10, 12, 14, 12]
    assert cases[-1].key == "square-12"
    assert cases[1] == size_sweeps.plan("server", ["spin_code-6"])[0]
    assert len(size_sweeps.plan("server", ["spin", "dimers"])) == 29
    with pytest.raises(ValueError, match="square-12"):
        size_sweeps.plan("smoke", ["square-12"])


def _rows(path):
    with path.open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def test_size_failure_is_archived_without_partial_rows(tmp_path, monkeypatch):
    def synthetic(out, case):
        out.row("size_ranks", **case.fields, shell=4)
        if case.length == 4:
            raise ArithmeticError("failed benchmark")
        out.row(
            "size_coverage", **case.fields, experiment="rank", method="fixture", status="complete"
        )

    monkeypatch.setattr(size_sweeps, "_compute", synthetic)
    monkeypatch.setattr(size_sweeps, "available_bytes", lambda: 10 << 30)
    run = tmp_path / "check"
    with pytest.raises(RuntimeError, match="Failed stages"):
        execute(run, "smoke", ("size_sweeps",), sweep_cases=["spin_code"], figures=False)
    info = json.loads((run / "manifest.json").read_text())
    (failure,) = info["stages"]["size_sweeps"]["case_failures"]
    assert failure["case"] == "spin_code-4"
    assert "failed benchmark" in failure["traceback"]
    assert [r["case"] for r in _rows(run / "size_ranks.csv")] == ["spin_code-6"]
    assert (tmp_path / "check.tar.gz").is_file()


def test_rule_changes_are_flagged_by_sequence(tmp_path, monkeypatch):
    def changed(out, case):
        out.row(
            "size_coverage", **case.fields, experiment="rules", method="fixture", status="complete"
        )
        out.row(
            "size_rules", **case.fields, rule_id="fixture", rule_signature={"rate": case.length}
        )

    monkeypatch.setattr(size_sweeps, "_compute", changed)
    monkeypatch.setattr(size_sweeps, "available_bytes", lambda: 10 << 30)
    run = tmp_path / "change"
    info = execute(run, "smoke", ("size_sweeps",), sweep_cases=["spin"], figures=False)
    assert info["status"] == "needs_review"
    assert info["discrepancies"] == [
        dict(case="spin_code-6", reference_case="spin_code-4", rule_id="fixture")
    ]


@pytest.mark.integration
def test_resource_gap_can_be_rendered_without_curves(tmp_path, monkeypatch):
    monkeypatch.setattr(size_sweeps, "available_bytes", lambda: 4096)
    run = tmp_path / "limited"
    info = execute(run, "smoke", ("size_sweeps",), sweep_cases=["spin_central-4"])
    assert info["status"] == "resource_limited"
    assert info["resource_limits"][0]["case"] == "spin_central-4"
    assert "size_curves.csv" not in info["files"]
    assert "size_spin_central.png" in info["files"]


@pytest.mark.integration
def test_docker_single_case_replays_with_standalone_plotter(tmp_path):
    root = Path(__file__).resolve().parents[2]
    env = dict(
        os.environ,
        QLINKS_DOCKER_DRY_RUN="1",
        QLINKS_DATA_DIR=str(tmp_path / "data"),
        QLINKS_OUTPUT_DIR=str(tmp_path / "out"),
        QLINKS_NUM_THREADS="1",
        QLINKS_DOCKER_MEMORY_LIMIT="32g",
    )
    cmd = [
        str(root / "scripts/docker/docker_run_evidence_job.sh"),
        "cage_protection",
        "--profile",
        "server",
        "--only",
        "size_sweeps",
        "--sweep-case",
        "honeycomb_cut-4",
    ]
    result = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, check=True)
    argv = shlex.split(result.stdout.splitlines()[1])
    assert argv[argv.index("--memory") + 1] == "32g"
    run = tmp_path / "one"
    subprocess.run(
        [sys.executable, *argv[argv.index("python") + 1 :], "--data-dir", str(run)],
        cwd=root,
        check=True,
    )
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["requested"] == ["size_sweeps"]
    assert manifest["parameters"]["size_sweeps"]["cases"] == ["honeycomb_cut-4"]
    assert "experimental/jobs/cage_protection/scaling/dimer.py" in manifest["source_sha256"]
    assert any(r["status"] == "no_encoding" for r in _rows(run / "size_coverage.csv"))
    effects = _rows(run / "size_effects.csv")
    exact, bound = sorted(
        (r for r in effects if r["experiment"] == "monitoring"), key=lambda r: r["method"]
    )
    assert float(bound["loss_ratio_lower"]) <= float(exact["loss_ratio"])
    assert float(exact["loss_ratio"]) <= float(bound["loss_ratio_upper"])
    with tarfile.open(tmp_path / "one.tar.gz") as bundle:
        for name, digest in manifest["files"].items():
            assert hashlib.sha256(bundle.extractfile("one/" + name).read()).hexdigest() == digest
    (run / "size_sweeps.pdf").unlink()
    subprocess.run(
        [sys.executable, "-I", str(run / "size_plots.py"), str(run)], cwd=tmp_path, check=True
    )
    assert (run / "size_sweeps.pdf").read_bytes().startswith(b"%PDF")


def test_drive_interval_matches_a_point_control_without_a_midpoint_estimate(tmp_path):
    out = Results(tmp_path)
    case = size_sweeps.plan("smoke", ["spin_central-4"])[0]
    fields = dict(**case.fields, experiment="monitoring", probe="gradient", time=1, epsilon=0.05)
    out.row(
        "size_curves",
        **fields,
        protocol="monitor_on",
        method="first_click_interval",
        target_lower=0.93,
        target_upper=0.95,
        loss_lower=0.05,
        loss_upper=0.07,
    )
    with pytest.raises(ValueError, match="Unmatched control"):
        record_effects(out, case)
    out.row(
        "size_curves",
        **fields,
        protocol="monitor_off",
        method="unitary_vector_exponential",
        target_population=0.9,
        loss=0.1,
    )
    record_effects(out, case)
    (row,) = out.rows["size_effects"]
    assert "target_gain" not in row and "loss_ratio" not in row
    assert row["target_gain_lower"] == pytest.approx(0.03)
    assert row["target_gain_upper"] == pytest.approx(0.05)
    assert row["loss_ratio_lower"] == pytest.approx(0.5)
    assert row["loss_ratio_upper"] == pytest.approx(0.7)
