"""End-to-end contracts for portable protection evidence and small monitored strips."""

import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

from experimental.jobs.cage_protection.metrics import record_channel, record_kl
from experimental.jobs.cage_protection.results import Results
from experimental.jobs.cage_protection.strip_dynamics import (
    density_loss,
    loss_interval,
    sample_loss,
    stripe,
)
from experimental.jobs.run_cage_protection import execute


def test_reset_channels_retain_complex_logical_coherence_and_all_pairs(tmp_path):
    # E_0 = |0><0|, E_1 = i |0><1|, so the environment gets the entire qubit.
    out = Results(tmp_path)
    images = np.array([[[1, 0]], [[0, 1j]]])
    gram = np.einsum("axi,bxj->abij", images.conj(), images)
    labels = dict(model="test", case="reset", length=1)
    assert record_channel(out, gram, **labels) == pytest.approx(1)
    env = out.arrays["kl_codes"]["environment_0000"]
    assert env[0, 1, 0, 1] == -1j
    assert out.rows["kl_channels"][0]["diamond_lower"] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="trace-preserving"):
        record_channel(out, 2 * gram, **labels)
    assert record_kl(out, gram, ["a", "b"], **labels) == pytest.approx(1)
    out.save()
    out.save()
    with (tmp_path / "kl_pairs.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    assert [(r["left"], r["right"]) for r in pairs] == [
        ("a", "a"),
        ("a", "b"),
        ("b", "a"),
        ("b", "b"),
    ]
    assert [float(r["spectral"]) for r in pairs] == [0.5, 1, 1, 0.5]


@pytest.mark.integration
def test_stripe_loss_includes_histories_with_clicks():
    small = stripe(4)
    for kappa in (0, 64):
        lower, upper, p_click = loss_interval(small, kappa)
        exact = density_loss(small, kappa)
        assert lower - 1e-12 <= exact <= upper + 1e-12
        if kappa:
            assert p_click > 0 and lower < exact < upper
        else:
            assert p_click < 1e-10
            np.testing.assert_allclose(sample_loss(small, 0, 2, 42), exact, atol=1e-12)


@pytest.mark.integration
def test_alternative_honeycomb_strip_preserves_both_dark_columns():
    # The 1,288-dimensional sector has two columns coupled to the drive.
    small = stripe(8, "honeycomb")
    assert small.target.shape == (1288, 2) and len(small.active) == 2
    assert small.exteriors == 7 and len(small.patch) == 12
    np.testing.assert_allclose(small.q @ small.target, 0, atol=1e-12)
    assert 0 < loss_interval(small, 64)[1] < loss_interval(small, 0)[0]
    with pytest.raises(ValueError, match="restricted"):
        density_loss(small, 64)


@pytest.mark.integration
def test_real_launcher_mounts_the_same_source_and_names_the_archive(tmp_path):
    root = Path(__file__).resolve().parents[2]
    cmd = [
        str(root / "scripts/docker/docker_run_evidence_job.sh"),
        "cage_protection",
        "--profile",
        "server",
    ]
    env = dict(
        os.environ,
        QLINKS_DOCKER_DRY_RUN="1",
        QLINKS_DATA_DIR=str(tmp_path / "data"),
        QLINKS_OUTPUT_DIR=str(tmp_path / "out"),
        QLINKS_EVIDENCE_TIMESTAMP="20261207T010000Z",
        QLINKS_EVIDENCE_RUN_ID="check",
    )
    result = subprocess.run(cmd, env=env, check=True, text=True, capture_output=True)
    assert (
        "run_cage_protection.py --run-id check_20261207T010000Z --profile server" in result.stdout
    )
    assert "QLINKS_SOURCE_COMMIT=" in result.stdout
    assert str(tmp_path / "data/evidence_jobs/check_20261207T010000Z.tar.gz") in result.stdout
    assert "no container was started" in result.stdout
    # Feed the launcher's actual in-container argv to the CLI on a tiny job.
    args = shlex.split(result.stdout.splitlines()[1])
    argv = args[args.index("python") + 1 :]
    argv[argv.index("server")] = "smoke"
    subprocess.run(
        [sys.executable, *argv, "--only", "strips", "--data-dir", str(tmp_path / "dry")],
        cwd=root,
        check=True,
    )
    assert (tmp_path / "dry.tar.gz").exists()


def test_retry_launcher_maps_source_and_leaves_destination_fresh(tmp_path):
    root = Path(__file__).resolve().parents[2]
    data = tmp_path / "data"
    source, destination = data / "original", data / "retry"
    source.mkdir(parents=True)
    (source / "manifest.json").write_text("{}")
    result = subprocess.run(
        [
            str(root / "scripts/docker/docker_run_evidence_job.sh"),
            "cage_protection",
            "--source-data-dir",
            str(source),
            "--data-dir",
            str(destination),
        ],
        cwd=root,
        env=dict(
            os.environ,
            QLINKS_DATA_DIR=str(data),
            QLINKS_OUTPUT_DIR=str(tmp_path / "output"),
            QLINKS_DOCKER_DRY_RUN="1",
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    argv = shlex.split(result.stdout.splitlines()[1])
    assert (
        argv[argv.index("--source-data-dir") + 1] == "/workspace/qlinks/experimental/data/original"
    )
    assert argv[argv.index("--data-dir") + 1] == "/workspace/qlinks/experimental/data/retry"
    assert not destination.exists()


def test_retry_reports_missing_manifest_on_the_active_data_mount(tmp_path):
    root = Path(__file__).resolve().parents[2]
    data = tmp_path / "other-checkout" / "experimental" / "data"
    result = subprocess.run(
        [
            str(root / "scripts/docker/docker_run_evidence_job.sh"),
            "cage_protection",
            "--source-data-dir=experimental/data/evidence_jobs/missing",
        ],
        cwd=root,
        env=dict(os.environ, QLINKS_DATA_DIR=str(data), QLINKS_DOCKER_DRY_RUN="1"),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert str(data / "evidence_jobs/missing/manifest.json") in result.stderr
    assert "QLINKS_DATA_DIR" in result.stderr
    assert "docker run" not in result.stdout
    assert not data.exists()


@pytest.mark.integration
def test_portable_archive_and_no_overwrite(tmp_path):
    path = tmp_path / "small"
    execute(path, "smoke", ("strips",))
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["status"] == "complete" and "spin_kl" in manifest["omitted"]
    assert {"kl_pairs.csv", "kl_channels.csv", "kl_scaling.csv", "kl_codes.npz"} <= set(
        manifest["files"]
    )
    with tarfile.open(tmp_path / "small.tar.gz") as archive:
        for name, digest in manifest["files"].items():
            data = archive.extractfile(f"small/{name}").read()
            assert digest == hashlib.sha256(data).hexdigest()
    with pytest.raises(FileExistsError):
        execute(path, "smoke", ("strips",))
