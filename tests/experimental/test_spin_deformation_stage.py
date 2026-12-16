"""Contracts for the opt-in spin study and its central-sector extension."""

import csv
import json

import numpy as np
import pytest
from scipy import sparse

from experimental.jobs.cage_protection.results import Results
from experimental.jobs.cage_protection.spin_deformation_central import (
    build_ring,
    certify,
    first_click_bounds,
)
from experimental.jobs.cage_protection.spin_dynamics import build_sector
from experimental.jobs.run_cage_protection import DEFAULT_STAGES, STAGES


def test_new_stage_is_opt_in_and_saves_separate_witness_files(tmp_path):
    assert len(DEFAULT_STAGES) == 8
    assert set(STAGES) - set(DEFAULT_STAGES) == {"spin_preparation_deformation", "size_sweeps"}
    earlier = Results(tmp_path)
    earlier.witness("shared", [1])
    later = earlier.next_stage()
    later.witness("shared", [2], group="spin_witnesses")
    later.documents["spin_deformations"] = {"arms": []}
    later.save()
    np.testing.assert_array_equal(np.load(tmp_path / "witnesses.npz")["shared"], [1])
    np.testing.assert_array_equal(np.load(tmp_path / "spin_witnesses.npz")["shared"], [2])
    assert json.loads((tmp_path / "spin_deformations.json").read_text()) == {"arms": []}
    assert not earlier.documents and "spin_witnesses" not in earlier.arrays


@pytest.mark.integration
@pytest.mark.parametrize("length", [4, 6])
def test_central_certificate_and_probes_use_the_full_native_ring(length):
    ring = build_ring(length)
    native = build_sector(length, length // 2, "periodic")
    np.testing.assert_array_equal(ring.configs, native.configs)
    assert abs(np.vdot(ring.target, native.target)) == pytest.approx(1)
    assert sparse.linalg.norm(ring.h - native.hamiltonian) < 1e-12
    assert sparse.linalg.norm(ring.count - sum(native.monitors)) < 1e-12
    assert sparse.linalg.norm(ring.probes["kinetic"] - native.gradient) < 1e-12
    ids, parent, dimension = certify(ring)
    assert dimension == len(native.target)
    assert len(ids) == len(parent) == np.sum((native.configs == 0).any(axis=1))
    for op in ring.probes.values():
        assert np.linalg.norm(op @ native.target) ** 2 == pytest.approx(length / (2 * (length - 1)))


@pytest.mark.integration
@pytest.mark.parametrize("probe", ["kinetic", "potential"])
def test_joint_monitor_bounds_enclose_exact_unconditional_density(probe):
    from experimental.jobs.cage_protection.spin_deformation_solver import curve

    ring = build_ring(4)
    native = build_sector(4, 2, "periodic")
    times = [0.0, 0.5, 1.0]
    exact = curve(
        native,
        ring.h + 0.05 * ring.probes[probe],
        [np.sqrt(8) * q for q in native.monitors],
        native.target,
        times,
        method="exact",
    )
    for bound, row in zip(first_click_bounds(ring, probe, 0.05, 8, times), exact, strict=True):
        assert bound["loss_lower"] - 1e-12 <= 1 - row["weight"] <= bound["loss_upper"] + 1e-12


@pytest.mark.integration
@pytest.mark.scientific
def test_smoke_spin_stage_archives_all_requested_tables_and_figures(tmp_path):
    """The four-site ring has both error sources and the bare-pump trap.

    Run the complete smoke protocol through the normal dispatcher, including
    the independent open-chain comparison, and verify the exported figures.
    """
    from experimental.jobs.run_cage_protection import execute

    work = tmp_path / "spin"
    manifest = execute(work, "smoke", ("spin_preparation_deformation",))
    assert manifest["status"] == "complete"
    names = ("spin_preparation_deformation", "spin_shell_recovery", "spin_shell_monitoring")
    for name in names:
        with (work / f"{name}.csv").open() as stream:
            assert next(csv.DictReader(stream))["length"] == "4"
        assert (work / f"{name}.pdf").read_bytes().startswith(b"%PDF")
        assert (work / f"{name}.png").read_bytes().startswith(b"\x89PNG")
    assert {
        "spin_deformations.json",
        "spin_witnesses.npz",
        "spin_tower_certificates.csv",
        "spin_control_checks.csv",
        "spin_deformation_plots.py",
    } <= manifest["files"].keys()
