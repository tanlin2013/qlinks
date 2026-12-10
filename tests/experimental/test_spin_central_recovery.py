import numpy as np
import pytest
from scipy import sparse

from experimental.jobs.cage_protection import spin_deformation_central_recovery as recovery
from experimental.jobs.cage_protection.results import Results
from experimental.jobs.cage_protection.spin_deformation_central import build_ring
from experimental.jobs.cage_protection.spin_deformation_solver import curve
from experimental.jobs.cage_protection.spin_dynamics import build_sector


@pytest.mark.integration
def test_base_three_jumps_and_sampled_recovery_against_full_density(tmp_path):
    ring = build_ring(4)
    native = build_sector(4, 2, "periodic")
    for j, k in zip(recovery.full_jumps(ring), native.preparation, strict=True):
        assert sparse.linalg.norm(j - k) < 1e-12
    source = ring.probes["potential"] @ native.target
    source /= np.linalg.norm(source)
    exact = curve(
        native, native.hamiltonian, native.preparation, source, recovery.TIMES, method="exact"
    )
    out = Results(tmp_path)
    recovery.record(out, ring)
    sampled = out.rows["spin_central_recovery"]
    assert len(sampled) == len(exact)
    for row, reference in zip(sampled, exact, strict=True):
        assert row["status"] == "complete" and row["n_trajectories"] == 32
        for key in ("weight", "zero_count", "d_weight_dt"):
            assert abs(row[key] - reference[key]) <= row[key + "_bound95"] + 1e-9
    assert sampled[0]["zero_count"] == pytest.approx(2.0)


def test_dense_output_budget_exhaustion_records_a_resource_limit(monkeypatch, tmp_path):
    ring = build_ring(4)
    budget = recovery._budget(ring.length, len(ring.target))
    monkeypatch.setattr(recovery, "_budget", lambda *args: dict(budget, max_history_steps=1))
    out = Results(tmp_path)
    recovery.record(out, ring)
    (row,) = out.rows["spin_central_recovery"]
    assert row["status"] == "resource_limit"
    assert "dense-output history" in row["reason"]


def test_ring_memory_limit_identifies_both_omitted_calculations(monkeypatch, tmp_path):
    from experimental.jobs.cage_protection import spin_deformation_central as central

    monkeypatch.setattr(central, "available_bytes", lambda: 1)
    out = Results(tmp_path)
    central.record(out, 12, recovery=True)
    assert out.rows["spin_central_bounds"][0]["status"] == "resource_limit"
    assert out.rows["spin_central_recovery"][0]["status"] == "resource_limit"
    assert {row["case"] for row in out.rows["spin_case_status"]} == {
        "large_central",
        "central_defect_recovery",
    }
