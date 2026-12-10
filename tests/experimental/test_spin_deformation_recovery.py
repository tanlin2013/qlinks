"""Finite-grid first passage and many-body preparation and recovery controls."""

import numpy as np
import pytest

from experimental.jobs.cage_protection.results import Results
from experimental.jobs.cage_protection.spin_deformation_recovery import Case, cases, crossings, run


def test_first_observed_crossing_and_right_censoring():
    times = [0, 2, 5, 10]
    crossed = crossings([0, 0.98, 0.99, 0.999], times)
    assert crossed["first_crossing_time"] == 5
    assert not crossed["right_censored"]
    censored = crossings([0, 0.91, 0.96, 0.989], times)
    assert censored["first_crossing_time"] is None
    assert censored["censor_time"] == 10


def test_run_grid_distinguishes_filling_and_boundary():
    prep, probes = cases("server")
    assert Case(14, 1, "periodic", "baseline") in prep
    assert Case(12, 1, "periodic", "baseline") in probes
    assert Case(8, 4, "periodic", "extra_plus") in prep
    assert Case(6, 3, "open", "incompatible") in prep
    assert Case(6, 3, "open", "inhom_plus") in probes
    smoke_prep, smoke_probes = cases("smoke")
    assert smoke_prep.issubset(prep)
    assert smoke_probes.issubset(probes)
    assert all(c.length == 4 for c in smoke_prep | smoke_probes)


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    # The 4-site exact curves contain both nontrivial local probe images and
    # the analytic four-ring spectator. Cache the native calculation across tests.
    out = Results(tmp_path_factory.mktemp("recovery"))
    failures = run(out, "smoke")
    assert not failures, failures
    return out


@pytest.mark.integration
def test_pulse_and_source_inputs_and_trace_preserving_controls(evidence):
    rows = evidence.rows["spin_shell_recovery"]
    for probe in ("gradient", "shell_defect"):
        projected = [r for r in rows if r["probe"] == probe and r["arm"] == "baseline"]
        for protocol in ("off", "joint_monitors"):
            for kind in ("normalized_image", "finite_pulse"):
                trace = [r for r in projected if r["protocol"] == protocol and r["initial"] == kind]
                assert abs(trace[-1]["target_weight"] - trace[0]["target_weight"]) < 1e-10
                assert trace[-1]["right_censored"]
                if kind == "normalized_image":
                    assert abs(trace[0]["weight"]) < 1e-12
                    expected_zeros = 0 if probe == "gradient" else 2
                    assert trace[0]["mean_zero_count"] == pytest.approx(expected_zeros)
                else:
                    assert 0 < trace[0]["target_weight"] < 1
        for protocol in ("kinetic", "potential", "full"):
            trace = [
                r
                for r in projected
                if r["protocol"] == protocol and r["initial"] == "normalized_image"
            ]
            assert min(np.diff([r["weight"] for r in trace])) >= -1e-10
            assert trace[-1]["regained_fraction"] == pytest.approx(trace[-1]["weight"])


@pytest.mark.integration
def test_single_jump_calibration_distinguishes_returning_bright_output(evidence):
    rows = evidence.rows["spin_shell_recovery"]
    at_one = {
        (r["probe"], r["protocol"]): r["weight"]
        for r in rows
        if r["arm"] == "h_off" and r["time"] == 1
    }
    p = 1 / 3
    for probe in ("gradient", "shell_defect"):
        assert at_one[probe, "matched_reset"] == pytest.approx(2 * p * (1 - np.exp(-1)))
    assert at_one["shell_defect", "product_reset"] == pytest.approx(p * (1 - np.exp(-1)))
    assert at_one["gradient", "product_reset"] == pytest.approx(2 * p * (1 - np.exp(-0.5)))


@pytest.mark.integration
def test_preparation_envelope_spectator_and_fixed_inputs(evidence):
    rows = evidence.rows["spin_preparation_deformation"]
    baseline = [r for r in rows if r["boundary"] == "periodic" and r["arm"] == "baseline"]
    full = [r for r in baseline if r["protocol"] == "full" and r["time"] == 20]
    weights = {r["initial"]: r["weight"] for r in full}
    assert weights["spectator"] == pytest.approx(0.99889, abs=5e-6)
    assert weights["worst_case"] <= weights["sampled_minimum"] + 1e-10
    assert weights["sampled_minimum"] == min(
        weights[k] for k in ("binary_product", "zero_product", "seeded", "spectator")
    )
    bare = [r for r in baseline if r["protocol"] == "bare" and r["initial"] == "spectator"]
    assert abs(bare[-1]["weight"]) < 1e-10
    assert bare[-1]["censor_time"] == 20
    assert len(evidence.meta["spin_curves_4_2_periodic"]["words"]["binary_product"]) == 4
    assert all(row["status"] == "complete" for row in evidence.rows["spin_case_status"])
