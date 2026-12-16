"""Finite-time return bounds and spectator checks for the selected strip target."""

import numpy as np
import pytest
from scipy import sparse

from experimental.jobs.cage_protection.results import Results
from experimental.jobs.cage_protection.scaling import dimer
from experimental.jobs.cage_protection.scaling.common import Case
from experimental.jobs.cage_protection.strip_dynamics import Stripe


def test_sparse_pulse_bounds_include_repeated_recycling_and_inactive_columns():
    # A pi pulse converts word 0 into the bright state. Each jump returns half
    # the bright population to the dark state and recycles the other half.
    bright = np.array([1, 1, 0]) / np.sqrt(2)
    target = np.array([[1, 0], [-1, 0], [0, np.sqrt(2)]]) / np.sqrt(2)
    jump = sparse.csr_array(np.outer([0, -1, 0], bright))
    system = Stripe(
        4,
        sparse.csr_array((3, 3)),
        jump.T @ jump,
        target,
        np.array([0.5, -0.5, 0]),
        (0,),
        (0,),
        (1,),
        1,
        "fixture",
    )
    times = np.array([0.0, 0.1, 0.4, 1.3])
    rows, amplitudes, survival, integrated = dimer.pulse_bounds(system, jump, 0, times)
    for i, (lo, hi, click) in enumerate(rows):
        t = times[i]
        exact = 1 - np.exp(-t / 2) / 2
        assert lo - 1e-12 <= exact <= hi + 1e-12
        assert click == pytest.approx((1 - np.exp(-t)) / 2, abs=1e-12)
        np.testing.assert_allclose(survival[i], np.diag([np.exp(-t), 1]), atol=1e-12)
        np.testing.assert_allclose(amplitudes[i], np.diag([0, 1]), atol=1e-12)
        np.testing.assert_allclose(integrated[i, :, 1], 0, atol=1e-12)
    assert rows[-1][0] > rows[0][0]
    assert rows[-1][1] < rows[0][0] + rows[-1][2]


@pytest.mark.integration
def test_square_strip_retains_a_recycling_trap_and_bounds_full_sector_curves(tmp_path):
    out = Results(tmp_path)
    dimer.run(out, Case("square", 4, "smoke"), 4)
    (rule,) = out.rows["size_rules"]
    assert rule["faces"] == (8, 10)
    assert rule["exteriors"] == 7
    assert rule["darkness"] < 1e-10
    assert rule["direct_inflow"] ** 2 == pytest.approx(0.5)
    assert rule["monitor_response"] == pytest.approx(0.5)
    assert rule["rule_signature"] == dimer.square_rule(8)["rule_signature"]
    (trap,) = out.rows["size_obstructions"]
    assert trap["invariant_obstruction_dimension"] == 107
    assert trap["old_h_invariant_kernel_dimension"] == 35
    assert trap["trapped_jump_rate"] > 0.9
    assert trap["trapped_population_max"] < 1e-10
    assert trap["trapped_input"] in out.arrays["witnesses"]
    rows = [r for r in out.rows["size_curves"] if r["experiment"] in ("monitoring", "recovery")]
    exact = {
        (r["protocol"], r["time"]): r["target_population"]
        for r in rows
        if r["method"] == "exact_density"
    }
    bounded = {(r["protocol"], r["time"]): r for r in rows if r["method"] == "first_click_bound"}
    assert len(exact) == 20
    assert bounded.keys() == exact.keys()
    for key, weight in exact.items():
        assert (
            bounded[key]["target_lower"] - 1e-10 <= weight <= bounded[key]["target_upper"] + 1e-10
        )
    assert bounded["pump_on", 1]["target_lower"] > exact["pump_off", 1]
    assert bounded["monitor_on", 1]["loss_upper"] < 1 - exact["monitor_off", 1]
