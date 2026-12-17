"""Tests for all-row kinetic restrictions and channel diagnostics on strips."""

import numpy as np
import pytest

from experimental.jobs.cage_protection.results import Results
from experimental.jobs.cage_protection.strip_rank import Transfer, shell_rank
from experimental.jobs.cage_protection.strips import complete_scan, run, square_trial


def test_peeling_retains_off_shell_output_rows_and_counts_forced_columns_once():
    # Row 6 forces column 0. The second row of column 0 forces column 1
    # and the two identical surviving columns have one antisymmetric mode.
    targets = np.array([[6, 5], [5, 4], [4, 3], [4, 3]], dtype=np.int32)
    witnesses = []
    report = shell_rank(targets, 7, witnesses)
    assert report["forced_per_round"] == [1, 1]
    assert report["rank"] == 3 and report["nullity"] == 1
    assert witnesses == [{2: -1, 3: 1}]
    # Two singleton rows, one forced column.
    assert shell_rank(targets[:1], 7)["forced_per_round"] == [1]


def test_shell_rank_uses_rationals_not_parity():
    # This odd cycle has determinant two and no rational kernel.
    report = shell_rank(np.array([[0, 1], [1, 2], [0, 2]], dtype=np.int32), 3)
    assert report["core_rank"] == 3 and report["nullity"] == 0


def test_transfer_preflight_counts_without_materializing_large_sectors():
    assert Transfer("honeycomb", 12).size == 2_139_856
    assert Transfer("square", 8).size == 17_412
    with pytest.raises(ValueError, match="4N"):
        Transfer("square", 6)


@pytest.mark.integration
def test_smoke_matches_native_winding_and_exposes_rank_one_channel(tmp_path):
    out = Results(tmp_path)
    run(out, "smoke")
    table = {(r["model"], r["shell"]): r for r in out.rows["rank_log"]}
    assert table["square", 4]["shell_size"] == 80
    assert table["square", 4]["nullity"] == 9
    assert {z: r["nullity"] for (g, z), r in table.items() if g == "honeycomb"} == {
        3: 1,
        4: 4,
        6: 1,
        8: 0,
    }
    (channel,) = out.rows["kl_channels"]
    assert channel["tp_residual"] < 1e-10
    assert channel["environment_trace_distance"] == pytest.approx(1)
    assert channel["bell_overlap_upper"] == 0.5
    counts = out.arrays["kl_codes"]["square_strip_4_active_counts"]
    np.testing.assert_array_equal((counts != 0).sum(axis=1), 1)
    assert any(r.get("kl_status") == "inapplicable_empty_kernel" for r in out.rows["kl_scaling"])


@pytest.mark.integration
def test_eight_column_seam_exposes_horizontal_leakage(tmp_path):
    # Two motifs are the smallest trial where the long pair need not close.
    out = Results(tmp_path)
    square_trial(out, 8)
    vertical, horizontal = out.rows["kl_scaling"]
    assert vertical["link_table_rank"] == 4
    assert vertical["kinetic_residual_sq"] == [0] * 4
    assert horizontal["kinetic_residual_sq"] == [1] * 4


@pytest.mark.integration
@pytest.mark.scientific
def test_alternative_honeycomb_winding_has_a_distinct_dark_qubit(tmp_path):
    """The 8x4 (1,1) cut is the first longer strip with a distinct Wy.

    Check all rows at Z=6, exact paired darkness and TP on the two words.
    This sector has only 1,288 coverings and does not test the fixed winding.
    """
    out = Results(tmp_path)
    complete_scan(out, "honeycomb", 8, alternative=True)
    (kernel,) = (r for r in out.rows["kl_scaling"] if r["nullity"])
    assert kernel["winding"] == (-2, -6)
    assert kernel["shell"] == 6 and kernel["common_darkness"]
    assert kernel["nullity"] == kernel["logical_dimension"] == 2
    assert out.rows["kl_channels"][0]["tp_residual"] < 1e-10
