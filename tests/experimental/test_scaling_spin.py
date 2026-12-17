"""Finite-time ring comparisons, full-sector controls and loss bounds."""

from dataclasses import replace

import numpy as np
import pytest

from experimental.jobs.cage_protection.results import Results, encode
from experimental.jobs.cage_protection.scaling import spin
from experimental.jobs.cage_protection.scaling.common import Case
from experimental.jobs.cage_protection.scaling.spin_rules import record_rules
from experimental.jobs.cage_protection.spin_deformation_model import build_sector

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def sweep(tmp_path_factory):
    out = Results(tmp_path_factory.mktemp("spin_sweep"))
    for sequence in ("spin_n1", "spin_central"):
        spin.run(out, Case(sequence, 4, "smoke"))
    return out.rows


def test_bare_spectator_trap_and_all_input_guarantee(sweep):
    end = {
        (r["probe"], r["protocol"]): r
        for r in sweep["size_curves"]
        if r["sequence"] == "spin_central" and r["experiment"] == "preparation" and r["time"] == 20
    }
    trap = end["spectator", "bare"]
    assert abs(trap["target_population"]) < 1e-10
    assert trap["right_censored"] and trap["censor_time"] == 20
    assert end["spectator", "full"]["target_population"] == pytest.approx(0.99889, abs=5e-6)
    worst = end["worst_case", "full"]
    assert worst["input_scope"] == "all_states"
    assert worst["first_crossing_time"] == 14
    selected = end["binary_product", "full"]
    assert selected["input_scope"] == "selected"
    assert selected["target_population"] > worst["target_population"]


def test_local_action_rejects_a_jump_on_the_wrong_bond(tmp_path):
    # A translated jump is still dark and has the correct norm and inflow.
    # Its matrix elements act on a different exterior.
    sector = build_sector(4, 2, "periodic")
    wrong = replace(sector, preparation=(sector.pumps[2], *sector.preparation[1:]))
    with pytest.raises(ArithmeticError, match="exterior"):
        record_rules(Results(tmp_path), Case("spin_central", 4, "smoke"), wrong)


def test_unchanged_rules_have_filling_dependent_inflow_and_matched_controls(sweep):
    rules = {(r["sequence"], r["rule_id"]): r for r in sweep["size_rules"]}
    for sequence, n in (("spin_n1", 1), ("spin_central", 2)):
        pump = rules[sequence, "bond_pump"]
        assert pump["translated_checks"] == 4
        assert pump["support"][-1] == (3, 0)
        assert pump["direct_inflow"] ** 2 == pytest.approx(n * (4 - n) / 6)
        assert encode(pump["rule_signature"]) == encode(
            rules["spin_n1", "bond_pump"]["rule_signature"]
        )
        assert rules[sequence, "zero_site"]["activity_gradient"] == [0] * 4
        np.testing.assert_allclose(rules[sequence, "bright"]["activity_shell_defect"], 0)
        recovery = {
            (r["probe"], r["protocol"]): r
            for r in sweep["size_curves"]
            if r["sequence"] == sequence and r["experiment"] == "recovery" and r["time"] == 1
        }
        for probe in ("gradient", "shell_defect"):
            assert abs(recovery[probe, "pump_off"]["target_population"]) < 1e-10
            assert recovery[probe, "pump_on"]["target_population"] > 0.1


def test_first_click_bounds_enclose_exact_curves_without_fabricating_points(
    sweep, tmp_path, monkeypatch
):
    # Exercise the large-ring path on a full four-site reference.
    monkeypatch.setattr(spin, "MAX_RELAXATION_LENGTH", 2)
    out = Results(tmp_path)
    spin.run(out, Case("spin_central", 4, "server"))
    exact = {
        (r["probe"], r["protocol"], r["time"]): r["loss"]
        for r in sweep["size_curves"]
        if r["sequence"] == "spin_central" and r["experiment"] == "monitoring"
    }
    assert {r["experiment"] for r in out.rows["size_curves"]} == {"monitoring"}
    assert len(out.rows["size_curves"]) == len(exact) == 44
    for row in out.rows["size_curves"]:
        loss = exact[row["probe"], row["protocol"], row["time"]]
        assert row["loss_lower"] - 1e-10 <= loss <= row["loss_upper"] + 1e-10
        if row["protocol"] == "monitor_on":
            assert row["loss"] is None and row["target_population"] is None
            assert row["rate_per_check"] == 8
        else:
            assert row["matched_unmonitored_loss"] == pytest.approx(loss, abs=1e-10)


def test_one_excitation_uses_the_same_time_grid_and_drive_for_every_control(sweep):
    groups = {}
    for row in sweep["size_curves"]:
        if row["sequence"] != "spin_n1":
            continue
        assert row["n"] == 1
        groups.setdefault((row["experiment"], row["probe"], row["protocol"]), []).append(row)
    for probe in ("gradient", "shell_defect"):
        bare = groups["monitoring", probe, "monitor_off"]
        monitored = groups["monitoring", probe, "monitor_on"]
        assert [r["time"] for r in bare] == [j / 10 for j in range(11)]
        for a, b in zip(bare, monitored, strict=True):
            assert a["time"] == b["time"]
            assert a["epsilon"] == b["epsilon"] == 0.05
            assert a["loss"] == b["matched_unmonitored_loss"]
        for protocol in ("pump_off", "pump_on"):
            rows = groups["recovery", probe, protocol]
            assert [r["time"] for r in rows] == [j / 2 for j in range(41)]
    for protocol in ("off", "full"):
        rows = groups["preparation", "binary_product", protocol]
        assert [r["time"] for r in rows] == [j / 2 for j in range(41)]
