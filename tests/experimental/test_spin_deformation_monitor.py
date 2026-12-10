"""Physical and calibration contracts for the continuing-drive sweep."""

from types import SimpleNamespace

import numpy as np
import pytest

from experimental.jobs.cage_protection.results import Results
from experimental.jobs.cage_protection.spin_deformation_monitor import (
    cases,
    measurement_modes,
    monitored_case,
    shell_calibration,
)


@pytest.mark.parametrize("boundary,plateau", [("open", 8 / 3), ("periodic", 2.0)])
def test_gradient_transient_uses_the_driven_edge(boundary, plateau):
    bonds = ((0, 1), (1, 2), (2, 3)) + (((3, 0),) if boundary == "periodic" else ())
    sector = SimpleNamespace(length=4, n=2, boundary=boundary, bonds=bonds)
    value, profile, clock = measurement_modes(sector, bonds[0], "gradient", "joint", [0, 100], 8)
    assert value == pytest.approx(plateau)
    np.testing.assert_allclose(profile, [0, plateau], atol=1e-10)
    assert clock[0] == 0
    assert clock[1] == pytest.approx(
        800 * np.sin(np.pi / (4 if boundary == "periodic" else 8)) ** 2
    )


def test_exact_two_zero_calibration_has_unitary_limit_and_weak_monitoring_slope():
    tau = np.linspace(0, 1, 8)
    drive = 0.05
    u = 2 / 3
    population, derivative, zeros = shell_calibration(4, 2, drive, 0, tau)
    amplitude = 1 - u + u * np.cos(drive * tau)
    np.testing.assert_allclose(population, amplitude**2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        derivative, -2 * drive * amplitude * u * np.sin(drive * tau), atol=1e-12
    )
    np.testing.assert_allclose(zeros, 2 * u * np.sin(drive * tau) ** 2, atol=1e-12)
    epsilon = 1e-4
    _, derivative, _ = shell_calibration(4, 2, epsilon, 16, tau)
    np.testing.assert_allclose(
        -16 * derivative / epsilon**2, 2 * u * (-np.expm1(-16 * tau)), atol=5e-8
    )


def test_grid_keeps_near_polarized_probes_at_the_larger_lengths():
    selected = cases("server")
    assert all((length, 1, "periodic", "baseline") in selected for length in (8, 10, 12, 14))
    assert (6, 3, "open", "inhom_plus") in selected


@pytest.mark.integration
def test_four_ring_kernel_reproduces_the_generator_and_source_calibrations(tmp_path):
    from experimental.jobs.cage_protection.spin_deformation_model import build_arm, build_sector

    sector = build_sector(4, 2, "periodic")
    out = Results(tmp_path)
    probes = {"gradient": sector.probes["kinetic"], "shell_defect": sector.probes["potential"]}
    monitored_case(out, sector, build_arm(sector, "h_off").hamiltonian, probes, "h_off")
    rows = out.rows["spin_shell_monitoring"]
    final = {
        (r["probe"], r["schedule"], r["kappa"]): r
        for r in rows
        if r["epsilon"] == 0.05 and r["time"] == 1
    }
    invisible = final["gradient", "shell", 64]
    assert invisible["loss"] == pytest.approx(invisible["matched_unmonitored_loss"], abs=1e-12)
    assert invisible["plateau_status"] == "no_initial_measurement_activity"
    shell = final["shell_defect", "shell", 64]
    assert shell["zero_count"] == pytest.approx(shell["exact_zero_count"], abs=1e-12)
    assert shell["scaled_slope"] == pytest.approx(shell["analytic_scaled_slope"], rel=0.001)
    assert shell["window_sample_count"] >= 3 and shell["window_scaled_slope_ci95"] == 0
    assert shell["epsilon_halving_scaled_slope_difference"] is not None
    assert all(
        r["scaled_slope"] == pytest.approx(0, abs=1e-10)
        for r in rows
        if r["time"] == 0 and r["kappa"] > 0
    )


def test_monitor_failure_is_visible_and_keeps_reason_in_manifest_fields(
    tmp_path, monkeypatch, capsys
):
    from experimental.jobs.cage_protection import spin_deformation_model, spin_deformation_monitor

    def fail_build(*args):
        raise ArithmeticError("synthetic target residual")

    monkeypatch.setattr(spin_deformation_monitor, "cases", lambda _: [(6, 3, "open", "baseline")])
    monkeypatch.setattr(spin_deformation_model, "build_sector", fail_build)
    out = Results(tmp_path)
    failures = spin_deformation_monitor.run(out, "smoke")
    (row,) = out.rows["spin_case_status"]
    assert row["status"] == "failed" and row["reason"] == failures[0]["reason"]
    output = capsys.readouterr().out
    assert "failed (ArithmeticError: synthetic target residual)" in output
    assert "baseline" in output and "open" in output


@pytest.mark.parametrize(
    "error,status",
    [
        (ArithmeticError("no-click refinement discrepancy"), "failed"),
        (MemoryError("trajectory allocation"), "resource_limit"),
    ],
)
def test_failed_monitor_point_reports_drive_and_keeps_only_complete_groups(
    tmp_path, monkeypatch, capsys, error, status
):
    from experimental.jobs.cage_protection import spin_deformation_monitor as monitor

    original = monitor.curve
    calls = 0

    def fail_second_monitored_epsilon(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise error
        return original(*args, **kwargs)

    monkeypatch.setattr(monitor, "cases", lambda _: [(4, 2, "periodic", "h_off")])
    monkeypatch.setattr(monitor, "curve", fail_second_monitored_epsilon)
    out = Results(tmp_path)
    (failure,) = monitor.run(out, "smoke")
    (stored,) = out.rows["spin_case_status"]
    point = dict(
        length=4,
        n=2,
        boundary="periodic",
        arm="h_off",
        probe="gradient",
        schedule="kinetic",
        kappa=8,
        epsilon=0.05,
        operation="finite_drive",
    )
    output = capsys.readouterr().out
    for key, value in point.items():
        assert stored[key] == failure[key] == value
        assert f"{key!r}: {value!r}" in output
    assert stored["status"] == status
    assert stored["reason"] == stored["error"] == f"{type(error).__name__}: {error}"
    assert stored["reason"] in output
    assert len(out.rows["spin_shell_monitoring"]) == 22
    assert {row["schedule"] for row in out.rows["spin_shell_monitoring"]} == {"none"}
    assert not out.rows.get("spin_control_checks")
