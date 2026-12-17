"""Unconditional observables and sampling for the spin deformation stage."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from experimental.jobs.cage_protection.spin_deformation_model import build_sector
from experimental.jobs.cage_protection.spin_deformation_solver import curve, worst_case


def _two_levels():
    # Lowering one occupied state to the target has a closed form at every time.
    y = np.array([1.0, 0.0])
    sector = SimpleNamespace(target=y, configs=np.array([[1, -1], [0, 0]]))
    jump = sparse.csr_array([[0.0, 1.0], [0.0, 0.0]])
    h = sparse.diags_array([0.3, 0.8], format="csr")
    return sector, h, (jump,), np.array([0.0, 1.0])


@pytest.mark.parametrize("method", ["exact", "trajectories"])
def test_unconditional_amplitude_damping_and_adjoint_minimum(method):
    sector, h, jumps, initial = _two_levels()
    times = np.array([0.0, 0.125, 0.4, 1.0])
    rows = curve(sector, h, jumps, initial, times, method=method, trajectories=32, check_step=True)
    expected = 1 - np.exp(-times)
    for row, weight in zip(rows, expected, strict=True):
        for name, value in (
            ("weight", weight),
            ("d_weight_dt", 1 - weight),
            ("zero_count", 2 * (1 - weight)),
        ):
            assert abs(row[name] - value) <= row[name + "_bound95"] + 1e-9
    # At the final time every forced-first-jump sample has fully decayed; the
    # stratum probability recovers the exact unconditional slope and population.
    assert rows[-1]["weight"] == pytest.approx(expected[-1], abs=1e-9)
    assert rows[-1]["d_weight_dt"] == pytest.approx(1 - expected[-1], abs=1e-9)
    assert rows[-1]["step_check_error"] < 1e-8
    assert worst_case(sector, h, jumps, times) == pytest.approx(expected, abs=1e-10)


def test_generator_slope_for_complex_hopping_and_unitary_control():
    sector, h, _, initial = _two_levels()
    h = sparse.csr_array([[0, 1j], [-1j, 0]])
    sector.target = np.array([1.0, 1.0]) / np.sqrt(2)
    result = curve(sector, h, [], initial, [0.0, 0.1, 0.2])
    assert result[0]["d_weight_dt"] == pytest.approx(1.0)
    assert result[-1]["weight"] == pytest.approx(0.5 * (1 + np.sin(0.4)))
    assert result[-1]["unitary_error"] < 1e-12


def test_stratification_resolves_a_rare_jump_and_preserves_a_dark_state():
    sector, h, jumps, _ = _two_levels()
    # A conventional sample would usually see no jumps at this admixture.
    psi = np.sqrt([1 - 1e-8, 1e-8])
    options = dict(method="trajectory", trajectories=8, seed=131)
    sampled = curve(sector, h, jumps, psi, [0.0, 0.5, 1.0], **options)
    fixed = curve(sector, h, jumps, psi, [0.0, 0.5, 1.0], **options)
    assert fixed == sampled
    last = sampled[-1]
    assert last["trajectory_jumps"] == 8
    assert 0 < 1 - last["no_jump_probability"] < 1e-8
    assert 1 - last["weight"] == pytest.approx(1e-8 * np.exp(-1), rel=1e-5)
    assert last["d_weight_dt"] == pytest.approx(1e-8 * np.exp(-1), rel=1e-5)
    dark = curve(sector, h, jumps, sector.target, [0.0, 10.0, 20.0], **options)
    assert dark[-1]["trajectory_jumps"] == 0
    assert dark[-1]["weight"] == pytest.approx(1.0, abs=1e-10)


def test_stiff_monitoring_resolves_interior_first_jump_states():
    # This 19-state ring has weak occupation of rapidly damped modes. The
    # unconditional norm can be accurate even when interior jump states drift.
    sector = build_sector(4, 2, "periodic")
    h = sector.hamiltonian + 0.05 * sector.probes["potential"]
    jumps = tuple(8 * q for q in sector.bond_monitors)
    times = np.linspace(0.0, 1.0, 51)
    rows = curve(
        sector, h, jumps, sector.target, times, method="trajectory", trajectories=4, seed=8
    )
    drift = -1j * h - 0.5 * sum(j.conj().T @ j for j in jumps)
    at_one = expm_multiply(drift, sector.target)
    endpoint = rows[-1]
    assert endpoint["no_jump_probability"] == pytest.approx(np.vdot(at_one, at_one).real, abs=1e-11)
    assert endpoint["step_check_error"] < 1e-9
    assert endpoint["first_path_same_event_count"]
    assert endpoint["first_path_refinement_error"] < 1e-8


def test_large_auto_stays_in_wavefunction_space_and_explicit_density_fails(monkeypatch):
    sector, _, _, _ = _two_levels()
    d = 257
    sector.target = np.zeros(d)
    sector.target[0] = 1
    sector.configs = np.ones((d, 2))
    h = sparse.dia_array((d, d))
    jumps = [sparse.diags_array(np.r_[0.0, np.ones(d - 1)])]
    import experimental.jobs.cage_protection.spin_deformation_solver as solver

    def forbidden(*args, **kwargs):
        pytest.fail("Large sector built a Liouvillian")

    monkeypatch.setattr(solver, "build_liouvillian", forbidden)
    row = curve(sector, h, jumps, sector.target, [0.0, 0.2], trajectories=4)[-1]
    assert row["solver"] == "stratified_quantum_jumps"
    assert row["weight"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="size limit"):
        curve(sector, h, jumps, sector.target, [0.0, 0.2], method="exact")
