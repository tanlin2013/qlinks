"""The reference stays isolated, including when output weight leaks from the code."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from experimental.jobs.cage_protection.logical_dynamics import OPTIONS
from experimental.jobs.cage_protection.results import Results
from experimental.jobs.cage_protection.scaling.common import Case
from experimental.jobs.cage_protection.scaling.logical import dimer, run
from experimental.jobs.cage_protection.spin_deformation_model import build_sector
from qlinks.open_system.solvers import LindbladProblem


def test_missing_encoding_skips_evolution_and_has_no_fabricated_curve(tmp_path):
    out = Results(tmp_path)
    run(out, Case("spin_code", 4, "smoke"))
    ray = SimpleNamespace(target=np.ones((1, 1)))
    dimer(out, Case("honeycomb_cut", 4, "smoke"), ray, None, None, None, None, None)
    assert not out.rows["size_curves"]
    assert [r["status"] for r in out.rows["size_coverage"]] == ["no_encoding", "no_encoding"]


def test_return_outside_the_code_changes_population_only(tmp_path):
    # A pi pulse puts word 0 in a bright state. The sole jump returns it
    # to target column 2, outside the code formed by columns 0 and 1.
    left, right, one, outside = np.eye(4)
    zero, bright = (left + right) / np.sqrt(2), (left - right) / np.sqrt(2)
    system = SimpleNamespace(
        h=sparse.csr_array((4, 4)),
        target=np.column_stack((zero, one, outside)),
        v=np.array([0.5, -0.5, 0, 0]),
    )
    jump = sparse.csr_array(np.outer(outside, bright))
    times = np.array([0.0, 1.0])
    amplitudes = [np.diag([0, 1, 1])] * 2
    survival = [np.diag([np.exp(-t), 1, 1]) for t in times]
    integrated = np.zeros((2, 3, 3), dtype=complex)
    integrated[1, 2, 0] = -2j * (1 - np.exp(-0.5))
    out = Results(tmp_path)
    dimer(out, Case("square", 4, "smoke"), system, jump, times, amplitudes, survival, integrated)
    rows = [r for r in out.rows["size_curves"] if r["time"] == 1 and r["protocol"] == "pump_on"]
    bound, point = rows
    assert point["target_population"] == pytest.approx(1 - np.exp(-1) / 2)
    assert point["code_probability"] == pytest.approx(0.5)
    assert point["bell_overlap"] == pytest.approx(0.25)
    assert bound["target_upper"] == pytest.approx(point["target_population"])
    assert bound["target_lower"] == pytest.approx(0.5 + 2 * (1 - np.exp(-0.5)) ** 2)
    assert bound["bell_lower"] == pytest.approx(point["bell_overlap"])
    assert bound["first_click_probability"] == pytest.approx((1 - np.exp(-1)) / 2)
    # Only one word can click, so at most half the click mass can add to Bell fidelity.
    assert bound["bell_upper"] == pytest.approx(0.25 + bound["first_click_probability"] / 2)


@pytest.mark.integration
def test_spin_correlated_blocks_match_explicit_isolated_reference(tmp_path):
    # Compare the restricted generator with I_R tensor the physical
    # Hamiltonian and every physical jump in the two-sector Hilbert space.
    out = Results(tmp_path)
    run(out, Case("spin_code", 6, "smoke"))
    rows = out.rows["size_curves"]
    assert all(abs(r["target_population"]) < 1e-10 for r in rows if r["protocol"] == "pump_off")
    arm = {r["probe"]: r for r in rows if r["time"] == 0.5 and r["protocol"] == "pump_on"}
    assert set(arm) == {"gradient", "shell_defect"}
    a, b = (build_sector(6, n, "periodic") for n in (1, 5))

    def lift(x, y):
        return sparse.kron(sparse.eye(2), sparse.block_diag([x, y]), format="csr")

    problem = LindbladProblem(
        hamiltonian=lift(a.hamiltonian, b.hamiltonian),
        jumps=[lift(x, y) for x, y in zip(a.preparation, b.preparation, strict=True)],
    )

    def reference_pair(x, y):
        return np.r_[x, np.zeros(len(x) + len(y)), y] / np.sqrt(2)

    initial = reference_pair(a.sources["kinetic"], b.sources["kinetic"])
    ideal = reference_pair(a.target, b.target)
    evolved = problem.evolve(
        np.outer(initial, initial.conj()), np.array([0.0, 0.5]), options=OPTIONS
    )
    overlap = np.vdot(ideal, evolved.density_matrices[-1] @ ideal).real
    row = arm["gradient"]
    assert row["bell_overlap"] == pytest.approx(overlap, abs=1e-10)
    assert row["reference_error"] < 1e-10
    assert row["coherence_real"] > 0
    assert 0 < row["bell_overlap"] < row["code_probability"] == row["target_population"]
