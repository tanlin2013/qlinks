"""Checks of numerical invariant-space closure and its exact witnesses."""

import numpy as np
import pytest

from experimental.jobs.cage_protection.obstruction import (
    adjoint_span,
    integer_witness,
    run,
    verify_integer_witness,
)
from experimental.jobs.cage_protection.results import Results
from qlinks.open_system.diagnostics.attractive import diagnose_attractive_subspace


def test_deflation_keeps_feeding_states_and_a_decoupled_spectator():
    # 1 -> 0 feeds the target. 3 -> 2 feeds an orthogonal dark state.
    # 4 is a separate spectator. Only 2 and 4 are themselves dark outside 0.
    eye = np.eye(5)
    j = np.outer(eye[0], eye[1]) + np.outer(eye[2], eye[3])
    h = np.diag(np.arange(5))
    report = diagnose_attractive_subspace(hamiltonian=h, jumps=(j,), target_basis=eye[:, :1])
    forward = report.invariant_obstruction_basis
    assert not report.target_attractive_certified
    assert report.old_h_invariant_kernel_dimension == 2
    assert forward.shape == (5, 3)
    assert np.linalg.norm(j @ forward) == pytest.approx(1.0)
    reachable, _ = adjoint_span(eye[0], (j, -1j * h - j.T @ j / 2))
    assert reachable.shape == (5, 2)
    np.testing.assert_allclose(reachable.conj().T @ forward, 0, atol=1e-12)


def test_small_rate_does_not_create_a_false_dark_direction():
    # A rate below tolerance still has a resolved jump amplitude.
    eye = np.eye(3)
    j = 1e-6 * np.outer(eye[0], eye[1])
    report = diagnose_attractive_subspace(
        hamiltonian=np.eye(3), jumps=(j,), target_basis=eye[:, 0], tolerance=1e-10
    )
    basis = report.invariant_obstruction_basis
    assert basis.shape == (3, 1)
    np.testing.assert_allclose(basis @ basis.conj().T, np.outer(eye[2], eye[2]), atol=1e-10)


def test_obstruction_persists_after_mixing_all_basis_labels():
    # A single pump drains a chain into its target. A dark eigenspace is
    # decoupled. Mixing the basis exposes drift in repeated nullspace solves.
    rng = np.random.default_rng(7623)
    n = 36
    q = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]
    h = np.zeros((n, n))
    h[-4:, -4:] = np.diag([1, 2, 3, 4])
    for i in range(1, n - 5):
        h[i, i + 1] = h[i + 1, i] = 0.3
    report = diagnose_attractive_subspace(
        hamiltonian=q @ h @ q.conj().T,
        jumps=(np.outer(q[:, 0], q[:, 1].conj()),),
        target_basis=q[:, 0],
    )
    basis = report.invariant_obstruction_basis
    assert basis.shape[1] == 4
    assert report.max_invariant_obstruction_residual < 1e-10
    np.testing.assert_allclose(basis @ basis.conj().T, q[:, -4:] @ q[:, -4:].conj().T, atol=1e-10)


def test_integer_certificate_rejects_leakage_and_bad_pivot_rows():
    basis = np.array([[1, 0], [0, 1], [1, 0]], dtype=float)
    h = np.eye(3)
    j = np.outer([0, 1, 0], [1, 0, -1]) / np.sqrt(2)
    data = integer_witness(h, j, basis)
    verify_integer_witness(**data)
    with pytest.raises(ArithmeticError, match="Pivot"):
        verify_integer_witness(**{**data, "pivots": np.array([0, 0])})
    with pytest.raises(ArithmeticError, match="not dark"):
        verify_integer_witness(**{**data, "j_sqrt2": np.eye(3, dtype=int)})
    with pytest.raises(ArithmeticError, match="not invariant"):
        verify_integer_witness(**{**data, "h10": np.diag([1, 2, 3])})


@pytest.mark.integration
@pytest.mark.scientific
def test_full_sector_witnesses_disprove_global_attraction(tmp_path):
    """On the four native 4x4 sectors, forward ranks must respect exact bounds.

    This is the smallest size with the selected multi-state targets. Require
    agreement with adjoint reachability, including complex rotations, and an
    unconditioned stationary state orthogonal to each target.
    """
    out = Results(tmp_path)
    run(out, "smoke")
    rows = out.rows["obstructions"]
    assert len(rows) == 16
    assert {r["exact_lower_bound"] for r in rows} == {22, 25, 31, 38}
    expected = {
        ("square", "single"): (110, 22),
        ("square", "multi8"): (103, 29),
        ("honeycomb", "single"): (25, 99),
        ("honeycomb", "multi4"): (22, 102),
    }
    for row in rows:
        key = row["model"], row["case"]
        assert (row["invariant_obstruction_dimension"], row["adjoint_rank"]) == expected[key]
        assert row["invariant_obstruction_dimension"] >= row["exact_lower_bound"]
        assert row["spectator_target_weight"] < 1e-10
        assert row["adjoint_rank"] + row["invariant_obstruction_dimension"] == row["dimension"]
        assert not row["target_attractive_certified"]
