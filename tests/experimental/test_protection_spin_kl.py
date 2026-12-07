"""Checks on tower errors with no projection back into a fixed Sz sector."""

import numpy as np
import pytest

from experimental.jobs.cage_protection.results import Results
from experimental.jobs.cage_protection.spin_kl import (
    reduced_site_gram,
    reset_gram,
    run,
    tower_coefficients,
)


def test_two_site_reduction_rejects_overlapping_rung_transitions():
    with pytest.raises(ValueError, match="separated"):
        tower_coefficients(6, 2)


def test_fixed_filling_retains_staggered_coherence_and_reset_outputs():
    # Quarter filling has a constant signal, distinct from the central pair.
    length, n = 12, 3
    gram = reduced_site_gram(length, n)
    raise_at_zero = 1 + 6  # identity first, then |r><s| in (-1,0,+1) order
    p = n * (length - n) / (length * (length - 1))
    for j in (1, 2):
        np.testing.assert_allclose(
            gram[raise_at_zero, raise_at_zero + 9 * j],
            (-1) ** j * p * np.eye(2),
            rtol=0,
            atol=1e-12,
        )
    reset = reset_gram(gram, length)
    np.testing.assert_allclose(reset.trace(axis1=0, axis2=1), np.eye(2), atol=1e-12, rtol=0)
    assert np.linalg.norm(reset[..., 0, 0] - reset[..., 1, 1], ord="nuc") / 2 == pytest.approx(0.5)


@pytest.mark.integration
def test_spin_kl_smoke_retains_leakage_and_tests_logical_coherence(tmp_path):
    out = Results(tmp_path)
    run(out, "smoke")
    rows = {(r["length"], r["boundary"]): r for r in out.rows["kl_summary"]}
    assert rows[9, "open"]["kl_pass"]
    assert rows[9, "open"]["pair_count"] == (1 + 9 * 9) ** 2
    assert not rows[6, "open,periodic"]["kl_pass"]
    for boundary, edges in (("open", 5), ("periodic", 6)):
        row = rows[6, boundary]
        assert row["kl_pass"] and row["pair_count"] == (1 + 3 * edges) ** 2
        assert row["neighbor_pump_z"] == pytest.approx(1 / 4)
    arrays = out.arrays["kl_codes"]
    bond_basis = arrays["spin_central_6_periodic_bond_basis"]
    assert np.any(np.sum(bond_basis == 0, axis=1) == 2)
    site_basis = arrays["spin_central_6_site_basis"]
    assert set(np.sum(site_basis, axis=1)) == {-6, -5, -4, -3, -2, 2, 3, 4, 5, 6}
    central, four = out.rows["kl_channels"]
    assert central["environment_trace_distance"] == pytest.approx(4 / 6)
    assert four["environment_trace_distance"] < 1e-10
    for channel in (central, four):
        assert channel["tp_residual"] < 1e-10
        assert channel["coherence_trace_norm"] < 1e-10
