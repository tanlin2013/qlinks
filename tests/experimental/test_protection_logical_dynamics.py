"""Logical tomography distinguishes population from entanglement recovery."""

import numpy as np
import pytest

from experimental.jobs.cage_protection.logical_dynamics import PROBES, reconstruct_channel, run
from experimental.jobs.cage_protection.results import Results


def _identity_outputs():
    states = np.pad(PROBES, ((0, 0), (0, 1)))
    return np.einsum("ai,aj->aij", states, states.conj())


@pytest.mark.parametrize("coherence,expected", [(1, 1), (0, 0.5), (-1, 0)])
def test_phases_matter_even_with_perfect_population(coherence, expected):
    outputs = _identity_outputs()
    outputs[:, 0, 1] *= coherence
    outputs[:, 1, 0] *= coherence
    _, metrics = reconstruct_channel(outputs)
    assert metrics["code_probability"] == pytest.approx(1)
    assert metrics["entanglement_fidelity"] == pytest.approx(expected)


def test_flagged_erasure_is_unconditional_and_transpose_is_rejected():
    outputs = _identity_outputs()
    lossy = 0.75 * outputs
    lossy[:, 2, 2] = 0.25
    _, metrics = reconstruct_channel(lossy)
    assert metrics["entanglement_fidelity"] == pytest.approx(0.75)
    with pytest.raises(ArithmeticError, match="Invalid logical channel"):
        reconstruct_channel(outputs.conj())


@pytest.mark.integration
def test_short_dimer_pulse_channels_keep_leakage_and_controls(tmp_path):
    out = Results(tmp_path)
    run(out, "smoke")
    rows = out.rows["logical_recovery"]
    assert len(rows) == 8
    for row in rows:
        assert row["tp_residual"] < 1e-10
        assert row["choi_min_eigenvalue"] >= -1e-10
        assert row["entanglement_fidelity"] <= row["code_probability"] + 1e-10
        assert row["code_probability"] <= row["full_target_population"] + 1e-10
        assert out.arrays["witnesses"][row["choi_key"]].shape == (6, 6)
        if not row["gamma"]:
            assert row["unitary_error"] < 1e-10
