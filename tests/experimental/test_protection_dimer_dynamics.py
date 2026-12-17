"""Control construction, trace-preserving noise and full-sector reference experiments."""

import numpy as np
import pytest
import scipy.sparse as sp

from experimental.jobs.cage_protection.dimer_controls import (
    characterize,
    controls,
    embed_control,
)
from experimental.jobs.cage_protection.dimer_dynamics import (
    active,
    additional_monitor,
    components,
    passive,
)
from experimental.jobs.cage_protection.results import Results


def test_exteriors_are_matched_before_the_sources_are_combined():
    basis = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 1], [0, 1, 0]])
    j, phase, n = embed_control(basis, (0, 1), (1, 0))
    assert n == 2
    np.testing.assert_allclose(phase, [0.5, -0.5, -0.5, 0.5])
    np.testing.assert_allclose(j @ np.array([1, 2, -1, -2]), 0)
    np.testing.assert_allclose(j @ np.ones(4), -np.sqrt(2) * np.array([0, 1, 1, 0]))
    with pytest.raises(ValueError, match="exterior"):
        embed_control(basis[:-1], (0, 1), (1, 0))


@pytest.mark.integration
@pytest.mark.parametrize(
    "geometry,n,dim,exteriors", [("square", 132, 8, 7), ("honeycomb", 124, 4, 6)]
)
def test_native_darkness_requires_one_coherent_jump(tmp_path, geometry, n, dim, exteriors):
    out = Results(tmp_path)
    multi = controls(geometry)
    single = controls(geometry, single=True)
    assert multi.target.shape == (n, dim)
    assert single.target.shape == (n, 1)
    for c in (single, multi):
        characterize(out, c)
        assert c.exteriors == exteriors
        # Removing the cross terms gives a false positive click rate.
        assert np.linalg.norm(c.j @ c.target) < 1e-10
        assert np.linalg.norm(c.j @ ((c.phase > 0)[:, None] * c.target)) > 0.1
    if geometry == "square":
        assert sp.linalg.norm(single.j - multi.j) == 0
    else:
        assert sp.linalg.norm(single.j - multi.j) > 0


@pytest.mark.integration
@pytest.mark.parametrize("geometry,blind", [("square", 3 / 32), ("honeycomb", 1 / 8)])
def test_monitor_distinguishes_parent_phase_from_link_drive(tmp_path, geometry, blind):
    c = controls(geometry)
    phase = sp.diags_array(c.phase)
    link = sp.diags_array(c.basis[:, min(c.patch)].astype(float))
    assert components(c, phase, [c.q])["blind_norm"] < 1e-10
    assert components(c, link, [c.q])["blind_squared_per_target"] == pytest.approx(blind)
    out = Results(tmp_path)
    losses = active(out, c, "phase", phase, [c.q], (0, 64), split=True)
    assert 0 < losses[64] < losses[0] / 10
    assert out.rows["active"][0]["unitary_residual"] < 1e-10
    assert out.rows["active"][-1]["split_endpoint_residual"] < 1e-10


@pytest.mark.integration
@pytest.mark.parametrize("geometry", ["square", "honeycomb"])
def test_continuous_noise_has_pump_independent_initial_loss(tmp_path, geometry):
    c = controls(geometry)
    out = Results(tmp_path)
    passive(out, c, np.linspace(0, 0.1, 3), noise=sp.diags_array(c.phase))
    slopes = np.array([r["initial_loss_slope"] for r in out.rows["ongoing_noise"]])
    np.testing.assert_allclose(slopes, 0.05 / 32, atol=1e-10, rtol=0)


@pytest.mark.integration
@pytest.mark.scientific
@pytest.mark.parametrize("geometry,initial", [("square", 7 / 8), ("honeycomb", 25 / 32)])
def test_pulse_recovery_is_partial_on_the_native_manifolds(tmp_path, geometry, initial):
    """At 4×4, the selected coherent row must recover some of the pulse loss by t=20."""
    out = Results(tmp_path)
    off, on = passive(out, controls(geometry), np.arange(41) / 2, split=True)
    assert off == pytest.approx(initial, abs=1e-10)
    assert off < on < 1 - 1e-3
    assert out.rows["passive"][-1]["recovery"] == pytest.approx((on - off) / (1 - off))


@pytest.mark.integration
@pytest.mark.parametrize("geometry", ["square", "honeycomb"])
def test_second_monitor_reduces_blind_component_without_recycling(tmp_path, geometry):
    out = Results(tmp_path)
    c = controls(geometry)
    checks = additional_monitor(out, c)
    link = sp.diags_array(c.basis[:, min(c.patch)].astype(float))
    first = components(c, link, checks[:1])
    both = components(c, link, checks)
    assert first["blind_squared_per_target"] - both["blind_squared_per_target"] == pytest.approx(
        1 / 32
    )
    report = out.rows["obstructions"][0]
    assert report["total_target_directed_inflow_norm"] < 1e-10
    assert report["invariant_obstruction_dimension"] == len(c.target) - c.target.shape[1]
