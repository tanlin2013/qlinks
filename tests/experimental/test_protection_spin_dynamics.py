"""Independent small-sector checks for spin preparation and monitoring."""

import numpy as np
import pytest

from experimental.jobs.cage_protection.spin_dynamics import (
    build_sector,
    gradient_drive,
    reachability,
    recovery,
    ring_transient,
)


def test_transient_uses_the_nonconstant_cycle_modes():
    # On C4 the nonzero Laplacian eigenvalues are 2, 2 and 4.
    u = 2.5
    expected = (2 / 3) * (2 * (1 - np.exp(-u / 2)) + 1 - np.exp(-u))
    assert ring_transient(4, 2, u) == pytest.approx(expected)
    assert ring_transient(4, 0, u) == 0
    assert ring_transient(4, 2, 0) == 0


@pytest.mark.integration
def test_bare_obstruction_and_complete_recovery_in_the_full_qutrit_sector():
    ring = build_sector(4, 2, "periodic")
    assert len(ring.configs) == 19
    assert len(ring.preparation) == 4 * len(ring.bonds)
    assert len(ring.monitors) == len(ring.bonds) + ring.length
    assert reachability(ring, bare=True)["rank"] == 17
    assert reachability(ring, bare=False)["rank"] == 19
    values = {(r["family"], r["time"]): r["weight"] for r in recovery(ring)}
    assert abs(values["bare", 20]) < 1e-10
    assert 0.95 < values["complete", 10] < 0.97
    assert 0.998 < values["complete", 20] < 1


@pytest.mark.integration
@pytest.mark.scientific
def test_six_site_adjoint_span_distinguishes_obstructions_and_boundaries():
    """At the next even size, test full reachability and a two-dimensional bare obstruction."""
    for boundary in ("open", "periodic"):
        sector = build_sector(6, 3, boundary)
        assert len(sector.configs) == 141
        assert reachability(sector, bare=False)["rank"] == 141
        if boundary == "periodic":
            assert reachability(sector, bare=True)["rank"] == 139


@pytest.mark.integration
@pytest.mark.parametrize(
    "boundary,n,expected",
    [("periodic", 2, 2.0), ("open", 2, 8 / 3), ("open", 1, 2.0), ("periodic", 0, 0.0)],
)
def test_instantaneous_slope_and_unitary_control(boundary, n, expected):
    sector = build_sector(4, n, boundary)
    control = gradient_drive(sector, 0.05, 0)
    result = gradient_drive(sector, 0.05, 64, check_step=True)
    assert control["unitary_error"] < 1e-10
    assert control["scaled_slope"] is None
    assert result["half_step_error"] < 1e-10
    assert result["scaled_slope"] == pytest.approx(expected, rel=0.002, abs=1e-10)
    if n:
        assert result["depletion"] < control["depletion"]
        assert control["plateau_status"] == "unmonitored"
        assert result["plateau_status"] == "within_one_percent"
    else:
        assert result["plateau_status"] == "polarized_control"


@pytest.mark.integration
def test_exchange_off_transient_from_the_master_equation():
    sector = build_sector(4, 2, "periodic", exchange=0)
    response = gradient_drive(sector, 0.001, 16)
    assert response["scaled_slope"] == pytest.approx(ring_transient(4, 2, 16), abs=1e-6)
    assert response["linear_response_scaled_slope"] == pytest.approx(
        ring_transient(4, 2, 16), abs=1e-12
    )


@pytest.mark.integration
def test_transient_and_finite_rate_results_remain_observations():
    sector = build_sector(4, 2, "periodic")
    assert gradient_drive(sector, 0.05, 2)["plateau_status"] == "transient"
    assert gradient_drive(sector, 0.05, 16)["plateau_status"] == "finite_rate_deviation"
