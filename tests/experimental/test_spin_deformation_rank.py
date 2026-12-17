"""Rank certificates in complete qutrit sectors, including explicit non-attracting controls."""

import math

import numpy as np
import pytest

from experimental.jobs.cage_protection.spin_deformation_rank import certify
from experimental.jobs.cage_protection.spin_dynamics import build_sector


@pytest.mark.integration
@pytest.mark.parametrize("boundary,expected", [("open", 19), ("periodic", 17)])
def test_bare_rank_depends_on_boundary_and_includes_the_no_click_generator(boundary, expected):
    sector = build_sector(4, 2, boundary)
    row, arrays = certify(sector, sector.hamiltonian, "bare", numerical=True)
    assert row["rank"] == row["numerical_rank"] == expected
    assert row["rank_lower"] == row["rank_upper"]
    assert row["operator_scale"] == [2] * len(sector.bonds) + [40]
    if boundary == "periodic":
        trapped = arrays["spectator_real"] + 1j * arrays["spectator_imag"]
        assert trapped.shape == (19, 2)
        basis = np.linalg.qr(trapped)[0]
        np.testing.assert_allclose(sector.target.conj() @ basis, 0, atol=1e-12)
        g = -1j * sector.hamiltonian - 0.5 * sum(j.conj().T @ j for j in sector.pumps)
        for op in (*sector.pumps, g):
            action = op @ basis
            np.testing.assert_allclose(action, basis @ (basis.conj().T @ action), atol=1e-12)


@pytest.mark.integration
def test_jump_only_uses_four_integer_scaled_adjoint_channels_per_bond():
    sector = build_sector(4, 1, "open")
    row, arrays = certify(sector, sector.hamiltonian, "full", include_generator=False)
    assert row["rank"] == row["pivot_count"] == len(sector.configs)
    assert sorted(arrays["pivot_order"]) == list(range(len(sector.configs)))
    assert row["operator_scale"] == [2, 2, 1, 1] * 3
    assert row["imaginary_unit_mod_prime"] ** 2 % row["prime"] == row["prime"] - 1


@pytest.mark.integration
@pytest.mark.parametrize("length,n,boundary", [(3, 1, "open"), (4, 2, "periodic"), (5, 1, "open")])
def test_shell_h_off_rank_is_one_signed_direction_per_reachable_zero_mask(length, n, boundary):
    sector = build_sector(length, n, boundary)
    baseline, _ = certify(sector, sector.hamiltonian, "shell", numerical=True)
    assert baseline["rank"] == baseline["dimension"]
    off, arrays = certify(sector, sector.hamiltonian * 0, "shell", numerical=True)
    n_masks = sum(math.comb(length, 2 * z) for z in range(min(n, length - n) + 1))
    assert off["rank"] == off["numerical_rank"] == n_masks
    trap = arrays["binary_trap"]
    assert np.vdot(trap, sector.target) == pytest.approx(0)
    for mu, jump in enumerate(sector.preparation):
        if mu % 4 >= 2:
            np.testing.assert_array_equal(jump @ trap, 0)


@pytest.mark.integration
@pytest.mark.scientific
def test_six_site_uniform_rank_certificates():
    """At L=6 the complete M=0 sector has 141 states. Two trap directions remain on a ring.

    Test both exact rank bounds and both boundaries. The shell family uses H
    for this claim, whereas the complete family obtains it from adjoint jumps.
    """
    for boundary, bare_rank in (("open", 141), ("periodic", 139)):
        sector = build_sector(6, 3, boundary)
        for family, assisted, expected in (
            ("full", False, 141),
            ("shell", True, 141),
            ("bare", True, bare_rank),
        ):
            row, _ = certify(sector, sector.hamiltonian, family, include_generator=assisted)
            assert row["rank"] == expected and row["dimension"] == 141


@pytest.mark.integration
@pytest.mark.scientific
def test_compatible_hamiltonians_change_the_bare_obstruction():
    """The six-site half-filled ring distinguishes the two compatible arms.

    Hold all local jumps fixed. Verify one remaining spectator for real
    inhomogeneous exchange and none after adding compatible imaginary exchange.
    """
    from experimental.jobs.cage_protection.spin_deformation_model import build_arm
    from experimental.jobs.cage_protection.spin_deformation_model import (
        build_sector as build_native,
    )

    sector = build_native(6, 3, "periodic")
    for name, expected in (("inhom_plus", 140), ("extra_plus", 141)):
        arm = build_arm(sector, name)
        row, witness = certify(sector, arm.hamiltonian, "bare")
        assert row["rank_lower"] == row["rank_upper"] == expected
        if name == "inhom_plus":
            assert witness["spectator_real"].shape == (141, 1)
