"""Exact adjoint-hull certificates for native single-row controls."""

import numpy as np
import pytest

from experimental.jobs.cage_protection.dimer_controls import controls
from experimental.jobs.cage_protection.obstruction import (
    adjoint_span,
    certify_exact_obstruction,
    energy_dark_basis,
    integer_witness,
)


def _inputs(geometry, single):
    c = controls(geometry, single=single)
    h, j = c.h.toarray(), c.j.toarray()
    basis, _ = energy_dark_basis(h, j, 1e-10)
    return c, integer_witness(h, j, basis)


@pytest.mark.integration
@pytest.mark.scientific
@pytest.mark.parametrize(
    "geometry,single,reachable,dark,extra",
    [
        ("square", True, 22, 38, 72),
        ("square", False, 29, 31, 72),
        ("honeycomb", True, 99, 25, 0),
        ("honeycomb", False, 102, 22, 0),
    ],
)
def test_adjoint_hull_matches_exact_rank_without_deflation(
    geometry, single, reachable, dark, extra
):
    """The native 4x4 sectors resolve the square's additional invariant directions.

    Require matching integer upper and modular lower bounds and independent
    floating-point closure with no dark columns supplied to the solver.
    """
    c, data = _inputs(geometry, single)
    proof = certify_exact_obstruction(c.target, **data)
    assert proof["exact_adjoint_rank"] == reachable
    assert proof["exact_obstruction_dimension"] == len(c.target) - reachable
    assert proof["exact_dark_spectators"] == dark
    assert proof["exact_extra_obstruction_dimension"] == extra
    assert proof["exact_cyclic_dimension"] == (21 if geometry == "square" else None)
    generator = -1j * c.h - 0.5 * c.q
    basis, _ = adjoint_span(c.target, (c.j, generator))
    assert basis.shape[1] == reachable
    for operator in (c.j, generator):
        image = operator.conj().T @ basis
        assert np.linalg.norm(image - basis @ (basis.conj().T @ image)) < 1e-10


@pytest.mark.integration
def test_exact_rank_rejects_mismatched_target_and_generator():
    c, data = _inputs("square", True)
    with pytest.raises(ArithmeticError, match="Target"):
        certify_exact_obstruction(2 * c.target, **data)
    # Zero generators still preserve the witness, so checking its invariance
    # alone would accept this mismatch with the native physical problem.
    with pytest.raises(ArithmeticError):
        certify_exact_obstruction(c.target, **{**data, "j_sqrt2": np.zeros_like(data["j_sqrt2"])})
    with pytest.raises(ArithmeticError):
        certify_exact_obstruction(c.target, **{**data, "h10": 2 * data["h10"]})
