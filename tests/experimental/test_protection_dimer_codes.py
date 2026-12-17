"""Small-domain contracts for the integer kernels and flagged erasure comparisons."""

import numpy as np
import pytest

from experimental.jobs.cage_protection.dimer_codes import (
    balanced_encoding,
    compare_archive,
    run,
)
from experimental.jobs.cage_protection.dimer_model import build_dimer, integer_kernel
from experimental.jobs.cage_protection.results import Results


def test_integer_basis_preserves_rational_rank():
    # A floating-point threshold can identify these two pivots as one.
    rows = np.array([[10**9, 10**9 + 1, 1], [10**9 + 1, 10**9 + 2, 1]])
    kernel = integer_kernel(rows)
    assert kernel.shape == (3, 1)
    np.testing.assert_array_equal(rows @ kernel, 0)
    np.testing.assert_array_equal(kernel.ravel(), [1, -1, 1])
    assert integer_kernel(np.vstack([rows, [1, 0, 0]])).shape == (3, 0)


@pytest.mark.integration
@pytest.mark.parametrize("geometry", ["square", "honeycomb"])
def test_projector_and_balanced_word_mapping_allow_reordering_and_phase(tmp_path, geometry):
    model = build_dimer(geometry)
    mix, words = balanced_encoding(model)
    np.testing.assert_allclose(words.T @ words, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(model.cancellation_rows @ words, 0, atol=1e-12)
    order = np.arange(len(mix))[::-1]
    np.save(tmp_path / "basis_configs.npy", model.configs[::-1])
    target = 1j * model.target[::-1, order]
    np.save(tmp_path / "target_basis.npy", target)
    report = compare_archive(model, tmp_path)
    assert report["projector_residual"] < 1e-10
    assert report["native_column_for_archive"] == order.tolist()
    assert report["archive_logical_sets"] == [np.flatnonzero(x).tolist() for x in mix[order].T]
    target[:, 0] = target[:, 1]
    np.save(tmp_path / "target_basis.npy", target)
    with pytest.raises(AssertionError):
        compare_archive(model, tmp_path)


@pytest.mark.integration
@pytest.mark.scientific
def test_full_small_sector_profiles(tmp_path):
    """The 4×4 sectors have both paired cancellations and a ninth square mode.

    Resolve all one-link/one-face erasure flags, all 97 ordered error labels
    of the joint path span, and require exactly nine independent diagonal
    directions for the two square no-go calculations.
    """
    out = Results(tmp_path)
    run(out, "smoke")
    pairs = out.rows["kl_summary"]
    assert len([p for p in pairs if p["case"] == "known_link"]) == 80
    assert len([p for p in pairs if p["case"] == "known_face"]) == 32
    joint = [p for p in pairs if p["case"] == "directed_and_conditioned"]
    assert len(joint) == 2 and all(p["pair_count"] == 97**2 for p in joint)
    assert {p["model"] for p in joint if p["kl_pass"]} == {"honeycomb"}
    ninth = [r for r in out.rows["rank_log"] if r["case"].startswith("nine_")]
    assert len(ninth) == 2 and all(r["diagonal_directions"] == 9 for r in ninth)
    assert all(r["tp_residual"] < 1e-10 for r in out.rows["kl_channels"])
