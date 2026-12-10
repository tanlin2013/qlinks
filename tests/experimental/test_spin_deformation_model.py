"""Control and convention regressions in small full magnetization sectors."""

import numpy as np
import pytest

from experimental.jobs.cage_protection.results import Results
from experimental.jobs.cage_protection.spin_deformation_model import (
    arm_names,
    build_arm,
    build_sector,
    record_arm,
    record_sector,
)
from qlinks.basis import Basis
from qlinks.models.spin_one_xy import SpinOneXYChainModel

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("boundary", ["open", "periodic"])
def test_shifted_shell_sources_and_matched_schedule(tmp_path, boundary):
    sector = build_sector(4, 2, boundary)
    out = Results(tmp_path)
    checks = record_sector(out, sector)
    assert checks["dimension"] == 19
    assert checks["coefficient_dimension"] == 19
    assert checks["source_checks"]["kinetic"]["site_activity"] == [0.0] * 4
    np.testing.assert_allclose(
        checks["source_checks"]["potential"]["bright_activity"], 0, atol=1e-14
    )
    np.testing.assert_allclose(
        checks["source_checks"]["potential"]["site_activity"], [1, 1, 0, 0], atol=1e-14
    )
    rows = out.rows["spin_control_checks"]
    shell = next(
        row for row in rows if row["category"] == "schedule" and row["operator"] == "shell count"
    )
    assert shell["all_site_difference"] == (1 if boundary == "open" else 0)
    hashes = checks["fixed_hashes"]
    for name in ("baseline", "inhom_plus", "inhom_minus", "d_zero", "h_off", "incompatible"):
        row = record_arm(out, sector, build_arm(sector, name))
        assert row["fixed_hashes"] == hashes
        if name == "incompatible":
            assert row["target_leakage"] == pytest.approx(0.2 * np.sqrt(2 / 3))
        else:
            assert row["eigen_residual"] < 1e-12
    assert ("extra_plus" in arm_names(sector)) == (boundary == "open")


def test_oriented_complex_exchange_and_reverse_orientation():
    sector = build_sector(4, 2, "open")
    positive = build_arm(sector, "extra_plus")
    negative = build_arm(sector, "extra_minus")
    difference = positive.hamiltonian - build_arm(sector, "inhom_plus").hamiltonian
    idx = {tuple(row): k for k, row in enumerate(sector.configs)}
    source, dest = idx[0, 0, 0, 0], idx[1, 0, -1, 0]
    assert difference[dest, source] == pytest.approx(0.2j)
    assert difference[source, dest] == pytest.approx(-0.2j)
    np.testing.assert_allclose(
        negative.hamiltonian.toarray(), positive.hamiltonian.toarray().conj(), atol=1e-12
    )
    reverse = SpinOneXYChainModel(
        4, j_xy=0, extra_xy_couplings=((2, 0, -0.2j), (3, 1, -0.2j)), total_sz=0
    )
    basis = Basis.from_states(reverse.layout, sector.configs)
    np.testing.assert_allclose(
        reverse.build(basis=basis).hamiltonian.toarray(), difference.toarray(), atol=1e-12
    )
    np.testing.assert_allclose(
        positive.hamiltonian @ sector.target, 1.4 * sector.target, atol=1e-12
    )


def test_extreme_rung_and_small_near_polarized_sector(tmp_path):
    extreme = build_sector(4, 4, "open")
    row = record_sector(Results(tmp_path), extreme)
    assert row["dimension"] == 1
    assert not extreme.sources
    assert all(c["source_status"] == "zero_source" for c in row["source_checks"].values())
    assert "incompatible" not in arm_names(extreme)
    # This sparse sector contains 16 one-plus strings and 120 two-zero strings.
    sparse_sector = build_sector(16, 1, "open")
    assert sparse_sector.configs.shape == (136, 16)
    assert np.count_nonzero(np.sum(sparse_sector.configs == 0, axis=1) == 2) == 120
