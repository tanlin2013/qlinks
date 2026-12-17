"""Eligibility and distinct evidence scopes for width-four strip sweeps."""

import numpy as np
import pytest

from experimental.jobs.cage_protection import strip_dynamics
from experimental.jobs.cage_protection.results import Results
from experimental.jobs.cage_protection.scaling import targets
from experimental.jobs.cage_protection.scaling.common import Case
from experimental.jobs.cage_protection.strip_dynamics import stripe


@pytest.mark.integration
def test_overlapping_integer_witnesses_preserve_the_cut_kernel_mixture(monkeypatch):
    # The first two-column cut target is small enough to test the projector
    # without evolving it or forming a density matrix.
    original = stripe(8, "honeycomb")
    rank = strip_dynamics.ranks

    def mixed(geometry, transfer, shells, witnesses):
        for report in rank(geometry, transfer, shells, witnesses):
            first, second = witnesses[report["shell"]]
            for key, value in first.items():
                second[key] = second.get(key, 0) + value
            yield report

    monkeypatch.setattr(strip_dynamics, "ranks", mixed)
    alternate = stripe(8, "honeycomb")
    overlap = original.target.T @ alternate.target
    np.testing.assert_allclose(overlap.T @ overlap, np.eye(2), atol=1e-12, rtol=0)


@pytest.mark.integration
def test_4x4_selects_different_families_even_at_equal_sector_size(tmp_path, monkeypatch):
    out = Results(tmp_path)
    calls = []

    def record(out, case, dimension):
        # A complete rank must already exist before the model can be evolved.
        row = out.rows["size_coverage"][-1]
        assert row["case"] == case.key and row["experiment"] == "rank"
        assert row["target_dimension"] == dimension
        calls.append((case.sequence, dimension))

    monkeypatch.setattr(targets.dimer, "run", record)
    for sequence in ("square", "honeycomb_winding", "honeycomb_cut"):
        targets.run(out, Case(sequence, 4, "smoke"))
    assert calls == [("square", 4), ("honeycomb_winding", 4), ("honeycomb_cut", 1)]
    square, fixed, cut = (r for r in out.rows["size_ranks"] if r["selected"])
    assert square["nullity"] == 9  # The product subspace has dimension four.
    assert fixed["sector_dimension"] == cut["sector_dimension"] == 124
    assert (fixed["winding"], fixed["cut_occupations"], fixed["shell"]) == ((-2, 0), (1, 2), 4)
    assert (cut["winding"], cut["cut_occupations"], cut["shell"]) == ((-2, -2), (1, 1), 6)
    assert cut["common_darkness"] and cut["active_parent_count"] > 0
    assert any(r["status"] == "empty_kernel" for r in out.rows["size_ranks"])


@pytest.mark.integration
def test_product_only_check_matches_full_sector_without_enumerating_it(tmp_path, monkeypatch):
    reference = stripe(4)
    out = Results(tmp_path)
    # Permit the selected products, then simulate loss of rank workspace.
    monkeypatch.setattr(targets, "available_bytes", iter([1 << 30, 0]).__next__)

    def refuse_enumeration(self):
        pytest.fail("The product-only path may count, but cannot enumerate the full sector")

    monkeypatch.setattr(targets.Transfer, "__iter__", refuse_enumeration)
    targets.run(out, Case("square", 4, "smoke"))
    (rule,) = out.rows["size_rules"]
    assert rule["exteriors"] == reference.exteriors == 7
    assert rule["target_exteriors"] == 2
    assert rule["direct_inflow"] == pytest.approx(1 / np.sqrt(2))
    assert rule["monitor_response"] == pytest.approx(
        np.linalg.norm(reference.q @ (reference.v[:, None] * reference.target))
    )
    gaps = {r["experiment"]: r["status"] for r in out.rows["size_coverage"]}
    assert gaps["rules"] == gaps["product"] == "complete"
    assert gaps["rank"] == gaps["monitoring"] == "resource_limit"
    assert not out.rows["size_curves"]


@pytest.mark.parametrize("sequence", ["square", "honeycomb_cut", "honeycomb_winding"])
def test_unavailable_memory_precedes_any_rank_or_product(tmp_path, monkeypatch, sequence):
    out = Results(tmp_path)
    monkeypatch.setattr(targets, "available_bytes", lambda: 1)
    targets.run(out, Case(sequence, 4, "smoke"))
    assert {r["status"] for r in out.rows["size_coverage"]} == {"resource_limit"}
    assert not out.rows["size_rules"] and not out.rows["size_ranks"]


@pytest.mark.parametrize(
    "dimension,status,logical",
    [(0, "empty_kernel", "empty_kernel"), (1, "unsupported_control", "no_encoding")],
)
def test_honeycomb_ineligible_shell_skips_all_evolution(
    tmp_path, monkeypatch, dimension, status, logical
):
    def synthetic_scan(out, geometry, length, *, alternative):
        assert geometry == "honeycomb" and alternative
        out.row("kl_scaling", shell=6, complete=True, nullity=dimension, common_darkness=False)

    out = Results(tmp_path)
    monkeypatch.setattr(targets, "complete_scan", synthetic_scan)
    targets.run(out, Case("honeycomb_cut", 4, "smoke"))
    statuses = {r["experiment"]: r["status"] for r in out.rows["size_coverage"]}
    assert statuses["rank"] == "complete"
    assert statuses["recovery"] == statuses["monitoring"] == status
    assert statuses["logical"] == logical
    assert not out.rows["size_curves"]
