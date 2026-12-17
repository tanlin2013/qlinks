"""Check the portable CSV-to-figure entry point on tiny fixtures."""

import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from experimental.jobs.cage_protection import plot, spin_deformation_plots


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_empty_directory_has_no_figures(tmp_path):
    spin_deformation_plots.render(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.integration
def test_standalone_regeneration_from_partial_csvs(tmp_path):
    # A small CSV fixture exercises all three layout families. Two
    # preparation sectors and an optional bounds page must survive regeneration.
    sector = dict(arm="baseline", length=4, n=2, boundary="periodic")
    stems = ["spin_preparation_deformation", "spin_shell_recovery", "spin_shell_monitoring"]
    _write(
        tmp_path / f"{stems[0]}.csv",
        [
            dict(
                sector,
                boundary=bc,
                initial="binary_product",
                protocol="full",
                time=t,
                weight=t / 5,
                ci95_low=t / 5 - 0.01,
                ci95_high=t / 5 + 0.01,
            )
            for bc in ("open", "periodic")
            for t in (0, 1)
        ],
    )
    _write(
        tmp_path / f"{stems[1]}.csv",
        [
            dict(
                sector,
                initial="normalized_image",
                protocol="full",
                probe=p,
                time=t,
                weight=t / 4,
                mean_zero_count=t + 1,
                ci95_low=t / 4 - 0.01,
                ci95_high=t / 4 + 0.01,
                zero_count_ci95_low=t + 0.95,
                zero_count_ci95_high=t + 1.05,
            )
            for p in ("gradient", "shell_defect")
            for t in (0, 1)
        ],
    )
    _write(
        tmp_path / f"{stems[2]}.csv",
        [
            dict(
                sector,
                epsilon=0.05,
                probe=p,
                schedule=s,
                kappa=k,
                time=t,
                loss=t / 500,
                loss_ci95=0.0001,
                scaled_slope=t,
                scaled_slope_ci95=0.01,
                analytic_plateau=2,
                window_scaled_slope=t + 0.01,
                window_scaled_slope_ci95=0.02,
            )
            for p in ("gradient", "shell_defect")
            for s, k in [("none", 0), ("joint", 32)]
            for t in (0, 1)
        ],
    )
    _write(
        tmp_path / "spin_central_bounds.csv",
        [
            dict(
                sector,
                length=10,
                n=5,
                epsilon=0.05,
                probe="kinetic",
                schedule="joint",
                kappa=32,
                time=t,
                loss_lower=t / 500,
                loss_upper=t / 400,
                status="bounded",
            )
            for t in (0, 1)
        ],
    )
    _write(
        tmp_path / "spin_central_recovery.csv",
        [
            dict(
                sector,
                length=length,
                n=length // 2,
                initial="normalized_image",
                protocol="full",
                probe="potential",
                time=t,
                target_weight=t / 5,
                weight_ci95=0.02,
                zero_count=2 - t,
                zero_count_ci95=0.04,
                status="complete",
                n_trajectories=32,
            )
            for length in (10, 12)
            for t in (0, 1)
        ],
    )
    (tmp_path / "spin_deformations.json").write_text("{}")
    plot.render(tmp_path)
    expected = {
        (stem, ext): (tmp_path / f"{stem}.{ext}").read_bytes()
        for stem in stems
        for ext in ("png", "pdf")
    }
    script = tmp_path / "spin_deformation_plots.py"
    shutil.copyfile(Path(spin_deformation_plots.__file__), script)
    subprocess.run([sys.executable, "-I", str(script), str(tmp_path)], check=True, cwd=tmp_path)
    for stem, page_count in zip(stems, (3, 2, 2), strict=True):
        contents = (tmp_path / f"{stem}.pdf").read_bytes()
        assert contents == expected[stem, "pdf"]
        assert (tmp_path / f"{stem}.png").read_bytes() == expected[stem, "png"]
        assert contents.startswith(b"%PDF-")
        assert len(re.findall(rb"/Type\s*/Page\b", contents)) == page_count
        assert (tmp_path / f"{stem}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
