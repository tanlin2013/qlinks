"""Regenerate diagnostic figures from completed tables without rerunning the models."""

from __future__ import annotations

import csv
from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

INK = "#193349"
TEAL = "#08796F"
ORANGE = "#C45522"
GEOMETRIES = {"square": TEAL, "honeycomb": ORANGE}


def _read(directory, table):
    path = directory / f"{table}.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _figure(title, panels):
    rows = (panels + 1) // 2
    cols = min(panels, 2)
    fig = Figure(figsize=(5.3 * cols, 3.65 * rows + 0.35), layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle(title, fontsize=14, fontweight="bold", color=INK)
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    for ax in axes[:panels]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE6EC", linewidth=0.7)
    for ax in axes[panels:]:
        ax.set_visible(False)
    return fig, axes[:panels]


def _line(ax, rows, x, y, label, color, *, dashed=False):
    points = sorted((float(r[x]), float(r[y])) for r in rows)
    if not points:
        return
    xs, ys = zip(*points, strict=True)
    ax.plot(
        xs,
        ys,
        label=label,
        color=color,
        lw=1.9,
        ls="none" if len(points) <= 2 else "--" if dashed else "-",
        marker="o" if len(points) <= 10 else None,
        ms=4,
    )
    if len(points) == 1:
        ax.annotate(
            f"{ys[0]:.4g}",
            points[0],
            xytext=(0, -16),
            textcoords="offset points",
            ha="center",
            color=color,
        )


def _save(fig, axes, path):
    for ax in axes:
        ax.legend(loc="best", frameon=False, fontsize=8)
    fig.savefig(path, dpi=160)
    fig.clear()


def _spin_dynamics(directory):
    preparation = _read(directory, "spin_preparation")
    slopes = [
        r
        for r in _read(directory, "spin_monitoring")
        if r["case"] == "gradient"
        and r["length"] == "4"
        and r["n"] == "2"
        and r["boundary"] == "periodic"
        and float(r["epsilon"]) == 0.05
        and float(r["kappa"]) > 0
    ]
    if not (preparation or slopes):
        return
    fig, axes = _figure(
        "Four-site spin-1 ring at zero magnetization", bool(preparation) + bool(slopes)
    )
    if preparation:
        ax = axes[0]
        for family, color in (("bare", ORANGE), ("complete", TEAL)):
            rows = [r for r in preparation if r["family"] == family]
            _line(ax, rows, "time", "weight", f"{family.capitalize()} pump family", color)
        ax.set(
            title="Preparation from the bare-pump spectator",
            xlabel="Time",
            ylabel="Scar population F",
            ylim=(-0.04, 1.04),
        )
    if slopes:
        ax = axes[-1]
        ax.axhline(
            float(slopes[0]["plateau"]), color=ORANGE, ls="--", label="Strong monitoring limit"
        )
        _line(ax, slopes, "kappa", "scaled_slope", "Full generator", TEAL)
        ax.set_xticks(sorted({float(r["kappa"]) for r in slopes}))
        ax.set(
            title="Gradient drive at ε = 0.05 and t = 1",
            xlabel="Monitoring rate κ",
            ylabel="Scaled loss slope  −κ (dF/dt) / ε²",
        )
    _save(fig, axes, directory / "spin_dynamics.png")


def _spin_codes(directory):
    rows = [
        r
        for r in _read(directory, "kl_scaling")
        if r["model"] == "spin"
        and r["status"] == "verified"
        and r["encoding"] in ("central", "quarter")
    ]
    if not rows:
        return
    fig, axes = _figure("Spin-1 tower pairs and the information seen by local errors", 2)
    for ax, y, title, ylabel in zip(
        axes,
        ["measured_reset_distance", "neighbor_pump_z"],
        ["Uniform one-site reset", "Next bond pump after a gradient error"],
        ["Environment trace distance", "Logical Z coefficient"],
        strict=True,
    ):
        for code, label, color in (
            ("central", "Central pair", TEAL),
            ("quarter", "Quarter filling", ORANGE),
        ):
            _line(ax, [r for r in rows if r["encoding"] == code], "length", y, label, color)
        ax.set(title=title, xlabel="Chain length L", ylabel=ylabel)
        ax.set_ylim(bottom=0)
        lengths = sorted({int(r["length"]) for r in rows})
        ax.set_xticks(lengths if len(lengths) < 5 else [lengths[0], 12, 16, 32, 64])
    _save(fig, axes, directory / "spin_codes.png")


def _dimers(directory):
    options = (
        (
            "passive",
            "Recovery following the phase pulse",
            "recovery",
            "Fraction of lost weight restored",
        ),
        ("ongoing_noise", "Phase noise during pumping", "loss", "Loss of target weight  1 − F"),
        ("active", "Monitoring during a phase drive", "relative_loss", "Loss / unmonitored loss"),
        (
            "link_potential",
            "Monitoring during a link potential",
            "relative_loss",
            "Loss / unmonitored loss",
        ),
    )
    panels = []
    for table, title, field, ylabel in options:
        rows = [
            r
            for r in _read(directory, table)
            if r["model"] in GEOMETRIES
            and r["case"] == "multi"
            and r["length"] == "4"
            and r[field]
            and r["error"] == ("link" if table == "link_potential" else "phase")
        ]
        if rows:
            panels.append((title, field, ylabel, rows))
    if not panels:
        return
    fig, axes = _figure("4 × 4 dimer sectors • Unconditioned target population", len(panels))
    for ax, (title, field, ylabel, rows) in zip(axes, panels, strict=True):
        active = field == "relative_loss"
        if active:
            time = max(float(r["time"]) for r in rows)
            rows = [r for r in rows if float(r["time"]) == time]
            title += f" at t = {time:g}"
        for model, color in GEOMETRIES.items():
            subset = [r for r in rows if r["model"] == model]
            if active:
                _line(ax, subset, "kappa", field, model.capitalize(), color)
            else:
                for rate in (0, 1):
                    _line(
                        ax,
                        [r for r in subset if float(r["gamma"]) == rate],
                        "time",
                        field,
                        f"{model.capitalize()}  γ = {rate}",
                        color,
                        dashed=rate == 0,
                    )
        ax.set(title=title, xlabel="Monitoring rate κ" if active else "Time", ylabel=ylabel)
        if active:
            ax.set_xticks([0, 8, 16, 32, 48, 64])
            ax.set_ylim(bottom=0)
    _save(fig, axes, directory / "dimer_dynamics.png")


def render(directory: Path) -> None:
    """Render any supported experiment with available data. Leave missing stages out."""
    with rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.usetex": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titlepad": 10,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": "#A9BECA",
        }
    ):
        _dimers(directory)
        _spin_dynamics(directory)
        _spin_codes(directory)

    if (directory / "size_cases.csv").is_file():
        if __package__:
            from .scaling.plots import render as size_plots
        else:
            from scaling.plots import render as size_plots
        size_plots(directory)

    if (directory / "spin_deformations.json").is_file():
        if __package__:
            from .spin_deformation_plots import render as spin_plots
        else:
            from spin_deformation_plots import render as spin_plots
        spin_plots(directory)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)
