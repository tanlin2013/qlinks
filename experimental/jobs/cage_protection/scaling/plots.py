"""Replot a size sweep from CSVs alone. Usage: python size_plots.py RUN_DIRECTORY"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

INK = "#183246"
TEAL = "#007673"
VIOLET = "#794399"
ORANGE = "#C55520"
BLUE = "#27659E"
NAMES = {
    "spin_central": "Spin 1   /   Half filling",
    "spin_n1": "Spin 1   /   One excitation",
    "spin_code": "Spin 1   /   Encoded pair",
    "square": "Square   /   Four vertical translates",
    "honeycomb_winding": "Honeycomb   /   Winding (−2, 0)",
    "honeycomb_cut": "Honeycomb   /   Cut (1, 1)",
}
STATES = {
    "complete": ("Done", "#C8E7DF"),
    "empty_kernel": ("Empty", "#F8DBC5"),
    "no_encoding": ("No code", "#F8DBC5"),
    "unsupported_control": ("No rule", "#F8DBC5"),
    "resource_limit": ("Memory", "#F9E6AF"),
    "product_only": ("Products", "#EBECF6"),
    "not_requested": ("Outside", "#EBECF6"),
    "failed": ("Failed", "#FAC3C0"),
    "": ("—", "#F1F4F6"),
}


def _read(directory, table):
    with (directory / f"size_{table}.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _heading(fig, title, subtitle):
    fig.text(0.06, 0.94, title, fontsize=17, weight="bold", color=INK)
    fig.text(0.06, 0.895, subtitle, fontsize=10, color=INK)


def _coverage(cases, rows):
    columns = [
        "product",
        "rank",
        "rules",
        "obstruction",
        "preparation",
        "recovery",
        "monitoring",
        "logical",
    ]
    labels = ["Products", "Rank", "Rule", "Trap", "Prepare", "Return", "Monitor", "Qubit"]
    alias = {"jump_only_rank": "rank", "local_rules": "rules"}
    status = {(r["case"], alias.get(r["experiment"], r["experiment"])): r["status"] for r in rows}
    fig = plt.figure(figsize=(11, max(5, 3 + len(cases) * 0.33)))
    _heading(
        fig,
        "Size sweeps   /   Method coverage",
        "Rank covers spin jump reachability or the dimer kinetic shell. Strip width is four.",
    )
    ax = fig.add_axes([0.06, 0.18, 0.88, 0.66])
    ax.set_axis_off()
    data, colors = [], []
    for c in cases:
        key = c["case"]
        default = status.get((key, "case"), "")
        cells = [STATES[status.get((key, col), default)] for col in columns]
        data.append([key, *(v for v, _ in cells)])
        colors.append(["#ECF2F5", *(v for _, v in cells)])
    table = ax.table(
        cellText=data,
        cellColours=colors,
        colLabels=["Sequence and length", *labels],
        colWidths=[0.24] + [0.095] * 8,
        bbox=[0, 0, 1, 1],
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.get_text().set_color(INK if i else "white")
        if not j:
            cell.get_text().set_ha("left")
        if not i:
            cell.set_facecolor(INK)
    fig.text(
        0.06,
        0.095,
        "Empty = zero target kernel     •     No code = ineligible encoding     •     "
        "No rule = unsupported control     •     Memory = resource limit",
        fontsize=9,
    )
    fig.text(
        0.06,
        0.045,
        "Products = product checks only     •     Outside = beyond the method grid"
        "     •     — = no scheduled test     •     See size_coverage.csv for details.",
        fontsize=9,
    )
    return fig


def _measurement(row, field):
    """Prefer an actual density value where a separate interval benchmark exists."""
    if row.get(field) is not None and row[field] != "":
        value = float(row[field])
        half = float(row.get("ci95_half_width") or 0)
        return value, value - half, value + half
    prefix = field.split("_")[0]
    return None, float(row[prefix + "_lower"]), float(row[prefix + "_upper"])


def _series(ax, lengths, rows, field, position, color, marker):
    # A nonzero-width bound has no point estimate. Draw only its endpoints and span.
    for x, length in enumerate(lengths):
        matches = [r for r in rows if int(r["length"]) == length]
        if not matches:
            continue
        row = max(matches, key=lambda r: bool(r.get(field)))
        value, low, high = _measurement(row, field)
        if high < low - 1e-10:
            raise ValueError(f"Reversed bounds at {row['case']}")
        if high > low or value is None:
            ax.vlines(x + position, low, high, color=color, lw=2)
            ax.plot([x + position] * 2, [low, high], "_", color=color, ms=10, mew=1.7)
        if value is not None:
            ax.plot(x + position, value, marker, color=color, ms=5)


def _panel(ax, lengths, rows, title, logical=False, loss=False):
    ax.set_title(title, loc="left", fontsize=10.5, weight="bold", pad=8)
    ax.set_xticks(range(len(lengths)), lengths)
    ax.set_xlim(-0.55, len(lengths) - 0.45)
    ax.set_xlabel("Length L")
    ax.grid(axis="y", color="#DCE4E9", lw=0.65)
    ax.set_axisbelow(True)
    if loss:
        ax.set_ylabel("Loss")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    else:
        ax.set_ylabel("Probability")
        ax.set_ylim(-0.04, 1.04)
    if logical:
        for i, field in enumerate(("target_population", "code_probability", "bell_overlap")):
            _series(ax, lengths, rows, field, (i - 1) * 0.18, (VIOLET, BLUE, ORANGE)[i], "^sD"[i])
    else:
        for i, active in enumerate((False, True)):
            group = [
                r for r in rows if (r["protocol"] in {"pump_on", "monitor_on", "full"}) == active
            ]
            _series(
                ax,
                lengths,
                group,
                "loss" if loss else "target_population",
                (i - 0.5) * 0.22,
                (INK, TEAL)[i],
                "so"[i],
            )
    present = {int(r["length"]) for r in rows}
    if not present:
        ax.text(0.5, 0.5, "No eligible data", transform=ax.transAxes, ha="center", color=INK)
    else:
        for i, length in enumerate(lengths):
            if length not in present:
                ax.axvspan(i - 0.39, i + 0.39, color="#EDF1F4", zorder=-1)
                ax.text(
                    i, 0.5, "—", transform=ax.get_xaxis_transform(), ha="center", color="#586E7D"
                )
    if loss:
        ax.set_ylim(bottom=0)


def _page(sequence, lengths, curves):
    spin = sequence.startswith("spin")
    code = sequence == "spin_code"
    time = 20 if spin else 1
    rows = [
        r
        for r in curves
        if r["sequence"] == sequence
        and float(r["time"]) == (1 if r["experiment"] == "monitoring" else time)
    ]
    panels = []
    if spin and not code:
        for probe, title in (
            ("binary_product", "Binary product"),
            ("worst_case", "All-state minimum"),
        ):
            panels.append(
                (title + "   /   t = 20", [r for r in rows if r["probe"] == probe], False, False)
            )
        for task, title in (("recovery", "Return at t = 20"), ("monitoring", "Loss at t = 1")):
            for probe, key in (("gradient", "Gradient"), ("shell_defect", "Two zeros")):
                matches = [r for r in rows if r["experiment"] == task and r["probe"] == probe]
                panels.append((f"{key}   /   {title}", matches, False, task == "monitoring"))
    else:
        if not spin:
            for task, title in (("recovery", "Pulse return"), ("monitoring", "Driven loss")):
                panels.append(
                    (
                        title + "   /   t = 1",
                        [r for r in rows if r["experiment"] == task],
                        False,
                        task == "monitoring",
                    )
                )
        probes = (
            (("gradient", "Gradient"), ("shell_defect", "Two zeros"))
            if code
            else (("phase_pulse", "Encoded pulse"),)
        )
        for probe, title in probes:
            for protocol, mode in (("pump_off", "off"), ("pump_on", "on")):
                matches = [
                    r
                    for r in rows
                    if r["experiment"] == "logical"
                    and r["probe"] == probe
                    and r["protocol"] == protocol
                ]
                panels.append((f"{title}   /   Pump {mode} at t = {time}", matches, True, False))

    fig, axes = plt.subplots(len(panels) // 2, 2, figsize=(10.5, 10 if len(panels) == 6 else 8))
    fig.subplots_adjust(left=0.1, right=0.965, top=0.78, bottom=0.13, hspace=0.72, wspace=0.28)
    subtitle = (
        "Isolated reference with erasure decoding   •   $S_1$ and $S_{L-1}$   •   Rate 1 per jump"
        if code
        else "Periodic rings   •   Rate 1 per jump   •   Joint monitoring at κ = 8 per check"
        if spin
        else "Periodic width four   •   One selected patch   •   Pump rate 1   •   Monitor rate 64"
    )
    _heading(fig, NAMES[sequence], subtitle)
    entries = [] if code else [("Control off", INK, "s"), ("Control on", TEAL, "o")]
    if code or not spin:
        entries += [("Target", VIOLET, "^"), ("Code", BLUE, "s"), ("Bell overlap", ORANGE, "D")]
    fig.legend(
        [Line2D([], [], color=c, marker=m, ls="") for _, c, m in entries],
        [s for s, _, _ in entries],
        loc="upper left",
        bbox_to_anchor=(0.05, 0.88),
        ncols=len(entries),
        frameon=False,
    )
    for ax, (title, data, logical, loss) in zip(axes.flat, panels, strict=True):
        _panel(ax, lengths, data, title, logical, loss)
    fig.text(
        0.06,
        0.037,
        "Whiskers with symbols show 95% sampling intervals. Capped ranges alone show bounds."
        " Shading marks missing sizes.",
        fontsize=9,
    )
    return fig


def render(directory: Path):
    """The overview includes unsuccessful cases even when no curve was produced."""
    cases, coverage = _read(directory, "cases"), _read(directory, "coverage")
    curves = _read(directory, "curves") if (directory / "size_curves.csv").exists() else []
    with (
        matplotlib.rc_context(
            {
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.labelcolor": INK,
                "axes.titlecolor": INK,
                "text.color": INK,
                "font.size": 9,
                "text.usetex": False,
            }
        ),
        PdfPages(directory / "size_sweeps.pdf") as pdf,
    ):
        fig = _coverage(cases, coverage)
        pdf.savefig(fig)
        fig.savefig(directory / "size_coverage.png", dpi=160)
        plt.close(fig)
        for seq in dict.fromkeys(c["sequence"] for c in cases):
            lengths = sorted(int(c["length"]) for c in cases if c["sequence"] == seq)
            fig = _page(seq, lengths, curves)
            pdf.savefig(fig)
            fig.savefig(directory / f"size_{seq}.png", dpi=160)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)
