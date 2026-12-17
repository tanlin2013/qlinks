"""Render the spin-1 preparation and shifted-potential figures from saved CSVs.

Run from the repository root with
python -m experimental.jobs.cage_protection.spin_deformation_plots DIRECTORY.
Each PNG reproduces the first page of its PDF. The PDF includes the other
recorded sectors, Hamiltonians, initializations and drive strengths.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

INK = "#203544"
PALETTE = ("#176C96", "#BA541F", "#00796D", "#805399", "#A67E15", "#707E88")
STYLES = ("-", "--", "-.", ":", (0, (7, 2, 1, 2)))
SCHEDULES = {
    "off": ("Pump off", "#6A7179", ":"),
    "none": ("Unmonitored", "#6A7179", ":"),
    "kinetic": ("Kinetic", "#176C96", "--"),
    "potential": ("Potential", "#C16625", "-."),
    "shell": ("Shell", "#C16625", "-."),
    "full": ("Full pump", "#00796D", "-"),
    "joint": ("Joint monitors", "#00796D", "-"),
    "shell_left_endpoints": ("Shell, left endpoints", "#935E30", (0, (4, 2, 1, 2))),
    "joint_left_endpoints": ("Joint, left endpoints", "#4D6A25", (0, (6, 2, 1, 2))),
    "joint_monitors": ("Monitors only", "#855998", (0, (3, 2, 1, 2))),
    "joint_monitors_matched": ("Monitors only, left endpoints", "#486D43", "--"),
    "matched_reset": ("Matched reset", "#00796D", "-"),
    "product_reset": ("Product reset", "#BA541F", "--"),
    "bare": ("Bare pump", "#BA541F", "--"),
}
INITIALS = {
    "binary_product": "Binary product",
    "zero_product": "Product with zeros",
    "seeded": "Seeded sector state",
    "spectator": "Four-site spectator",
    "worst_case": "Exact worst case",
    "sampled_minimum": "Sampled minimum",
    "normalized_image": "Normalized error image",
    "finite_pulse": "Finite pulse",
    "target": "Tower state",
}
ARMS = {
    "baseline": "Baseline",
    "h_off": "Hamiltonian off",
    "off": "Hamiltonian off",
    "inhom_plus": "Inhomogeneous, a = +¼",
    "inhom_minus": "Inhomogeneous, a = −¼",
    "extra_plus": "Distance-two exchange, t = +i/5",
    "extra_minus": "Distance-two exchange, t = −i/5",
    "incompatible": "Local gradient, amplitude 0.2",
    "d_zero": "Zero anisotropy",
}
PROBES = (("gradient", "Kinetic phase"), ("shell_defect", "Potential defect"))
TIME = r"Time  $t J_{\rm ref}$"
WEIGHT = r"Target population  $F_{\mathcal{T}}$"
ZEROS = r"Mean zero count  $\langle N_0\rangle$"
SLOPE = r"Scaled slope  $-\kappa\,\dot F_{\mathcal{T}}/\epsilon^2$"


def _label(text, mapping):
    return mapping.get(text, text.replace("_", " ").capitalize())


def _bound(boundary):
    return {"open": "Open chain", "periodic": "Ring"}.get(boundary, boundary)


def _sector(rows):
    row = rows[0]
    return f"{_bound(row['boundary'])}   ·   L = {row['length']}   ·   n = {row['n']}"


def _num(row, key):
    raw = row.get(key, "")
    if raw in (None, ""):
        return np.nan
    return float(raw)


def _read(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return [r for r in csv.DictReader(stream) if np.isfinite(_num(r, "time"))]


def _groups(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def _select(rows, **choices):
    return [r for r in rows if all(r.get(key) == value for key, value in choices.items())]


def _arms(rows):
    return sorted({r["arm"] for r in rows}, key=lambda a: (a != "baseline", a))


def _page(title, subtitle, nrows=2):
    """Use a shared header and footer, leaving every panel its own axis labels."""
    fig = Figure(figsize=(10.2, 2.65 * nrows + 1.64), layout="constrained")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(nrows + 2, 2, height_ratios=[0.25, *([1] * nrows), 0.38])
    header = fig.add_subplot(grid[0, :])
    header.axis("off")
    header.text(
        0,
        1,
        title,
        transform=header.transAxes,
        va="top",
        fontsize=16,
        fontweight="semibold",
        color=INK,
    )
    header.text(0, 0, subtitle, transform=header.transAxes, va="bottom", fontsize=10, color=INK)
    axes = np.array([[fig.add_subplot(grid[i + 1, j]) for j in range(2)] for i in range(nrows)])
    footer = fig.add_subplot(grid[-1, :])
    footer.axis("off")
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE4E8", lw=0.65)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_locator(MaxNLocator(6))
    return fig, axes, footer


def _frame(ax, title, x, y, *, weight=False):
    ax.set(title=title, xlabel=x, ylabel=y)
    if weight:
        ax.set_ylim(-0.035, 1.055)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])


def _empty(ax):
    if not ax.lines and not ax.collections:
        ax.text(
            0.5,
            0.5,
            "No recorded curve",
            transform=ax.transAxes,
            color="#586A76",
            ha="center",
            va="center",
            fontsize=10,
        )


def _legend(footer, handles, note=""):
    unique = {h.get_label(): h for h in handles if not h.get_label().startswith("_")}
    if unique:
        footer.legend(
            list(unique.values()),
            list(unique),
            frameon=False,
            ncol=min(5, len(unique)),
            loc="upper left",
            borderaxespad=0,
            handlelength=2.8,
        )
    if note:
        footer.text(
            0, 0, note, transform=footer.transAxes, va="bottom", fontsize=8.2, color="#536675"
        )


def _interval(rows, value, lower=None, upper=None, halfwidth=None):
    if halfwidth:
        error = np.array([_num(r, halfwidth) for r in rows])
        return value - error, value + error
    return np.array([_num(r, lower) for r in rows]), np.array([_num(r, upper) for r in rows])


def _trace(ax, rows, y, label, color, linestyle="-", *, lower=None, upper=None, halfwidth=None):
    rows = sorted([r for r in rows if np.isfinite(_num(r, y))], key=lambda r: float(r["time"]))
    if not rows:
        return None
    time = np.array([float(r["time"]) for r in rows])
    if len(set(time)) != len(time):
        raise ValueError(f"{label}: more than one {y} observation at the same time")
    values = np.array([float(r[y]) for r in rows])
    (handle,) = ax.plot(
        time,
        values,
        color=color,
        ls=linestyle,
        lw=1.8,
        label=label,
        marker="o" if len(rows) <= 5 else None,
        ms=3.5,
    )
    if lower or halfwidth:
        low, high = _interval(rows, values, lower, upper, halfwidth)
        finite = np.isfinite(low) & np.isfinite(high)
        if np.any(finite & (high > low)):
            ax.fill_between(time, low, high, where=finite, color=color, lw=0, alpha=0.16)
            if len(time) == 1:
                ax.vlines(time, low, high, color=color)
    return handle


def _weight_trace(ax, rows, label, color, linestyle):
    return _trace(ax, rows, "weight", label, color, linestyle, lower="ci95_low", upper="ci95_high")


def _schedule(id_):
    return SCHEDULES.get(id_, (id_.replace("_", " "), INK, "-"))


def _first(rows):
    """Give the central four-ring baseline the first page when present."""
    row = rows[0]
    length, n = int(row["length"]), int(row["n"])
    arm, eps = row["arm"], _num(row, "epsilon")
    return (
        arm != "baseline",
        2 * n != length,
        row["boundary"] != "periodic",
        length,
        n,
        arm,
        abs(eps - 0.05) if np.isfinite(eps) else 0,
        row.get("initial") == "finite_pulse",
    )


def _uncertainty(rows):
    if any(_num(r, "n_trajectories") > 1 for r in rows):
        return "Shading and error bars show approximate pointwise 95% Student-t intervals."
    if all(
        _num(r, "n_trajectories") == 0
        or r.get("solver") in ("minimum_over_reported_starts", "adjoint_effect_minimum")
        for r in rows
    ):
        return "Deterministic evolution in the full magnetization sector."
    return ""


def _deformation_inset(ax, rows):
    """Reveal small deterministic changes between curves on the same time grid."""
    eligible = [r for r in rows if _num(r, "n_trajectories") == 0]
    cases = sorted(_groups(eligible, "length", "n").values(), key=lambda r: -int(r[0]["length"]))
    for case in cases:
        baseline = {float(r["time"]): float(r["weight"]) for r in _select(case, arm="baseline")}
        deformed = {float(r["time"]): float(r["weight"]) for r in _select(case, arm="inhom_plus")}
        times = sorted(baseline.keys() & deformed.keys())
        if len(times) < 2:
            continue
        values = np.array([deformed[t] - baseline[t] for t in times])
        if np.max(abs(values)) < 1e-12:
            continue
        inset = ax.inset_axes([0.50, 0.19, 0.46, 0.28])
        inset.set_facecolor("#FBFCFC")
        inset.axhline(0, color="#A4AFB5", lw=0.65)
        inset.plot(times, values, color=PALETTE[2], lw=1.3)
        inset.set_title(r"$F_{a=1/4}-F_0$" + f"    L = {case[0]['length']}", fontsize=8.0, pad=1)
        inset.set_xticks([times[0], times[-1]])
        inset.yaxis.set_major_locator(MaxNLocator(3))
        inset.tick_params(labelsize=7, pad=1, length=2)
        break


def _preparation(rows):
    population = _select(rows, protocol="full", initial="binary_product")
    compatible = [r for r in population if "incompat" not in r["arm"] and r["arm"] != "h_off"]
    lengths = sorted({int(r["length"]) for r in compatible})
    colors = {length: PALETTE[j % len(PALETTE)] for j, length in enumerate(lengths)}
    arms = _arms(compatible)
    styles = {arm: STYLES[j % len(STYLES)] for j, arm in enumerate(arms)}
    near = any(int(r["n"]) == 1 and int(r["length"]) > 2 for r in compatible)
    fig, axes, footer = _page(
        "Preparation of the staggered tower",
        "Full pump from a binary product   ·   unit rate per jump",
        3 if near else 2,
    )
    for row_index, group in enumerate(
        ["Central rung", "One plus spin"] if near else ["Central rung"]
    ):
        for ax, boundary in zip(axes[row_index], ("open", "periodic"), strict=True):
            subset = [
                r
                for r in _select(compatible, boundary=boundary)
                if (
                    abs(2 * int(r["n"]) - int(r["length"])) <= 1
                    if group == "Central rung"
                    else r["n"] == "1"
                )
            ]
            for (length, n, arm), obs in _groups(subset, "length", "n", "arm").items():
                _weight_trace(ax, obs, f"L={length}, n={n}", colors[int(length)], styles[arm])
            _deformation_inset(ax, subset)
            _frame(ax, f"{group}  ·  {_bound(boundary)}", TIME, WEIGHT, weight=True)
            _empty(ax)
    ax = axes[-1, 0]
    trap = _select(
        rows, length="4", n="2", arm="baseline", boundary="periodic", initial="spectator"
    )
    for (protocol,), obs in _groups(trap, "protocol").items():
        h = _weight_trace(ax, obs, *_schedule(protocol))
        if h:
            h.set_label(_schedule(protocol)[0])
    _frame(ax, "Four-site ring  ·  spectator", TIME, WEIGHT, weight=True)
    if ax.lines:
        ax.legend(loc="best", frameon=False)
    _empty(ax)
    ax = axes[-1, 1]
    for boundary in ("open", "periodic"):
        for initial, linestyle in (("worst_case", "-"), ("sampled_minimum", "--")):
            obs = _select(
                rows,
                boundary=boundary,
                initial=initial,
                protocol="full",
                arm="baseline",
                length="4",
                n="2",
            )
            _weight_trace(
                ax,
                obs,
                f"{_bound(boundary)}, {_label(initial, INITIALS).lower()}",
                PALETTE[0 if boundary == "open" else 1],
                linestyle,
            )
    _frame(ax, "Four-site central rung  ·  baseline", TIME, WEIGHT, weight=True)
    if ax.lines:
        ax.legend(loc="best", frameon=False)
    _empty(ax)
    handles = [Line2D([], [], color=c, lw=2, label=f"L = {length}") for length, c in colors.items()]
    handles += [
        Line2D([], [], color=INK, ls=ls, lw=2, label=_label(a, ARMS)) for a, ls in styles.items()
    ]
    _legend(footer, handles, _uncertainty(rows))
    yield fig

    cases = _groups(rows, "length", "n", "boundary", "arm")
    for obs in sorted(cases.values(), key=_first):
        states = [key for key in INITIALS if key in {r["initial"] for r in obs}]
        states += sorted({r["initial"] for r in obs} - set(states))
        fig, axes, footer = _page(
            "Preparation by initial state",
            _sector(obs) + "   ·   " + _label(obs[0]["arm"], ARMS),
            (len(states) + 1) // 2,
        )
        handles = []
        for ax, state in zip(axes.flat, states, strict=False):
            for (protocol,), curve in _groups(_select(obs, initial=state), "protocol").items():
                h = _weight_trace(ax, curve, *_schedule(protocol))
                if h:
                    handles.append(h)
            _frame(ax, _label(state, INITIALS), TIME, WEIGHT, weight=True)
            _empty(ax)
        if len(states) % 2:
            axes.flat[-1].axis("off")
        _legend(footer, handles, _uncertainty(obs))
        yield fig


def _recovery(rows):
    cases = _groups(rows, "boundary", "length", "n", "arm", "initial")
    for obs in sorted(cases.values(), key=_first):
        row = obs[0]
        subtitle = "   ·   ".join(
            (_sector(obs), _label(row["arm"], ARMS), _label(row["initial"], INITIALS))
        )
        fig, axes, footer = _page("Return after the disturbance", subtitle)
        handles = []
        for j, (probe, title) in enumerate(PROBES):
            for (protocol,), curve in _groups(_select(obs, probe=probe), "protocol").items():
                style = _schedule(protocol)
                h = _weight_trace(axes[0, j], curve, *style)
                if h:
                    handles.append(h)
                expected = [r for r in curve if np.isfinite(_num(r, "expected_weight"))]
                if expected:
                    # The H=0 analytic solution coincides with the integrated curve.
                    points = expected[:: max(1, len(expected) // 8)]
                    (line,) = axes[0, j].plot(
                        [float(r["time"]) for r in points],
                        [float(r["expected_weight"]) for r in points],
                        ls="none",
                        marker="s",
                        ms=4,
                        mew=0.9,
                        mfc="none",
                        color=INK,
                        label="Analytic single-jump solution",
                    )
                    handles.append(line)
                _trace(
                    axes[1, j],
                    curve,
                    "mean_zero_count",
                    *style,
                    lower="zero_count_ci95_low",
                    upper="zero_count_ci95_high",
                )
            _frame(axes[0, j], title, TIME, WEIGHT, weight=True)
            _frame(axes[1, j], title, TIME, ZEROS)
            for ax in axes[:, j]:
                _empty(ax)
        _legend(footer, handles, _uncertainty(obs))
        yield fig


def _central_recovery(rows):
    selected = [
        r
        for r in _select(
            rows,
            boundary="periodic",
            arm="baseline",
            probe="potential",
            protocol="full",
            initial="normalized_image",
            status="complete",
        )
        if int(r["length"]) > 8 and 2 * int(r["n"]) == int(r["length"])
    ]
    if not selected:
        return
    fig, axes, footer = _page(
        "Recovery in central magnetization sectors",
        "Ring   ·   baseline Hamiltonian   ·   normalized potential defect   ·   full pump",
        1,
    )
    handles = []
    series = sorted(_groups(selected, "length", "n").items(), key=lambda item: int(item[0][0]))
    for i, ((length, n), observations) in enumerate(series):
        samples = {r["n_trajectories"] for r in observations}
        if len(samples) != 1:
            raise ValueError(f"Central recovery at L={length}: inconsistent trajectory counts")
        label = f"L = {length}, n = {n}   ({samples.pop()} trajectories)"
        for ax, field, error in zip(
            axes.flat,
            ("target_weight", "zero_count"),
            ("weight_ci95", "zero_count_ci95"),
            strict=True,
        ):
            h = _trace(ax, observations, field, label, PALETTE[i % len(PALETTE)], halfwidth=error)
            if h is not None:
                handles.append(h)
    _frame(axes[0, 0], "Population restored to the tower", TIME, WEIGHT)
    _frame(axes[0, 1], "Removal of zero-spin defects", TIME, ZEROS)
    _legend(footer, handles, "Shading gives approximate pointwise 95% Student-t intervals.")
    yield fig


def _points(ax, rows, y, err, marker, style, label):
    points = sorted([r for r in rows if np.isfinite(_num(r, y))], key=lambda r: float(r["kappa"]))
    if not points:
        return
    x = np.array([float(r["kappa"]) for r in points])
    if len(set(x)) != len(x):
        raise ValueError(f"{label}: multiple slopes at one rate")
    values = np.array([float(r[y]) for r in points])
    half = np.array([_num(r, err) for r in points])
    ax.plot(
        x,
        values,
        color=style[1],
        ls="none",
        marker=marker,
        ms=6,
        mfc="white" if marker == "^" else style[1],
        label=label,
    )
    finite = np.isfinite(half) & (half > 0)
    if finite.any():
        ax.errorbar(
            x[finite],
            values[finite],
            yerr=half[finite],
            fmt="none",
            color=style[1],
            capsize=2,
            lw=1,
        )


def _monitoring(rows):
    cases = _groups(rows, "boundary", "length", "n", "arm", "epsilon")
    for obs in sorted(cases.values(), key=_first):
        row = obs[0]
        positive = sorted({_num(r, "kappa") for r in obs if _num(r, "kappa") > 0})
        chosen = min(positive, key=lambda k: abs(k - 32)) if positive else 0
        times = {float(r["time"]) for r in obs if r["schedule"] != "none"}
        at = 1.0 if 1.0 in times else max(times, default=max(float(r["time"]) for r in obs))
        subtitle = (
            f"{_sector(obs)}   ·   {_label(row['arm'], ARMS)}   ·   ε = {float(row['epsilon']):g}"
        )
        fig, axes, footer = _page("Monitoring during the coherent drive", subtitle)
        handles = []
        for j, (probe, title) in enumerate(PROBES):
            local = _select(obs, probe=probe)
            ax = axes[0, j]
            for (sched,), grp in _groups(local, "schedule").items():
                rate = 0 if sched == "none" else chosen
                curve = [r for r in grp if _num(r, "kappa") == rate and _num(r, "time") <= at]
                h = _trace(ax, curve, "loss", *_schedule(sched), halfwidth="loss_ci95")
                if h:
                    handles.append(h)
            _frame(ax, f"{title}  ·  κ = {chosen:g}", TIME, r"Target loss  $1-F_{\mathcal{T}}$")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
            _empty(ax)
            ax = axes[1, j]
            endpoint = [r for r in local if _num(r, "time") == at and _num(r, "kappa") > 0]
            matched = "kinetic" if probe == "gradient" else "shell"
            for sched in (matched, "joint"):
                style = _schedule(sched)
                points = _select(endpoint, schedule=sched)
                _points(ax, points, "scaled_slope", "scaled_slope_ci95", "o", style, style[0])
                _points(
                    ax,
                    points,
                    "window_scaled_slope",
                    "window_scaled_slope_ci95",
                    "^",
                    style,
                    style[0],
                )
            reference = _select(endpoint, schedule=matched)
            if probe == "gradient" and reference:
                target = _num(reference[0], "analytic_plateau")
                if np.isfinite(target):
                    ax.axhline(
                        target,
                        color=INK,
                        ls=":",
                        lw=1.3,
                        label=(
                            r"Fixed-size limit  $8p_n(L-1)/L$"
                            if row["boundary"] == "periodic"
                            else r"Fixed-size limit  $8p_n$"
                        ),
                    )
                    ax.legend(handles=[ax.lines[-1]], frameon=False, loc="best")
            if probe == "shell_defect" and row["arm"] in ("off", "h_off"):
                points = sorted(
                    (float(r["kappa"]), _num(r, "analytic_scaled_slope")) for r in reference
                )
                points = [(k, v) for k, v in points if np.isfinite(v)]
                if points:
                    (line,) = ax.plot(
                        *zip(*points, strict=True),
                        color=INK,
                        ls=":",
                        lw=1.3,
                        label=r"Hamiltonian off  $4p_n(1-e^{-\kappa t})$",
                    )
                    ax.legend(handles=[line], frameon=False, loc="best")
            if probe == "shell_defect" and row["arm"] not in ("off", "h_off"):
                points = sorted(
                    (float(r["kappa"]), _num(r, "finite_rate_linear_response")) for r in reference
                )
                points = [(k, val) for k, val in points if np.isfinite(val)]
                if points:
                    (guide,) = ax.plot(
                        *zip(*points, strict=True),
                        color=INK,
                        lw=1.0,
                        ls=":",
                        label="Shell only, linear response",
                    )
                    ax.legend(handles=[guide], frameon=False, loc="best")
            _frame(ax, f"{title}  ·  matched and joint checks", "Monitoring rate κ", SLOPE)
            if positive:
                ax.set_xticks(positive)
            _empty(ax)
        _legend(
            footer,
            handles,
            f"Circles show the derivative at t = {at:g}. Open triangles show finite-window slopes. "
            + _uncertainty(obs),
        )
        yield fig


def _bounds(rows):
    cases = _groups(rows, "length", "n", "boundary", "arm", "epsilon")
    for obs in sorted(cases.values(), key=_first):
        row = obs[0]
        subtitle = f"{_sector(obs)}   ·   {_label(row['arm'], ARMS)}   ·   ε = {row['epsilon']}"
        fig, axes, footer = _page("Deterministic bounds on the driven loss", subtitle, 1)
        handles = []
        for ax, probe, title in zip(
            axes.flat, ("kinetic", "potential"), ("Kinetic phase", "Potential defect"), strict=True
        ):
            series = _groups(_select(obs, probe=probe), "schedule", "kappa")
            for i, ((schedule, rate), curve) in enumerate(sorted(series.items())):
                curve = sorted(curve, key=lambda r: float(r["time"]))
                times = np.array([float(r["time"]) for r in curve])
                low = np.array([float(r["loss_lower"]) for r in curve])
                high = np.array([float(r["loss_upper"]) for r in curve])
                if np.any(high < low):
                    raise ValueError(f"{probe}: inverted deterministic loss bounds")
                label = f"{_schedule(schedule)[0]}, κ = {float(rate):g}"
                color = PALETTE[i % len(PALETTE)]
                ax.fill_between(times, low, high, color=color, alpha=0.18)
                (line,) = ax.plot(times, low, color=color, lw=1.55, ls="--", label=label)
                ax.plot(times, high, color=color, lw=1.55)
                handles.append(line)
            _frame(ax, title, TIME, r"Target loss  $1-F_{\mathcal{T}}$")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
            _empty(ax)
        _legend(
            footer, handles, "Dashed and solid edges give deterministic lower and upper bounds."
        )
        yield fig


def render(directory: Path) -> None:
    """Read available CSVs and write one PDF and preview PNG per experiment."""
    directory = Path(directory)
    with rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.usetex": False,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 10.5,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "xtick.color": INK,
            "ytick.color": INK,
            "legend.fontsize": 8,
            "axes.edgecolor": "#ABBDC6",
            "axes.labelpad": 4,
        }
    ):
        for stem, pages in (
            ("spin_preparation_deformation", _preparation),
            ("spin_shell_recovery", _recovery),
            ("spin_shell_monitoring", _monitoring),
        ):
            rows = _read(directory / f"{stem}.csv")
            figures = pages(rows) if rows else iter(())
            if stem == "spin_shell_recovery":
                figures = chain(
                    figures, _central_recovery(_read(directory / "spin_central_recovery.csv"))
                )
            if stem == "spin_shell_monitoring":
                optional = [
                    r
                    for r in _read(directory / "spin_central_bounds.csv")
                    if int(r["length"]) > 8 and r.get("status") == "bounded"
                ]
                figures = chain(figures, _bounds(optional))
            first = next(figures, None)
            if first is None:
                continue
            with TemporaryDirectory(prefix=".spin-figure-", dir=directory) as staging:
                folder = Path(staging)
                pdf_path, png_path = folder / f"{stem}.pdf", folder / f"{stem}.png"
                metadata = {"Title": stem.replace("_", " "), "CreationDate": None}
                with PdfPages(pdf_path, metadata=metadata) as pdf:
                    for index, fig in enumerate(chain((first,), figures)):
                        pdf.savefig(fig)
                        if index == 0:
                            fig.savefig(png_path, dpi=180)
                        fig.clear()
                pdf_path.replace(directory / pdf_path.name)
                png_path.replace(directory / png_path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)
