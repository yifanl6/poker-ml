"""Diagnostics for held-out response probabilities."""

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np

from src.multiway import MOVES

BLUE, ORANGE, INK = "#086780", "#bf512f", "#243548"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b1bfca")
    ax.tick_params(colors=INK)
    ax.set_axisbelow(True)
    ax.grid(color="#e4e9ed", lw=0.8)


def calibration_plot(bins):
    fig = Figure(figsize=(11, 3.2), layout="constrained")
    axes = fig.subplots(1, 5, sharey=True)
    for ax, a in zip(axes, MOVES, strict=True):
        style(ax)
        ax.plot([0, 1], [0, 1], "--", color="#98a7b1", lw=1)
        for name, color, marker in [("Frequency", ORANGE, "s"), ("Response", BLUE, "o")]:
            rows = bins.loc[(bins.action == a) & (bins.model == name)]
            ax.scatter(
                rows.forecast,
                rows.observed,
                s=10 + 65 * np.sqrt(rows["count"] / rows["count"].max()),
                color=color,
                edgecolor="white",
                lw=0.5,
                marker=marker,
                label=name,
            )
        ax.set(
            xlim=(-0.04, 1.04),
            ylim=(-0.04, 1.04),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.25, 0.5, 0.75, 1],
            title=a.title(),
        )
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylabel("Observed frequency")
    axes[3].legend(loc="upper left", frameon=False, fontsize=8, handletextpad=0.25)
    fig.supxlabel("Mean predicted probability within each bin", fontsize=10)
    fig.suptitle("Calibration when each action is legal", color=INK, fontweight="bold")
    return fig


def gain_plot(scores):
    fig = Figure(figsize=(9, 4.5), layout="constrained")
    ax = fig.subplots()
    style(ax)
    groups = [
        "All decisions",
        "Preflop",
        "Heads-up postflop",
        "Multiway postflop",
        "Multiway unopened",
        "Multiway facing bet",
        "Multiway facing raise",
        "Facing all-in",
    ]
    rows = scores.xs("log_loss", level="metric").loc[groups]
    ax.axvline(0, color="#737f8d", lw=1.3)
    for i, r in enumerate(rows.itertuples()):
        color = BLUE if r.gain >= 0 else ORANGE
        ax.plot([r.low, r.high], [i, i], color=color, lw=2)
        ax.scatter(r.gain, i, color=color, s=48, zorder=3, edgecolor="white")
    ax.set_yticks(range(len(rows)), [f"{s}   ({n:,})" for s, n in zip(rows.index, rows.decisions)])
    ax.invert_yaxis()
    ax.set_xlabel("Log loss reduction relative to frequency  (positive favors response)")
    ax.set_title(
        "Response model versus contextual frequencies · 95% paired intervals",
        color=INK,
        fontweight="bold",
        pad=12,
    )
    return fig
