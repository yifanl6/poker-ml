"""Plots for the current-hand GRU sensitivity analysis."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from src.interpretation_report import LABELS, NAMES, OUT

TEAL, BLUE, RUST = "#00796b", "#395ca6", "#b14728"


def bars(ax, values, labels, title, color, errors=None):
    y = np.arange(len(values))
    ax.barh(y, values, height=.62, color=color, xerr=errors,
            error_kw={"ecolor":"#172337", "capsize":3, "lw":1.2})
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8ed")
    ax.axvline(0, color="#778592", lw=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_title(title, loc="left", fontweight="bold", pad=12)


def feature_plot(table):
    fig = Figure(figsize=(11, 7.2), layout="constrained")
    axes = fig.subplots(2, 2)
    for pair, (t, label) in zip(axes, LABELS.items()):
        rows = table[table.target.eq(t)].nlargest(6, "permutation")
        p = rows.permutation
        labels = rows.feature.map(NAMES)
        bars(pair[0], p, labels, label, TEAL, [p-rows.low, rows.high-p])
        pair[0].set_xlabel("Increase in log loss after permutation")
        bars(pair[1], rows.mean_abs_ig, labels, label, BLUE)
        pair[1].xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        pair[1].set_xlabel("Mean absolute probability contribution")
    fig.suptitle("Six leading inputs by permutation effect   ·   95% family intervals at left",
                 fontsize=14)
    return fig


def street_plot(table):
    fig = Figure(figsize=(11, 3.7), layout="constrained")
    cols = ["preflop","flop","turn","river"]
    for ax, (t, label) in zip(fig.subplots(1,2), LABELS.items()):
        part = table[table.target.eq(t)]
        counts = part[part.removed.eq("all")].set_index("street").n
        grid = part.pivot(index="street", columns="removed", values="loss_change").loc[cols[1:],cols]
        scale = np.nanmax(np.abs(grid.values))
        ax.imshow(grid, cmap="BrBG", vmin=-scale, vmax=scale, aspect="auto")
        for i, j in np.ndindex(grid.shape):
            val = grid.iloc[i,j]
            text = f"{val:+.4f}" if np.isfinite(val) else "—"
            if abs(val) < .00005:
                text = "≈ 0"
            ax.text(j, i, text, ha="center", va="center",
                    color="white" if abs(val) > scale*.55 else "#172337")
        ax.set_title(label, fontweight="bold", pad=10)
        ax.set_xticks(range(4), [s.title() for s in cols])
        ax.set_yticks(range(3), [f"{s.title()}\n{counts[s]:,}" for s in grid.index])
        ax.set_xlabel("Street removed")
        ax.set_ylabel("Decision street")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
    fig.suptitle("Change in log loss   ·   Teal means worse   ·   Each panel has its own scale",
                 fontsize=14)
    return fig


def hand_plot(row, history):
    labels = [f"{r.position:02}   {r.event_street.title()}  ·  {r.role} {r.kind}"
              for r in history.itertuples()]
    fig = Figure(figsize=(11, 1.8+.31*len(history)), layout="constrained")
    axes = fig.subplots(1,2,sharex=True)
    for ax, metric, title in zip(axes, ["ig", "shift"],
                                 ["Integrated gradients", "Original minus deletion forecast"]):
        values = history[metric]*100
        bars(ax, values, labels if ax is axes[0] else [""]*len(labels), title,
             np.where(values>=0, TEAL, RUST))
        ax.set_xlabel("Percentage points")
    fig.suptitle(f"Hand {row.hand_id}   ·   Before action {row.action_no}   ·   "
                 f"Opponent bet forecast {row.probability:.1%}", fontsize=14)
    return fig


def save_plot(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=125, bbox_inches="tight", pad_inches=.15)
    return path
