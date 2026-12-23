"""Show observed-action evidence and changes in exact-holding log loss."""

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.colors import TwoSlopeNorm
from src.ranges import RANKS, OUT


def range_matrix(frame):
    """Suit-equivalent classes, adjusted for the number of unblocked combinations."""
    data = frame.groupby("hand_class").probability.agg(["sum", "size"])
    ratio = data["sum"] * len(frame) / data["size"]
    result = np.full((13, 13), np.nan)
    for name, value in ratio.items():
        i, j = RANKS.index(name[0]), RANKS.index(name[1])
        if name.endswith("o"):
            i, j = j, i
        result[i, j] = value
    return result


def range_plot(ranges, titles):
    fig = Figure(figsize=(11, 6.2))
    axes = fig.subplots(1, len(titles), squeeze=False)[0]
    fig.subplots_adjust(left=0.055, right=0.88, bottom=0.16, top=0.79, wspace=0.2)
    fig.suptitle("Which holdings became more likely on the flop?", weight="bold", fontsize=16, y=0.97)
    fig.text(
        0.5,
        0.89,
        "Hand 100_3   ·   Hero holds 2♥ K♣   ·   Board 3♦ 6♥ 9♦   ·   Before action 15",
        ha="center",
        color="#40536b",
        fontsize=11,
    )
    cmap = colormaps["BrBG"].with_extremes(bad="#dbe2e8")
    for ax, (seat, title) in zip(axes, titles.items(), strict=True):
        values = np.log2(range_matrix(ranges[seat]))
        im = ax.imshow(values, norm=TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3), cmap=cmap)
        ax.set_xticks(range(13), list(RANKS))
        ax.set_yticks(range(13), list(RANKS))
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=9)
        ax.set_title(title, weight="bold", fontsize=11, pad=12)
        ax.spines[:].set_visible(False)
        for i in range(13):
            ax.text(
                i,
                i,
                RANKS[i] * 2,
                ha="center",
                va="center",
                fontsize=7,
                color="white" if abs(values[i, i]) > 1.6 else "#182f43",
            )
    bar = fig.colorbar(im, cax=fig.add_axes([0.91, 0.2, 0.015, 0.55]), extend="both", ticks=range(-3, 4))
    bar.ax.set_yticklabels(["⅛×", "¼×", "½×", "1×", "2×", "4×", "8×"])
    bar.outline.set_visible(False)
    fig.text(
        0.055,
        0.085,
        "Each cell compares class probability with a uniform draw from the 1,081 legal pairs. Teal means more likely.",
        fontsize=9,
        color="#40536b",
    )
    fig.text(
        0.055,
        0.039,
        "Pairs run diagonally. Suited hands sit above the diagonal and offsuit hands below it. Colors saturate beyond ⅛× and 8×.",
        fontsize=9,
        color="#40536b",
    )
    return fig


def gain_plot(gains):
    fig = Figure(figsize=(10, 4.1))
    ax = fig.subplots()
    fig.subplots_adjust(left=0.205, right=0.95, bottom=0.21, top=0.75)
    fig.suptitle(
        "What did postflop actions add to the preflop range?", weight="bold", y=0.95, fontsize=15
    )
    names = ["Flop", "Turn", "River", "Heads-up postflop", "Multiway postflop"]
    data = (
        gains[(gains.baseline == "preflop_only") & (gains.metric == "log_loss")]
        .set_index("group")
        .loc[names]
    )
    ax.axvline(0, ls="--", lw=1, color="#43586d")
    for i, r in enumerate(data.itertuples()):
        color = "#007569" if i < 3 else "#71519e"
        ax.hlines(i, r.low, r.high, color=color, lw=2.3)
        ax.scatter(r.gain, i, s=40, zorder=3, c=color)
        ax.text(r.high + 0.005, i, f"{r.gain:+.4f}", va="center", fontsize=9)
    ax.axhline(2.5, color="#dce3e8")
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(4.5, -0.5)
    ax.set_xlim(min(-0.005, data.low.min() - 0.01), data.high.max() * 1.25)
    ax.grid(axis="x", color="#e6ebee")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel("Mean reduction in log loss per decision (nats)")
    fig.text(
        0.5,
        0.825,
        "Development folds   ·   Paired 95% family intervals   ·   Positive favors the full history",
        ha="center",
        color="#40536b",
        fontsize=10,
    )
    return fig


def save_plot(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=125, bbox_inches="tight", pad_inches=0.14)
    return path
