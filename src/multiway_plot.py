"""Development coverage by street and opponent count."""

import numpy as np
from matplotlib.figure import Figure
from src.multiway_audit import coverage


def plot_coverage(decisions):
    d = decisions.loc[decisions.street.ne("preflop") & decisions.n_active.ge(3)]
    streets = ["flop", "turn", "river"]
    counts = coverage(d).loc[streets, [3, 4]]
    fig = Figure(figsize=(10.4, 4.2))
    ax = fig.subplots()
    fig.subplots_adjust(left=0.11, right=0.95, top=0.72, bottom=0.18)
    fig.text(
        0.055,
        0.89,
        "How much multiway evidence reaches each street?",
        fontsize=16,
        weight="bold",
        color="#193047",
    )
    fig.text(
        0.055,
        0.79,
        "Development decisions with three or four live players, including the actor",
        color="#536679",
        fontsize=10,
    )
    y = np.arange(3)
    for n, shift, color in [(3, -0.17, "#08796f"), (4, 0.17, "#7651a2")]:
        bars = ax.barh(y + shift, counts[n], height=0.29, color=color, label=f"{n} players")
        ax.bar_label(bars, labels=[f"{x:,}" for x in counts[n]], padding=6, color="#193047")
    ax.set_yticks(y, [s.title() for s in streets])
    ax.invert_yaxis()
    ax.set_xlim(0, 1800)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e6e9ee")
    ax.tick_params(length=0, pad=6)
    ax.legend(loc="lower right", frameon=False)
    fig.text(
        0.11,
        0.035,
        "One hand can supply several decisions. The 22 four-player river decisions are a small sample.",
        color="#536679",
        fontsize=9,
    )
    return fig
