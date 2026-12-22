"""Calibration diagnostics for notebook 16."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, MaxNLocator

from src.calibration_report import LABELS, NAMES, OUT, METHODS

COLORS = {"GRU": "#182f49", "temperature": "#007970", "platt": "#824aa0",
          "isotonic": "#bd501e"}


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(color="#e3e9ee", lw=.7)


def reliability_plot(bins):
    fig = Figure(figsize=(11, 6.4))
    grid = fig.subplots(2, 2, sharex=True, sharey="row", gridspec_kw={"height_ratios":[3, 1]})
    fig.subplots_adjust(left=.085, right=.97, top=.80, bottom=.12, hspace=.09, wspace=.12)
    fig.suptitle("How often did the predicted outcome occur?", y=.98, weight="bold", fontsize=16)
    for j, (t, label) in enumerate(LABELS.items()):
        ax, sub = grid[:,j]
        ax.set_title(label, loc="left", weight="bold", pad=10)
        ax.plot([0,1], [0,1], "--", color="#8493a4", lw=1.25)
        for i, method in enumerate(METHODS):
            part = bins.loc[bins.target.eq(t) & bins.model.eq(method)].sort_values("bin")
            ok = part.n.ge(30)
            color = COLORS[method]
            ax.plot(part.predicted, part.observed.where(ok), color=color,
                    label=NAMES[method], marker="os^D"[i], mfc="white", ms=5, lw=1.5)
            ax.scatter(part.predicted[~ok], part.observed[~ok], color=color, marker="x", s=24)
            sub.bar((part.bin+.5)/10 + (i-1.5)*.021, part.n/part.n.sum(),
                    width=.020, color=color)
        ax.set_ylim(-.03, 1.03)
        sub.set_xlim(-.015, 1.015)
        sub.set_xticks(np.linspace(0,1,6))
        sub.set_xlabel("Mean predicted probability")
        for panel in [ax, sub]:
            style(panel)
            panel.yaxis.set_major_formatter(PercentFormatter(1, 0))
            panel.xaxis.set_major_formatter(PercentFormatter(1, 0))
    grid[0,0].set_ylabel("Observed frequency")
    grid[1,0].set_ylabel("Share of decisions")
    fig.legend(*grid[0,0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5,.935), ncol=4, frameon=False)
    fig.text(.085,.015,"Above the diagonal means underprediction. Crosses indicate fewer than 30 decisions in a bin.",
             color="#455b70", fontsize=9)
    return fig


def gain_plot(gains):
    fig = Figure(figsize=(11.5, 4.7))
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=.235, right=.97, top=.72, bottom=.17, wspace=.19)
    fig.suptitle("Does recalibration improve the original GRU?", weight="bold", fontsize=16, y=.96)
    fig.text(.5,.815,"Positive favors recalibration   ·   Paired 95% intervals across recording families",
             ha="center", color="#455b70")
    tasks = [(t, m) for t in LABELS for m in METHODS[1:]]
    y = [6,5,4,2.6,1.6,.6]
    for ax, metric, title in zip(axes, ["log_loss", "brier", "auc"],
                                 ["Log loss reduction", "Brier reduction", "AUC increase"]):
        part = gains[gains.metric.eq(metric)].set_index(["target","candidate"])
        style(ax)
        ax.axvline(0, ls="--", lw=1, color="#536475")
        ax.set_title(title, pad=10, fontsize=11, weight="bold")
        for pos, key in zip(y, tasks):
            r = part.loc[key]
            ax.hlines(pos, r.low, r.high, color=COLORS[key[1]], lw=2.4)
            ax.scatter(r.gain, pos, c=COLORS[key[1]], s=38, zorder=3)
        ax.set_yticks(y, [("Bet" if t == "target_bet" else "Hero") + "  ·  " + NAMES[m]
                          for t,m in tasks])
        ax.set_ylim(.1,6.5)
        ax.axhline(3.3, color="#b5c4d0", lw=.8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    fig.text(.05,.035,"Bet measures whether the opponent opens. Hero measures whether hero leads when facing a bet.",
             color="#455b70", fontsize=9)
    return fig


def bias_plot(table):
    fig = Figure(figsize=(11.5, 6.9))
    axes = fig.subplots(1, 2, sharex=True)
    fig.subplots_adjust(left=.19, right=.97, top=.8, bottom=.13, wspace=.74)
    fig.suptitle("Where does the original GRU miss the observed rate?", y=.97,
                 fontsize=15, weight="bold")
    fig.text(.5,.88,"Mean forecast minus observed rate   ·   Points to the right of zero indicate overprediction",
             ha="center", color="#455b70")
    short = {"Opponent position":"Position", "Pot in BB":"Pot (BB)", "Opening size":"Bet"}
    for ax, (t, label) in zip(axes, LABELS.items()):
        d = table[table.target.eq(t) & table.model.eq("GRU") &
                  ~table.dimension.isin(["Opponent seat","Opportunity"])].reset_index(drop=True)
        style(ax)
        ax.set_title(label, loc="left", pad=10, weight="bold")
        ax.axvline(0, color="#536475", lw=1.1, ls="--")
        labels = []
        for i, r in d.iterrows():
            color = "#007970" if r.bias < 0 else "#bd501e"
            ax.hlines(i, 100*r.bias_low, 100*r.bias_high, color=color, lw=2)
            ax.scatter(100*r.bias, i, s=32, color=color, zorder=3)
            if i and r.dimension != d.dimension.iloc[i-1]:
                ax.axhline(i-.5, color="#b5c4d0", lw=.9)
            labels.append(f"{short.get(r.dimension, r.dimension)} · {r.level}   ({r.n:,})")
        ax.set_yticks(range(len(d)), labels)
        ax.invert_yaxis()
        ax.set_xlabel("Gap in percentage points")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.text(.055,.025,"Counts in parentheses   ·   Pointwise 95% family intervals   ·   Bet size is visible only after the opponent opens.",
             color="#455b70", fontsize=9)
    return fig


def save_plot(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=125, bbox_inches="tight", pad_inches=.13)
    return path
