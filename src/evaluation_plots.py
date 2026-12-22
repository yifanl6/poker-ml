"""Show the uncertainty and spread of the development comparisons in notebook 17."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from src.final_evaluation import LABEL, NAMES, OUT, TASKS

INK, BLUE, ORANGE = "#152d43", "#007871", "#b14924"


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=9, colors=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e0e8ec")
    ax.axvline(0, ls="--", color="#698194", lw=1)
    ax.xaxis.set_major_locator(MaxNLocator(4))


def comparison_plot(gains):
    fig = Figure(figsize=(11.6,4.7))
    axes = fig.subplots(1,3,sharey=True)
    fig.subplots_adjust(left=.265, right=.975, bottom=.17, top=.72, wspace=.2)
    fig.suptitle("How much does the GRU improve on each benchmark?", fontsize=16,
                 color=INK, weight="bold", y=.96)
    fig.text(.5,.82,"Development forecasts   ·   Paired 95% family intervals   ·   Positive favors the GRU",
             ha="center", color=INK)
    points = [5.2,4.2,2.7,1.7,.7]
    for ax, metric, title in zip(axes, ["log_loss","brier","auc"],
                                 ["Log loss reduction","Brier reduction","AUC increase"]):
        style(ax)
        subset = gains[gains.metric.eq(metric)]
        labels = []
        for y, r in zip(points, subset.itertuples(), strict=True):
            color = BLUE if r.target == TASKS[0] else ORANGE
            ax.hlines(y,r.low,r.high,color=color,lw=2.5)
            ax.scatter(r.gain,y,s=42,color=color,zorder=3)
            task = "Bet" if r.target == TASKS[0] else "Hero"
            labels.append(f"{task}  ·  {NAMES[r.control]}")
        ax.set_title(title,loc="left",weight="bold",color=INK,fontsize=11,pad=10)
        ax.set_yticks(points,labels)
        ax.set_ylim(.15,5.8)
        ax.axhline(3.45, color="#d1dde5")
    fig.text(.04,.035,"Bet measures whether the opponent opens. Hero measures a strict current lead when facing a bet.",
             fontsize=9,color=INK)
    return fig


def family_plot(stability):
    fig = Figure(figsize=(11,4.9))
    axes = fig.subplots(1,2,sharex=True,sharey=True)
    fig.subplots_adjust(left=.085,right=.975,top=.72,bottom=.2,wspace=.12)
    fig.suptitle("How consistent is the log loss gain over XGBoost?", fontsize=16,
                 color=INK, weight="bold", y=.965)
    fig.text(.5,.83,"Each dot represents a recording family   ·   Sorted independently within each task",
             ha="center",color=INK)
    compare = stability[stability.dimension.eq("family") & stability.control.str.startswith("XGB")]
    for t, ax in zip(TASKS,axes):
        d = compare[compare.target.eq(t)].sort_values("gain")
        style(ax)
        ax.scatter(d.gain, np.arange(len(d)), s=18, c=np.where(d.gain>0,BLUE,ORANGE))
        ax.set_title(f"{LABEL[t]}   ·   {(d.gain>0).sum()} of {len(d)} favor the GRU",
                     loc="left",fontsize=11,weight="bold",color=INK,pad=10)
        ax.set_yticks([])
        ax.set_xlabel("XGBoost loss minus GRU loss",color=INK)
    fig.text(.085,.04,"Orange favors XGBoost. Teal favors the GRU. The pooled estimates weight each decision equally.",
             color=INK,fontsize=9)
    return fig


def save_plot(fig, name):
    path = OUT / f"development_{name}.png"
    fig.savefig(path, dpi=125, bbox_inches="tight", pad_inches=.15)
    return path
