"""Compare the frozen M1 and recalibrated baseline predictions before refitting."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from src.grouped_cv import OUTPUT, TARGET, KEY
from src.cv_analysis import improvements

DEST = OUTPUT.parent / "diagnostics"
COLORS = {"recalibrated": "#c15b2b", "M1": "#126288"}
LABELS = {"recalibrated": "Recalibrated baseline", "M1": "M1"}
INK = "#192f40"


def loss_differences(oof):
    frame = oof.copy()
    for name in COLORS:
        p = frame[name].clip(1e-15, 1 - 1e-15)
        frame["loss_" + name] = -np.where(frame[TARGET], np.log(p), np.log1p(-p))
    frame["delta"] = frame.loss_M1 - frame.loss_recalibrated
    return frame


def tail_analysis(delta):
    rows = []
    for k in [1, 5, 10, *[round(len(delta)*p) for p in (.01, .05, .10)]]:
        worse = delta.nlargest(k).sum()
        better = -delta.nsmallest(k).sum()
        rows.append(dict(per_tail=k, fraction=k/len(delta), extra=worse, saved=better,
                         share_of_positive_loss=worse/delta[delta > 0].sum(),
                         mean_after_trimming_both=(delta.sum()-worse+better)/(len(delta)-2*k)))
    return pd.DataFrame(rows)


def reliability(oof, draws=5000):
    """Pointwise intervals from the same resampled recording families for both curves."""
    groups, labels = pd.factorize(oof.family, sort=True)
    n = len(labels)
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws)
    rows = []
    for name in COLORS:
        bins = np.minimum((oof[name]*10).astype(int), 9)
        for i in sorted(bins.unique()):
            part = oof.loc[bins == i]
            ids = groups[bins == i]
            counts = weights @ np.bincount(ids, minlength=n)
            wins = weights @ np.bincount(ids, weights=part[TARGET], minlength=n)
            lo, hi = np.quantile(wins[counts > 0]/counts[counts > 0], [.025, .975])
            rows.append(dict(model=name, bin=i, n=len(part), predicted=part[name].mean(),
                             observed=part[TARGET].mean(), low=lo, high=hi))
    return pd.DataFrame(rows)


def canvas(title, subtitle, width=11.4):
    fig = Figure(figsize=(width, 6.2), facecolor="white")
    fig.text(.07, .911, title, fontsize=19, weight="bold", color=INK)
    fig.text(.07, .85, subtitle, fontsize=11, color="#486173")
    return fig


def finish(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe7ed", linewidth=.7)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#aebdc7")
    ax.tick_params(colors=INK, length=0, pad=6)


def calibration_chart(table):
    fig = canvas("Where do the probabilities match the outcomes?",
                 "The diagonal marks perfect calibration. Points below it overestimate the chance of leading.")
    ax = fig.add_axes([.10,.18,.52,.60])
    ax.plot([0,1],[0,1],ls="--",color="#738797",linewidth=1.1)
    counts = fig.add_axes([.71,.18,.25,.52])
    for j,(name,color) in enumerate(COLORS.items()):
        g = table.loc[table.model.eq(name)]
        ax.vlines(g.predicted, g.low, g.high, color=color, alpha=.65, lw=1.6)
        ax.plot(g.predicted,g.observed,marker=["o","s"][j],ms=5,color=color,
                lw=2, label=LABELS[name])
        counts.barh(g.bin + (j-.5)*.36, g.n, height=.33, color=color)
    ax.set(xlim=(-.01,1.02),ylim=(-.01,1.02),xlabel="Mean predicted probability",
           ylabel="Observed fraction ahead")
    ax.legend(loc="upper left", frameon=False)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    counts.set_yticks(range(10),[f"{i*10}–{(i+1)*10}%" for i in range(10)])
    counts.invert_yaxis()
    counts.set_title("Decisions per bin", loc="left", fontsize=12, pad=14, color=INK)
    for a in [ax, counts]:
        finish(a)
    fig.text(.07,.04,"Whiskers show pointwise 95% bootstrap intervals for the observed rate, resampling recording families.",color=INK)
    return fig


def probability_chart(frame):
    fig = canvas("How often does each model predict a high probability?",
                 f"{len(frame):,} out-of-fold decisions grouped into identical five-percentage-point bins.")
    axes = fig.subplots(1,3,sharey=True)
    fig.subplots_adjust(left=.085,right=.97,bottom=.21,top=.69,wspace=.12)
    for ax, title, part in zip(axes, ["All decisions","Hero ahead","Behind or tied"],
                               [frame,frame[frame[TARGET].eq(1)],frame[frame[TARGET].eq(0)]]):
        for j,(name,color) in enumerate(COLORS.items()):
            y,edges = np.histogram(part[name], bins=np.linspace(0,1,21))
            ax.bar(edges[:-1]+.025+(j-.5)*.022,y/len(part),width=.021,
                   color=color,label=LABELS[name])
        ax.set(xlim=(0,1),xticks=[0,.25,.5,.75,1])
        ax.set_title(f"{title}  ·  {len(part):,}",fontsize=12,color=INK,loc="left",pad=12)
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        finish(ax)
    axes[0].set_ylabel("Share of decisions in panel")
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,frameon=False,
               loc="center",bbox_to_anchor=(.5,.12))
    fig.text(.07,.034,"The horizontal axis shows the predicted probability that the hero is ahead. Each model totals 100% within each panel.",color=INK)
    return fig


def loss_chart(delta, tails):
    fig = canvas("Which decisions account for the log loss gap?",
                 "Each difference is M1 loss minus recalibrated loss. Negative values favor M1.")
    ax = fig.add_axes([.09,.23,.50,.54])
    edges = np.arange(np.floor(delta.min()/.04), np.ceil(delta.max()/.04)+1)*.04
    y,edges = np.histogram(delta,bins=edges)
    ax.bar(edges[:-1],y,width=.039,align="edge",
           color=np.where(edges[:-1]<0,COLORS["M1"], COLORS["recalibrated"]))
    ax.axvline(0,color=INK,lw=.8)
    ax.set(ylabel="Decisions",xlabel="Individual log loss difference")
    finish(ax)
    ax.text(.03,.90,f"M1 lower loss\n{(delta<0).mean():.1%}",transform=ax.transAxes,
            color=COLORS["M1"],weight="bold")
    ax.text(.97,.90,f"M1 higher loss\n{(delta>0).mean():.1%}",ha="right",transform=ax.transAxes,
            color=COLORS["recalibrated"],weight="bold")
    right = fig.add_axes([.69,.23,.27,.49])
    values = [delta.mean(), *tails.mean_after_trimming_both.iloc[[2,3,4,5]]]
    right.barh(range(5), values, color=[COLORS["M1" if v < 0 else "recalibrated"] for v in values], height=.56)
    right.set_yticks(range(5),["None","10 rows","1%","5%","10%"])
    right.invert_yaxis()
    right.axvline(0,color=INK,lw=.9)
    right.set_title("Trim from each tail",loc="left",color=INK,pad=12,fontsize=12)
    right.set_xlabel("Remaining mean difference")
    right.set_xticks([-.002,0,.002])
    finish(right)
    fig.text(.07,.085,f"All decisions     Mean {delta.mean():+.5f}      Median {delta.median():+.5f}",weight="bold",color=INK)
    fig.text(.07,.035,"Trimming removes equally many gains and losses by rank. It is a sensitivity check. All decisions remain in the evaluation.",color=INK)
    return fig


def run():
    DEST.mkdir(exist_ok=True)
    frozen = pd.read_csv(OUTPUT/"oof.csv", dtype={"family":str,"source_folder":str})
    if frozen.duplicated(KEY).any() or len(frozen) != 5278:
        raise ValueError("Expected the complete development OOF file")
    frame = loss_differences(frozen)
    curves = reliability(frame)
    tails = tail_analysis(frame.delta)
    gains = improvements(frame)
    gains = gains.loc[gains.reference.eq("recalibrated") & gains.candidate.eq("M1")]
    for name, table in {"loss_by_decision": frame, "tails": tails, "calibration": curves,
                        "paired_gains": gains}.items():
        table.to_csv(DEST/f"{name}.csv",index=False)
    for name, fig in [("01_calibration",calibration_chart(curves)),
                      ("02_probabilities",probability_chart(frame)),
                      ("03_loss_differences",loss_chart(frame.delta,tails))]:
        fig.savefig(DEST/f"{name}.png",dpi=155)
    print(tails.to_string(index=False),gains.to_string(index=False),sep="\n")


if __name__ == "__main__":
    run()
