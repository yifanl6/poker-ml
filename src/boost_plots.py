"""Figures for a saved grouped XGBoost experiment. No refitting."""

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import pandas as pd

from src.boosting import OUT, TARGET, BET
from src.boost_analysis import SPECS, ALGORITHMS

TITLES = {TARGET:"Hero ahead after a bet", BET:"Opponent opens betting"}
COLORS = ["#006F86","#CC621C","#5E4696","#368454"]
LABELS = ["M1  Situation", "M2  + History", "M3  + Finances", "M4  + Deviations"]
INK = "#162E42"


def heading(fig, title, subtitle):
    fig.text(.065, .925, title, fontsize=18, weight="bold", color=INK)
    fig.text(.065, .867, subtitle, fontsize=11, color="#496072")


def style(ax):
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9FB0BB")
    ax.grid(axis="y", color="#e1e8ed")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9, length=0, pad=5, colors=INK)


def learning_chart(curves, fold=1, inner=1, depth=3):
    fig = Figure(figsize=(12.4,7.6))
    heading(fig, f"Learning curves at depth {depth}",
            f"Outer fold {fold}, inner fold {inner}    /    Log loss by boosting round    /    Dots mark the best inner validation round")
    axes = fig.subplots(2,4,sharey="row")
    fig.subplots_adjust(left=.085,right=.97,top=.75,bottom=.16,wspace=.17,hspace=.52)
    for i, target in enumerate(TITLES):
        for j, spec in enumerate(SPECS):
            ax = axes[i,j]
            c = curves.loc[(curves.target == target) & (curves.fold == fold) &
                           (curves.inner == inner) & (curves.depth == depth) & (curves.spec == spec)]
            best = c.loc[c.iteration == c.best].iloc[0]
            ax.plot(c.iteration,c.train_loss,color=COLORS[0],lw=2)
            ax.plot(c.iteration,c.validation_loss,color=COLORS[1],lw=2)
            ax.scatter(best.iteration,best.validation_loss,color=COLORS[1],s=28,zorder=3)
            ax.set_title(f"{spec}   /   round {int(best.iteration)}",loc="left",fontsize=11,color=INK)
            ax.xaxis.set_major_locator(MaxNLocator(4,integer=True))
            if j == 0:
                ax.set_ylabel(TITLES[target],fontsize=10)
            style(ax)
    fig.legend([Line2D([],[],color=c) for c in COLORS[:2]],["Training","Inner validation"],
               frameon=False,loc="lower center",ncol=2,bbox_to_anchor=(.5,.036))
    return fig


def depth_chart(scores):
    fig = Figure(figsize=(12,6.4))
    heading(fig, "How does tree depth affect prediction?",
            "Pooled out-of-fold log loss    /    Lower is better    /    Each panel uses its own vertical scale")
    axes = fig.subplots(1,2)
    fig.subplots_adjust(left=.085,right=.96,top=.735,bottom=.195,wspace=.26)
    for ax, target in zip(axes, TITLES):
        data = scores.loc[scores.target.eq(target)].set_index("model")
        for j, spec in enumerate(SPECS):
            y = data.loc[[f"{alg}_{spec}" for alg in ALGORITHMS],"log_loss"]
            ax.plot(range(5),y,marker=["o","s","^","D"][j],ms=5,label=LABELS[j],
                    lw=1.8, color=COLORS[j],markerfacecolor="white",linestyle=["-","--","-.",":"][j])
        ax.set_xticks(range(5),["Logistic","Depth 1","Depth 2","Depth 3","Depth 4"])
        ax.set_title(TITLES[target],loc="left",color=INK,pad=12,weight="bold")
        ax.set_ylabel("Log loss")
        ax.ticklabel_format(axis="y", useOffset=False)
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,.035))
    return fig


def importance_chart(importance):
    fig = Figure(figsize=(13,7.5))
    heading(fig, "Financial and deviation features in M4",
            "Depth 3    /    Held-out importance    /    Positive permutation loss means shuffling made predictions worse")
    axes = fig.subplots(2,2,sharey="row")
    fig.subplots_adjust(left=.24,right=.965,top=.765,bottom=.11,wspace=.15,hspace=.45)
    for i, target in enumerate(TITLES):
        frame = importance.loc[importance.target.eq(target)]
        earlier = frame.loc[frame.spec.eq("M2"), "feature"]
        subset = frame.loc[frame.spec.eq("M4") & ~frame.feature.isin(earlier)].sort_values("mean_abs_shap")
        for j, (col, title) in enumerate([("permutation_loss","Increase in log loss"),
                                          ("mean_abs_shap","Mean absolute SHAP in log odds")]):
            ax = axes[i,j]
            ax.barh(subset.feature,subset[col], color=COLORS[j], height=.66)
            ax.axvline(0,color=INK,lw=.7)
            ax.set_title(f"{TITLES[target]}   /   {title}" if not j else title,fontsize=10,loc="left",color=INK,pad=9)
            style(ax)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y",labelsize=8)
            ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.text(.065,.025,"SHAP magnitude describes the model’s reliance on a feature. It does not measure whether the feature improves predictions.",color=INK,fontsize=10)
    return fig


def save_plots(output=OUT):
    for name, source, chart in [("learning","curves",learning_chart),("depth","metrics",depth_chart),
                                ("importance","importance",importance_chart)]:
        fig = chart(pd.read_csv(output / f"{source}.csv"))
        fig.savefig(output / f"{name}.png", dpi=155)


if __name__ == "__main__":
    save_plots()
