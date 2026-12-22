"""Charts for notebook 14, using only saved inputs and out-of-fold results."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from src.cross_hand_analysis import TITLES, BET, TARGET

INK, SUB, TEAL, ORANGE = "#18324b", "#52677a", "#00756f", "#b54b16"


def heading(fig, title, subtitle):
    fig.text(.055, .91, title, fontsize=17, weight="bold", color=INK)
    fig.text(.055, .838, subtitle, fontsize=10.5, color=SUB)


def clean(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=9, colors=INK)
    ax.set_axisbelow(True)


def timeline(history, index):
    """Follow the player across rotating seats up to the forecast hand."""
    now = history.players.iloc[history.current[index]]
    d = history.previous(index)
    if d.empty:
        raise ValueError("Choose a decision with at least one earlier hand")
    x = np.arange(len(d))
    fig = Figure(figsize=(12,5.9))
    heading(fig, f"{now.player} before hand {now.hand_id}",
            f"{len(d)} completed hands in recording {now.source_folder}    /    Current seat {now.seat}    /    Earlier hands run left to right")
    top, bottom = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios":[3,1.3]})
    fig.subplots_adjust(left=.145, right=.96, top=.74, bottom=.19, hspace=.16)
    top.axhline(0, color="#94a9b4", lw=1.0)
    top.axhline(-10, ls="--", lw=1, color="#c88867")
    top.grid(axis="y", color="#e5edf1")
    top.bar(x, d.profit_bb, width=.63, color=np.where(d.profit_bb < 0, ORANGE, TEAL))
    top.scatter(x[d.profit_bb == 0], np.zeros((d.profit_bb == 0).sum()), s=11, color="#94a9b4")
    top.set_ylabel("Profit in BB", color=INK)
    top.yaxis.set_major_locator(MaxNLocator(6))
    top.margins(y=.18)
    top.text(.005, -10, "−10 BB", transform=top.get_yaxis_transform(), ha="left",
             va="bottom", color=ORANGE, fontsize=9)
    for i, amount in enumerate(d.profit_bb):
        if abs(amount) >= 10:
            top.annotate(f"{amount:+.2f}", (i,amount), ha="center",
                         xytext=(0,5 if amount>0 else -13), textcoords="offset points",
                         color=TEAL if amount>0 else ORANGE, fontsize=9, weight="bold")
    for j, col in enumerate(["vpip","pfr","aggressive"]):
        bottom.scatter(x, [-j]*len(d), marker="s", s=100,
                       c=np.where(d[col]>0, TEAL, "#e3ebef"))
    bottom.set_yticks([0,-1,-2], ["Entered voluntarily","Raised preflop","Bet or raised postflop"])
    bottom.set_ylim(-2.55,.6)
    bottom.set_xticks(x, [f"{h}\n{s}" for h,s in zip(d.hand,d.seat)])
    bottom.set_xlim(-.6,len(d)-.4)
    for ax in (top,bottom):
        clean(ax)
    fig.text(.145,.039,"The two rows below the grid show hand number and seat. A green square means the action occurred.",
             fontsize=10, color=SUB)
    return fig


def comparison_plot(gains):
    fig = Figure(figsize=(12.6,5.9))
    heading(fig, "Does opponent history improve predictions?",
            "Positive favors ordered history    /    95% paired recording-family intervals    /    Separate horizontal scale for each metric")
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=.218, right=.973, top=.705, bottom=.205, wspace=.26)
    labels = {"GRU":"current hand only", "shuffled":"shuffled history", "behavior":"actions only"}
    rows = [(t,k) for t in TITLES for k in labels]
    ys = [6,5,4,2.7,1.7,.7]
    for ax, metric, title in zip(axes, ["log_loss","brier","auc"],
                                  ["Log loss reduction","Brier reduction","AUC increase"]):
        sub = gains.loc[gains.candidate.eq("ordered") & gains.metric.eq(metric)].set_index(["target","reference"])
        ax.axvline(0,color="#647e90",ls="--",lw=1)
        for y, key in zip(ys,rows):
            r = sub.loc[key]
            color = TEAL if key[0] == BET else ORANGE
            ax.hlines(y,r.low,r.high,color=color,lw=2.3)
            ax.scatter(r.gain,y,color=color,s=38,zorder=3)
        ax.set_yticks(ys,[("Bet" if t == BET else "Lead") + " vs " + labels[key] for t,key in rows])
        ax.set_ylim(.1,6.6)
        ax.axhline(3.35,color="#d5e0e5")
        ax.grid(axis="x",color="#e5edf1")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.ticklabel_format(axis="x",style="plain",useOffset=False)
        ax.set_title(title,loc="left",color=INK,fontsize=12,weight="bold",pad=12)
        clean(ax)
    fig.text(.055,.085,"Bet measures the opponent’s opening choice. Lead measures hero’s current advantage facing a bet.",
             color=SUB,fontsize=10)
    fig.text(.055,.037,"Actions only keeps ordered betting summaries and removes the three profit channels.",color=SUB,fontsize=10)
    return fig


def outcome_plot(gaps):
    d = gaps.loc[gaps.population.eq("Human") & gaps.unit.eq("first")].set_index(["target","outcome"])
    fig = Figure(figsize=(11.9,5.6))
    heading(fig, "What changes after a large result?",
            "Human opponents    /    First eligible decision per player-hand    /    Difference from smaller results in percentage points")
    axes = fig.subplots(1,2,sharex=True)
    fig.subplots_adjust(left=.16,right=.96,top=.68,bottom=.29,wspace=.46)
    for ax,t in zip(axes,TITLES):
        ax.axvline(0, color="#657e90", lw=1.1, ls="--")
        labels = []
        for y,kind in [(1,"large loss"),(0,"large win")]:
            r = d.loc[(t,kind)]
            labels.append(f"After {kind}\n{int(r.matched)} hands")
            for col, shift, color in [("raw", .12, ORANGE),("residual",-.12,TEAL)]:
                ax.hlines(y+shift,100*r[col+"_low"],100*r[col+"_high"],color=color,lw=2.4)
                ax.scatter(100*r[col],y+shift, color=color,s=42,zorder=3)
        ax.set_yticks([1,0],labels)
        ax.set_ylim(-.45,1.45)
        ax.set_title(TITLES[t],loc="left",fontsize=12,weight="bold",color=INK,pad=14)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.axhline(.5,color="#e5edf1")
        ax.grid(axis="x",color="#e5edf1")
        clean(ax)
    fig.legend(handles=[Line2D([],[],color=ORANGE,marker="o",label="Observed gap"),
                        Line2D([],[],color=TEAL,marker="o",label="Gap after subtracting current-hand forecasts")],
               loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.51,.09))
    fig.text(.055,.045,"Lines show pointwise 95% family bootstrap intervals. See the table for the eight comparisons with a multiple-testing correction.",
             color=SUB,fontsize=9.5)
    return fig
