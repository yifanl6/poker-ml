"""Score aligned out-of-fold forecasts and investigate order, errors and training."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from src.cv_analysis import improvements, metrics
from src.sequences import OUT, FEATURES, BET, TARGET, verify

LABEL = {TARGET: "Hero ahead after a bet", BET: "Opponent bets"}
MODELS = ["LR_M1", "XGB3_M1", "XGB4_M1", "MLP", "shuffled", "GRU"]
PAIRS = [("LR_M1", "MLP"), ("MLP", "shuffled"), ("MLP", "GRU"),
         ("shuffled", "GRU"), ("XGB3_M1", "GRU"), ("XGB4_M1", "GRU")]
INK, BLUE, GOLD = "#162e42", "#006c85", "#b95016"


def read_oof(target):
    rows = pd.read_csv(OUT / f"oof_{target}.csv", dtype={"family": str})
    ref = verify(rows, target)
    np.testing.assert_allclose(rows[MODELS[:3]], ref[MODELS[:3]])
    for name in MODELS[3:]:
        seeds = rows[[f"{name}_{seed}" for seed in (42, 123, 456)]]
        if not (seeds.ge(0) & seeds.le(1)).all().all():
            raise ValueError("Missing prediction")
        np.testing.assert_allclose(seeds.mean(axis=1), rows[name])
    return rows


def slices(rows, target):
    groups = {
        "street": rows.street,
        "events": pd.cut(rows.length, [0, 9, 13, np.inf], labels=["7–9", "10–13", "14+"]),
        "previous hands": pd.cut(rows.hands_seen, [-1, 0, 19, 49, np.inf],
                                 labels=["0", "1–19", "20–49", "50+"]),
        "previous loss": rows.large_loss_last.map({0: "other", 1: "10 BB or more"}).fillna("unknown"),
        "fold": rows.fold,
    }
    if target == BET:
        groups["situation"] = rows.checked_to.map({0: "acts first", 1: "checked to"})
    else:
        groups["situation"] = pd.cut(rows.last_wager_fraction, [-1, .5, 1, np.inf],
                                      labels=["up to half pot", "half to pot", "over pot"])
    return pd.concat([metrics(part, MODELS, target).assign(dimension=dim, level=str(level))
                      for dim, values in groups.items()
                      for level, part in rows.groupby(values, observed=True)], ignore_index=True)


def score():
    scores, gains, errors, seeds = [], [], [], []
    for target in FEATURES:
        rows = read_oof(target)
        scores.append(metrics(rows, MODELS, target).assign(target=target))
        gains.append(improvements(rows, comparisons=PAIRS, target=target).assign(target=target))
        errors.append(slices(rows, target).assign(target=target))
        for seed in (42, 123, 456):
            names = [f"{m}_{seed}" for m in MODELS[3:]]
            part = metrics(rows, names, target)
            seeds.append(part.assign(target=target, seed=seed, model=MODELS[3:]))
    for key, parts in [("metrics", scores), ("paired_gains", gains),
                       ("errors", errors), ("seed_metrics", seeds)]:
        pd.concat(parts).to_csv(OUT / f"{key}.csv", index=False)


def style(ax):
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#afbdc9")
    ax.tick_params(length=0, pad=6, colors=INK, labelsize=9)
    ax.set_axisbelow(True)


def plot_gains():
    gains = pd.read_csv(OUT / "paired_gains.csv")
    fig = Figure(figsize=(12, 5.7))
    fig.text(.045, .91, "Does the order of actions help?", fontsize=18, color=INK, weight="bold")
    fig.text(.045, .84, "Out-of-fold log loss reduction   /   Positive favors the first model   /   95% family bootstrap intervals",
             fontsize=11, color="#4c6073")
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.21, right=.97, top=.71, bottom=.2, wspace=.17)
    labels = {"LR_M1": "logistic", "XGB3_M1": "XGB depth 3", "XGB4_M1": "XGB depth 4",
              "shuffled": "shuffled GRU", "MLP": "MLP", "GRU": "GRU"}
    for ax, target in zip(axes, FEATURES):
        d = gains.loc[gains.target.eq(target) & gains.metric.eq("log_loss")]
        ax.set_title(LABEL[target], loc="left", color=INK, weight="bold", pad=12)
        ax.axvline(0, ls="--", color="#8394a3", lw=1)
        ax.grid(axis="x", color="#e2ebef")
        for i, item in enumerate(d.itertuples()):
            color = GOLD if item.reference == "shuffled" else BLUE
            ax.hlines(-i, item.low, item.high, color=color, lw=2.5)
            ax.scatter(item.gain, -i, s=45, color=color, zorder=3)
        ax.set_yticks(-np.arange(len(d)), [f"{labels[b]} vs {labels[a]}" for a,b in PAIRS])
        ax.set_ylim(-5.5, .5)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        style(ax)
    fig.text(.045, .055, "Orange isolates event order. Both GRUs receive the same events and tabular information. Each panel has its own scale.",
             color="#4c6073", fontsize=10)
    fig.savefig(OUT / "ordering.png", dpi=135)


def plot_learning(fold=1, seed=42):
    curves = pd.read_csv(OUT / "curves.csv")
    fig = Figure(figsize=(12, 6.6))
    fig.text(.055, .92, "Selecting the epoch for each refit", color=INK, fontsize=18, weight="bold")
    fig.text(.055, .855, f"Outer fold {fold}   /   Seed {seed}   /   Training in blue, inner validation in orange   /   Dot marks minimum validation loss",
             color="#4c6073", fontsize=11)
    axes = fig.subplots(2, 3, sharey="row")
    fig.subplots_adjust(left=.08, right=.97, top=.74, bottom=.13, wspace=.15, hspace=.55)
    for i, target in enumerate(FEATURES):
        for j, model in enumerate(["MLP", "shuffled", "GRU"]):
            ax = axes[i, j]
            d = curves.loc[curves.fold.eq(fold) & curves.seed.eq(seed)
                           & curves.model.eq(model) & curves.target.eq(target)]
            best = d.loc[d.epoch.eq(d.best)].iloc[0]
            ax.plot(d.epoch, d.train_loss, color=BLUE)
            ax.plot(d.epoch, d.validation_loss, color=GOLD)
            ax.scatter(best.epoch, best.validation_loss, color=GOLD, s=32)
            name = "Shuffled GRU" if model == "shuffled" else model
            ax.set_title(f"{name}   /   epoch {int(best.epoch)}", loc="left", color=INK, fontsize=11)
            ax.grid(axis="y", color="#e2ebef")
            if j == 0:
                ax.set_ylabel(LABEL[target], color=INK, fontsize=10)
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            style(ax)
    fig.text(.5, .034, "Epoch", ha="center", color=INK)
    return fig


def plot_streets():
    errors = pd.read_csv(OUT / "errors.csv")
    fig = Figure(figsize=(11.5, 5.5))
    fig.text(.06, .91, "Where does the ordered GRU gain ground?", fontsize=17, weight="bold", color=INK)
    fig.text(.06, .835, "Reduction in log loss by street    /    Above zero favors the ordered GRU",
             color="#4c6073", fontsize=11)
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.095, right=.96, top=.69, bottom=.26, wspace=.14)
    for ax, target in zip(axes, FEATURES):
        d = errors.loc[errors.target.eq(target) & errors.dimension.eq("street")]
        tab = d.pivot(index="level", columns="model", values="log_loss").loc[["flop","turn","river"]]
        sizes = d.groupby("level").n.first()
        x = np.arange(len(tab))
        for j, (name, label, color) in enumerate([("MLP","vs MLP",BLUE),("shuffled","vs shuffled GRU",GOLD)]):
            ax.bar(x + (j-.5)*.32, tab[name]-tab.GRU, width=.30, label=label, color=color)
        ax.set_xticks(x, [f"{s.title()}\n{sizes[s]:,} rows" for s in tab.index])
        ax.set_title(LABEL[target], loc="left", color=INK, weight="bold", pad=12)
        ax.axhline(0, color="#84929d", lw=1)
        ax.grid(axis="y", color="#e2ebef")
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(.5, .015))
    fig.savefig(OUT / "streets.png", dpi=135)


if __name__ == "__main__":
    score()
    plot_gains()
    plot_streets()
    plot_learning().savefig(OUT / "learning.png", dpi=135)
