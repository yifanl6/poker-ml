"""Notebook 13. Compare frozen forecasts without learning from the audit rows."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, MaxNLocator

from src.cv_analysis import metrics, improvements
from src.grouped_cv import DATA, KEY, OUTPUT, TARGET
from src.sequence_analysis import BET, LABEL, read_oof

OUT = OUTPUT.parent / "probability_audit"
TREE = {TARGET: "XGB3_M1", BET: "XGB4_M1"}
NAMES = {"baseline": "Random opponent", "recalibrated": "Recalibrated",
         "LR_M1": "Logistic M1", "XGB3_M1": "XGB depth 3", "XGB4_M1": "XGB depth 4",
         "MLP": "MLP", "shuffled": "Shuffled GRU", "GRU": "Ordered GRU"}
SCORES = ["log_loss", "brier", "auc"]


def methods(target):
    controls = ["baseline", "recalibrated"] if target == TARGET else []
    return controls + ["LR_M1", TREE[target], "MLP", "shuffled", "GRU"]


def comparisons(target):
    tree = TREE[target]
    pairs = [(tree, "GRU"), ("LR_M1", "GRU"), ("LR_M1", tree),
             ("MLP", "GRU"), ("shuffled", "GRU")]
    if target == TARGET:
        pairs += [("baseline", "recalibrated"), ("recalibrated", "LR_M1"),
                  ("recalibrated", "GRU")]
    return pairs


def load_forecasts():
    prior = pd.read_csv(OUTPUT / "oof.csv", dtype={"family": str})
    manifest = pd.read_csv(DATA / "interim/behavior_priors.csv", dtype={"family": str})
    dev = set(manifest.loc[manifest.split.isin(["train", "validation"]), "family"])
    if len(dev) != 57 or dev.intersection(manifest.loc[manifest.split.eq("test"), "family"]):
        raise ValueError("Unexpected development partition")
    assignment = prior.groupby("family").fold.first()
    tables = {}
    for target in TREE:
        rows = read_oof(target)
        if (set(rows.family) != dev or not rows.family.map(assignment).eq(rows.fold).all()
                or not rows[target].isin([0, 1]).all()):
            raise ValueError("Check development families, folds and labels")
        if target == TARGET:
            keys = [*KEY, "family", "fold", "actor", "bettor", "source_path", "street", target]
            rows = rows.merge(prior[keys + ["baseline", "recalibrated"]], how="outer",
                              on=keys, validate="one_to_one", indicator=True)
            if not rows.pop("_merge").eq("both").all():
                raise ValueError("Unmatched hand-strength controls")
        probs = rows[methods(target)]
        if not (probs.ge(0) & probs.le(1)).all().all():
            raise ValueError("Invalid probabilities")
        tables[target] = rows
    return tables


def reliability(rows, target, bins=10, *, models=None):
    """Keep counts for empty bins. Include 1.0 in the final bin."""
    tables = []
    for model in (methods(target) if models is None else models):
        index = np.minimum((rows[model] * bins).astype(int), bins - 1)
        part = rows.groupby(index).agg(n=(target, "size"), predicted=(model, "mean"),
                                       observed=(target, "mean")).reindex(range(bins))
        part["n"] = part.n.fillna(0).astype(int)
        part["gap"] = part.predicted - part.observed
        tables.append(part.rename_axis("bin").reset_index().assign(model=model))
    return pd.concat(tables, ignore_index=True)


def sensitivity(rows, target):
    """Compare the same tree against each seed and each fold separately."""
    tree = TREE[target]
    seeds = [f"GRU_{s}" for s in (42, 123, 456)]
    result = []
    for fold, part in [("all", rows), *rows.groupby("fold")]:
        values = metrics(part, [tree, "GRU", *seeds], target).set_index("model")
        for candidate in ["GRU", *seeds]:
            delta = values.loc[candidate, SCORES] - values.loc[tree, SCORES]
            result.append(dict(fold=fold, candidate=candidate, n=len(part),
                               log_loss=-delta.log_loss, brier=-delta.brier, auc=delta.auc))
    return pd.DataFrame(result)


def evaluate(frames, draws=5000):
    tables = {key: [] for key in ["scores", "gains", "calibration", "sensitivity"]}
    for target, rows in frames.items():
        bins = reliability(rows, target)
        scores = metrics(rows, methods(target), target)
        errors = (bins.n * bins.gap.abs()).groupby(bins.model).sum() / len(rows)
        scores["ece_10"] = scores.model.map(errors)
        gains = improvements(rows, draws, comparisons=comparisons(target), target=target)
        for name, table in [("scores", scores), ("gains", gains), ("calibration", bins),
                            ("sensitivity", sensitivity(rows, target))]:
            tables[name].append(table.assign(target=target))
    return {key: pd.concat(parts, ignore_index=True) for key, parts in tables.items()}


INK, TEAL, GOLD = "#162e42", "#006c85", "#b95016"


def gain_chart(gains):
    fig = Figure(figsize=(12, 5.4))
    fig.text(.04, .91, "How much does the ordered GRU improve predictions?",
             color=INK, fontsize=17, weight="bold")
    fig.text(.04, .833, "Positive favors the GRU     /     Paired 95% intervals by recording family     /     Scales differ across metrics",
             color="#465d70", fontsize=10.5)
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=.235, right=.975, top=.69, bottom=.17, wspace=.18)
    rows = [(t, ref) for t in TREE for ref in (TREE[t], "LR_M1", "shuffled")]
    ys = [6, 5, 4, 2.7, 1.7, .7]
    for ax, score, title in zip(axes, SCORES, ["Log loss reduction", "Brier reduction", "AUC increase"]):
        d = gains.loc[gains.metric.eq(score) & gains.candidate.eq("GRU")].set_index(["target","reference"])
        ax.axvline(0, color="#69798d", lw=1, ls="--")
        for y, pair in zip(ys, rows):
            r = d.loc[pair]
            color = TEAL if pair[0] == TARGET else GOLD
            ax.hlines(y, r.low, r.high, lw=2.5, color=color)
            ax.scatter(r.gain, y, s=40, color=color, zorder=3)
        ax.axhline(3.35, color="#d3dfe6")
        ax.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
        ax.set_yticks(ys, [("Hero" if t == TARGET else "Bet") + "   /   vs " + NAMES[m] for t,m in rows])
        ax.set_ylim(.2, 6.5)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(length=0, pad=5, labelsize=9, colors=INK)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e2ebef")
        ax.set_axisbelow(True)
    fig.text(.04, .045, "Hero measures a strict lead facing a bet. Bet measures whether the opponent opens the betting.",
             color="#465d70", fontsize=10)
    return fig


def calibration_chart(bins):
    fig = Figure(figsize=(12.4, 6.6))
    fig.text(.06, .925, "How often do predicted outcomes occur?", fontsize=18, weight="bold", color=INK)
    fig.text(.06, .862, "Ten equal probability bands     /     Points below the diagonal indicate overprediction     /     Bars show the share of decisions",
             fontsize=10.5, color="#465d70")
    axes = fig.subplots(2, 3, gridspec_kw={"height_ratios": [3.2, 1]}, sharex=True, sharey="row")
    fig.subplots_adjust(left=.085, right=.975, bottom=.14, top=.746, wspace=.17, hspace=.11)
    groups = [(TARGET, "Hand strength controls", ["baseline", "recalibrated"]),
              (TARGET, LABEL[TARGET], ["LR_M1", TREE[TARGET], "GRU"]),
              (BET, LABEL[BET], ["LR_M1", TREE[BET], "GRU"])]
    for j, (target, title, names) in enumerate(groups):
        ax, sub = axes[:, j]
        ax.plot([0, 1], [0, 1], color="#92a2b1", lw=1.2, ls="--")
        for i, name in enumerate(names):
            color = ["#6051a0", GOLD, TEAL][i]
            d = bins.loc[(bins.target == target) & (bins.model == name)]
            ok = d.n >= 30
            ax.plot(d.predicted, d.observed.where(ok), color=color, label=NAMES[name],
                    lw=1.65, marker=["s","^","o"][i], ms=5, mfc="white")
            ax.scatter(d.predicted[~ok], d.observed[~ok], marker="x", s=23, color=color)
            width = .082 / len(names)
            sub.bar(.05 + d.bin/10 + (i - (len(names)-1)/2)*width, d.n / d.n.sum(),
                    width=width, color=color)
        ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=11, pad=12)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax.set_ylim(-.02, 1.02)
        sub.set_xlim(-.01, 1.01)
        sub.set_xticks(np.linspace(0, 1, 6))
        sub.xaxis.set_major_formatter(PercentFormatter(1, 0))
        for panel in (ax, sub):
            panel.yaxis.set_major_formatter(PercentFormatter(1, 0))
            panel.tick_params(length=0, pad=4, labelsize=8.5, colors=INK)
            panel.spines[:].set_visible(False)
            panel.grid(color="#e2ebef", lw=.7)
            panel.set_axisbelow(True)
    axes[0,0].set_ylabel("Observed frequency", color=INK)
    axes[1,0].set_ylabel("Share", color=INK)
    fig.text(.53, .064, "Predicted probability", ha="center", color=INK)
    fig.text(.085, .021, "Crosses mark bands with fewer than 30 decisions. Empty bands have no point.", color="#465d70", fontsize=9)
    return fig


def save(tables):
    OUT.mkdir(exist_ok=True, parents=True)
    for key, table in tables.items():
        table.to_csv(OUT / f"{key}.csv", index=False)
    gain_chart(tables["gains"]).savefig(OUT / "gains.png", dpi=135)
    calibration_chart(tables["calibration"]).savefig(OUT / "calibration.png", dpi=135)


if __name__ == "__main__":
    save(evaluate(load_forecasts()))
