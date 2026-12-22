"""Pooled and paired analyses of out-of-fold poker decision probabilities."""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.logistic import MODELS, TARGET

METHODS = ["baseline", "recalibrated", *MODELS]
COMPARISONS = [
    ("baseline", "recalibrated"), ("baseline", "M1"), ("recalibrated", "M1"),
    ("M1", "M2"), ("M2", "M3"), ("M3", "M4"), ("M1", "M4"),
]


def metrics(frame, methods=METHODS, target=TARGET):
    y = frame[target]
    rows = []
    for name in methods:
        p = frame[name]
        rows.append(dict(model=name, n=len(frame), families=frame.family.nunique(),
                         observed=y.mean(), predicted=p.mean(), bias=p.mean() - y.mean(),
                         brier=brier_score_loss(y, p), log_loss=log_loss(y, p, labels=[0, 1]),
                         auc=roc_auc_score(y, p) if y.nunique() == 2 else np.nan))
    return pd.DataFrame(rows)


def error_slices(oof):
    bands = pd.cut(oof.hands_seen, [-1, 0, 19, 49, np.inf],
                   labels=["0", "1-19", "20-49", "50+"])
    availability = np.where(oof.bets_seen.eq(0), "no prior opening bet", "prior opening bet")
    slices = {"street": oof.street, "previous hands": bands, "bet history": availability,
              "outer fold": oof.fold}
    return pd.concat([metrics(part).assign(dimension=dimension, level=str(level))
                      for dimension, group in slices.items()
                      for level, part in oof.groupby(group, observed=True)], ignore_index=True)


def calibration(oof):
    """Bin on each method's own predictions. Include both exact zero and one."""
    rows = []
    for name in METHODS:
        bins = np.minimum((oof[name] * 10).astype(int), 9)
        for i, g in oof.groupby(bins):
            rows.append(dict(model=name, bin=i, n=len(g), predicted=g[name].mean(),
                             observed=g[TARGET].mean(), gap=g[TARGET].mean()-g[name].mean()))
    return pd.DataFrame(rows)


def concordance(p, y, group, n_groups):
    """Count correctly ordered positive/negative pairs for each pair of families."""
    values = np.zeros((n_groups, n_groups))
    positive = y == 1
    for j in range(n_groups):
        negatives = np.sort(p[(group == j) & ~positive])
        lo = np.searchsorted(negatives, p[positive], side="left")
        hi = np.searchsorted(negatives, p[positive], side="right")
        # Credit half for tied predictions, including within the same family.
        values[:, j] = np.bincount(group[positive], weights=(lo + hi)/2, minlength=n_groups)
    return values


def bootstrap_scores(oof, draws=5000, seed=42, *, methods=METHODS, target=TARGET):
    """Reuse identical cluster multiplicities for all models and metrics."""
    group, families = pd.factorize(oof.family, sort=True)
    k = len(families)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(k, np.full(k, 1/k), size=draws)
    # Row zero is the original sample, followed by resamples.
    weights = np.vstack([np.ones(k), weights])
    y = oof[target].to_numpy()
    n = weights @ np.bincount(group)
    positives = weights @ np.bincount(group, weights=y)
    pairs = positives * (n - positives)
    scores = {}
    for name in methods:
        p = oof[name].to_numpy()
        eps = np.finfo(float).eps
        q = np.clip(p, eps, 1-eps)
        loss = -np.where(y == 1, np.log(q), np.log1p(-q))
        auc_num = ((weights @ concordance(p, y, group, k)) * weights).sum(axis=1)
        scores[name] = {
            "brier": (weights @ np.bincount(group, weights=(p-y)**2)) / n,
            "log_loss": (weights @ np.bincount(group, weights=loss)) / n,
            "auc": np.divide(auc_num, pairs, out=np.full_like(n, np.nan), where=pairs > 0),
        }
    return scores


def improvements(oof, draws=5000, *, comparisons=COMPARISONS, target=TARGET):
    """All gains are signed so a positive value favors the candidate."""
    methods = sorted({name for pair in comparisons for name in pair})
    scores = bootstrap_scores(oof, draws, methods=methods, target=target)
    rows = []
    for reference, candidate in comparisons:
        for metric in ("brier", "log_loss", "auc"):
            gain = scores[candidate][metric] - scores[reference][metric]
            if metric != "auc":
                gain = -gain
            low, high = np.nanquantile(gain[1:], [.025, .975])
            rows.append(dict(reference=reference, candidate=candidate, metric=metric,
                             gain=gain[0], low=low, high=high))
    return pd.DataFrame(rows)


def summarize_weights(weights):
    summary = weights.groupby(["model", "term"]).coefficient.agg(
        folds="size", mean="mean", minimum="min", maximum="max",
        positive_folds=lambda x: int((x > 0).sum())).reset_index()
    summary["odds_multiplier"] = np.exp(summary["mean"])
    return summary


def plot_calibration(curves, path):
    from matplotlib.figure import Figure

    colors = {"baseline": "#ab5120", "recalibrated": "#178472", "M1": "#163d80",
              "M2": "#d08313", "M3": "#8d4c91", "M4": "#018785"}
    fig = Figure(figsize=(12, 6.2))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.075, right=.975, top=.77, bottom=.19, wspace=.25)
    fig.text(.075, .925, "How closely do predictions match observed leads?",
             fontsize=18, weight="bold", color="#182c40")
    fig.text(.075, .865, "Out-of-fold probabilities  /  10 equal-width bins  /  Hero strictly ahead",
             fontsize=11, color="#526173")
    for ax, names, title in zip(axes, [METHODS[:3], METHODS[2:]],
                                ["Random opponent and recalibration", "Incremental feature groups"]):
        ax.plot([0, 1], [0, 1], color="#798795", ls="--", lw=1.1)
        for j, name in enumerate(names):
            d = curves[curves.model == name].sort_values("bin")
            supported = d.n.ge(20)
            ax.plot(d.predicted, d.observed.where(supported), color=colors[name], label=name,
                    marker=["o", "s", "^", "D"][j], markersize=5, markerfacecolor="white",
                    linewidth=1.8, linestyle=["-", "--", "-.", ":"][j])
            for point in d.loc[~supported].itertuples():
                ax.scatter(point.predicted, point.observed, marker="x", color=colors[name])
                ax.annotate(f"{name}  n={point.n}", (point.predicted, point.observed),
                            xytext=(-8, 9), textcoords="offset points", ha="right",
                            color=colors[name], fontsize=9)
        ax.set(xlim=(-.015,1.015), ylim=(-.015,1.015), xlabel="Mean predicted probability",
               ylabel="Observed fraction ahead")
        ax.set_title(title, fontsize=12, loc="left", pad=10)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.16)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.text(.075, .045, "The diagonal marks perfect calibration. Points below it mean the model overpredicts the chance of leading.",
             fontsize=10, color="#526173")
    fig.savefig(path, dpi=145)


def report(oof, weights, output):
    output.mkdir(parents=True, exist_ok=True)
    curves = calibration(oof)
    tables = {"metrics": metrics(oof), "calibration": curves, "paired_gains": improvements(oof),
              "coefficient_summary": summarize_weights(weights), "errors": error_slices(oof)}
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    plot_calibration(curves, output / "calibration.png")
    return tables
