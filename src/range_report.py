"""Paired family comparisons for distributions over exact two-card holdings."""

import numpy as np
import pandas as pd

from src.range_cv import MODELS
from src.multiway import KEY, development_folds
from src.ranges import OUT

GROUPS = [
    "All decisions",
    "No prior action",
    "Opponent acted",
    "Preflop",
    "Flop",
    "Turn",
    "River",
    "Heads-up postflop",
    "Multiway postflop",
    "Opponent acted postflop",
]


def read_scores():
    d = pd.read_csv(OUT / "oof.csv.gz", dtype={"family": str})
    if (
        d.duplicated(KEY + ["opponent"]).any()
        or not d.family.map(development_folds()).eq(d.fold).all()
        or not d.groupby(KEY).size().eq(d.groupby(KEY).n_active.first() - 1).all()
        or not d[list(MODELS)].apply(lambda x: x.gt(0) & x.le(1)).all().all()
    ):
        raise ValueError("Inconsistent OOF probabilities or family assignments")
    np.testing.assert_allclose(d.uniform * d.legal_count, 1)
    np.testing.assert_allclose(
        d.loc[d.actions_seen.eq(0), "full"], d.loc[d.actions_seen.eq(0), "uniform"]
    )
    np.testing.assert_allclose(
        d.loc[d.post_actions.eq(0), "full"], d.loc[d.post_actions.eq(0), "preflop_only"]
    )
    return d


def groups(d):
    post = d.street.ne("preflop")
    masks = [
        d.n_active.ge(2),
        d.actions_seen.eq(0),
        d.actions_seen.gt(0),
        *[d.street.eq(s) for s in ("preflop", "flop", "turn", "river")],
        post & d.n_active.eq(2),
        post & d.n_active.gt(2),
        d.post_actions.gt(0),
    ]
    for label, mask in zip(GROUPS, masks, strict=True):
        yield label, d.loc[mask]


def summarize(d, draws=5000):
    """Give each represented decision one vote within each slice."""
    estimates, comparisons = [], []
    for group, part in groups(d):
        part = part.copy()
        for name in MODELS:
            part[name] = -np.log(part[name])
        cols = [*MODELS, *[m + "_brier" for m in MODELS]]
        means = part.groupby(["family", "fold", *KEY])[cols].mean().reset_index()
        family = means.groupby("family")
        size = family.size()
        k = len(size)
        mult = np.random.default_rng(42).multinomial(k, np.full(k, 1 / k), draws)
        denom = mult @ size.to_numpy()
        info = dict(group=group, decisions=len(means), opponents=len(part), families=k)
        for m in MODELS:
            estimates.append(
                dict(**info, model=m, log_loss=means[m].mean(), brier=means[m + "_brier"].mean())
            )
        for base in ["uniform", "preflop_only"]:
            for metric, suffix in [("log_loss", ""), ("brier", "_brier")]:
                gain = means[base + suffix] - means["full" + suffix]
                totals = gain.groupby(means.family).sum().to_numpy()
                lo, hi = np.quantile((mult @ totals) / denom, [0.025, 0.975])
                comparisons.append(
                    dict(
                        **info,
                        baseline=base,
                        metric=metric,
                        gain=gain.mean(),
                        low=lo,
                        high=hi,
                        positive_folds=(gain.groupby(means.fold).mean() > 0).sum()
                    )
                )
    return pd.DataFrame(estimates), pd.DataFrame(comparisons)


def calibration(d, draws=5000):
    rows = []
    for group, part in groups(d):
        means = part.groupby(["family", *KEY])[["cover50", "cover90"]].mean()
        size = means.groupby(level="family").size()
        k = len(size)
        weights = np.random.default_rng(42).multinomial(k, np.full(k, 1 / k), draws)
        totals = means.groupby(level="family").sum().to_numpy()
        estimates = (weights @ totals) / (weights @ size.to_numpy())[:, None]
        for j, level in enumerate([0.5, 0.9]):
            low, high = np.quantile(estimates[:, j], [0.025, 0.975])
            rows.append(
                dict(group=group, nominal=level, observed=means.iloc[:, j].mean(), low=low, high=high)
            )
    return pd.DataFrame(rows)


def report():
    d = read_scores()
    scores, gains = summarize(d)
    calibration(d).to_csv(OUT / "coverage.csv", index=False)
    scores.to_csv(OUT / "scores.csv", index=False)
    gains.to_csv(OUT / "gains.csv", index=False)
    return scores, gains


if __name__ == "__main__":
    report()
