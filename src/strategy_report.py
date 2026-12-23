"""Evaluation-only recorded-card stress test and paired family bootstrap intervals."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.multiway import BB, KEY, OUT as MULTIWAY
from src.ranges import INDEX, buckets
from src.replay import parse_cards
from src.strength import hand_score
from src.strategy import DEFENDERS, STRATEGIES, OUT, cohort, defender, payoff, read


def recorded_cards(d):
    """Attach recorded cards only to score previously selected actions."""
    private = pd.read_csv(MULTIWAY / "private.csv.gz").set_index(["hand_id", "seat"]).cards
    if not private.index.is_unique:
        raise ValueError("Repeated private hand")
    cards = []
    for r in cohort().itertuples():
        (rival,) = set(r.active.split()) - {r.actor}
        other = private.loc[(r.hand_id, rival)]
        board = parse_cards(r.board)
        pair = parse_cards(other)
        if len(set(parse_cards(r.hero_cards) + pair + board)) != 9:
            raise ValueError("Invalid recorded deal")
        a = hand_score(r.hero_cards, board)
        b = hand_score(pair, board)
        strength = (buckets(board)[0][INDEX[frozenset(pair)]] + 0.5) / 10
        cards.append((r.hand_id, r.action_no, r.pot, (a > b) + 0.5 * (a == b), strength))
    ref = pd.DataFrame(cards, columns=KEY + ["pot", "share", "strength"])
    ref = ref.merge(
        pd.read_csv(MULTIWAY / "decisions.csv.gz", usecols=KEY + ["stack"]),
        on=KEY,
        validate="one_to_one",
    )
    x = d.merge(ref, on=KEY, validate="many_to_one", how="left")
    if x.isna().any().any():
        raise ValueError("Missing reference")
    x["all_in"] = x.cost.eq(x["stack"])
    probs = defender(x.strength, x.cost / (x.pot + 2 * x.cost), x.defender.map(DEFENDERS), ~x.all_in)
    value = payoff(x.share, x.pot, x.cost, probs)
    check = x.pot * x.share
    x["recorded_delta_bb"] = np.where(x.cost.eq(0), 0.0, (value - check) / BB)
    return x


def paired(x, draws=5000):
    """Weight each decision equally and resample entire recording families together."""
    by = x.groupby("family")
    size = by.size().to_numpy()
    n = len(size)
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=draws)
    cols = ["delta_bb", "regret_bb", "recorded_delta_bb"]
    means = (counts @ by[cols].sum().to_numpy()) / (counts @ size)[:, None]
    low, high = np.quantile(means, [0.025, 0.975], axis=0)
    out = dict(ev_bb=x.ev_bb.mean(), screen_cost_bb=x.screen_cost_bb.mean())
    for i, key in enumerate(cols):
        out.update({key: x[key].mean(), key + "_low": low[i], key + "_high": high[i]})
    return out


def summarize(x):
    results = []
    for name in DEFENDERS:
        q = x[x.defender == name]
        selected = q[q.strategy == "Screened"].set_index(KEY)
        for policy in STRATEGIES:
            sub = q[q.strategy == policy].copy()
            results.append(dict(defender=name, strategy=policy, **paired(sub)))
        other = q[q.strategy == "Unrestricted"].set_index(KEY).loc[selected.index]
        # Diagnostic policy: replace only the unrestricted all-ins by checks.
        capped = other.copy()
        mask = capped.all_in
        checks = q[q.strategy == "Check"].set_index(KEY).loc[selected.index]
        cols = ["ev_bb", "delta_bb", "regret_bb", "recorded_delta_bb"]
        capped.loc[mask, cols] = checks.loc[mask, cols]
        results.append(dict(defender=name, strategy="Check instead of jam", **paired(capped)))
        diff = selected.copy()
        # Evaluate paired screened minus unrestricted differences on identical hands.
        for col in ["delta_bb", "recorded_delta_bb", "regret_bb", "ev_bb", "screen_cost_bb"]:
            diff[col] = selected[col] - other[col]
        results.append(dict(defender=name, strategy="Screened minus unrestricted", **paired(diff)))
    return pd.DataFrame(results).set_index(["defender", "strategy"])


def plot(summary):
    fig = Figure(figsize=(10, 4.8), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, col, title in zip(
        axes, ["delta_bb", "recorded_delta_bb"], ["Estimated opponent ranges", "Recorded opponent cards"]
    ):
        ax.axvline(0, ls="--", lw=1.3, color="#697e8d")
        for i, policy in enumerate(STRATEGIES[1:]):
            sub = summary.xs(policy, level="strategy").loc[list(DEFENDERS)]
            y = np.arange(3) + (i - 1) * 0.19
            color = ["#ae4b20", "#08738c", "#715296"][i]
            ax.hlines(y, sub[col + "_low"], sub[col + "_high"], color=color, lw=2)
            ax.scatter(sub[col], y, s=43, label=policy, color=color, edgecolors="white", zorder=3)
        ax.set_yticks(np.arange(3), list(DEFENDERS))
        ax.grid(axis="x", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(title=title, ylim=(2.55, -0.55))
    axes[0].set_ylabel("Simulated defender")
    axes[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.02))
    fig.suptitle("River strategy value relative to checking", fontweight="bold", color="#243548")
    fig.supxlabel("BB per decision with paired 95% recording-family intervals", fontsize=10)
    return fig


def report(d):
    x = recorded_cards(d)
    scores = summarize(x)
    scores.to_csv(OUT / "scores.csv")
    plot(scores).savefig(OUT / "strategy.png", dpi=120)
    return scores


if __name__ == "__main__":
    d = read()
    print(pd.crosstab(d[d.defender == "Middle"].strategy, d.support))
    print(report(d).round(4).to_string())
