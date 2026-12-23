"""Decision-weighted next-action metrics, grouped uncertainty and prefix checks."""

from functools import lru_cache

import numpy as np
import pandas as pd

from src.multiway import NEURAL, KEY, MOVES, public_response
from src.response_cv import OUT, FOLDS, data, validate, fold_model


def read_oof():
    d = pd.read_csv(OUT / "oof.csv.gz", dtype={"family": str})
    validate(d)
    return d


def verify_prefixes(d):
    """Reconstruct all inputs from the action log, independently of the stored snapshots."""
    models = {f: fold_model(f) for f in FOLDS}

    @lru_cache(maxsize=2048)
    def rebuild(line):
        return public_response(line.split("|") if line else [])[0]

    rows = data()[KEY + ["public_history"]].merge(d, on=KEY, validate="one_to_one")
    errors = []
    for r in rows.itertuples(index=False):
        row = rebuild(r.public_history)
        if row["actor"] != r.actor or row["legal_actions"] != r.legal_actions:
            raise ValueError("Prefix and snapshot disagree")
        p = models[r.fold].probabilities(row)
        errors.append(max(abs(p[a] - getattr(r, "p_" + a)) for a in MOVES))
    if len(rows) != len(d) or max(errors) > 1e-12:
        raise ValueError("Replay disagrees with saved OOF forecasts")
    return rows.assign(error=errors).groupby("fold").error.agg(["size", "max"])


def losses(d, prefix):
    """Multiclass Brier uses the sum over five actions, without a factor of one half."""
    p = d[[prefix + a for a in MOVES]].to_numpy()
    y = d.action.to_numpy()[:, None] == np.asarray(MOVES)
    return pd.DataFrame(
        {"log_loss": -np.log(p[y]), "brier": np.square(p - y).sum(axis=1)}, index=d.index
    )


def compare(part, base, current, draws=5000):
    """Positive paired gains mean lower loss for the public response model."""
    by_family = (base - current).groupby(part.family)
    sizes = by_family.size().to_numpy()
    n = len(sizes)
    mult = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=draws)
    estimates = (mult @ by_family.sum().to_numpy()) / (mult @ sizes)[:, None]
    low, high = np.quantile(estimates, [0.025, 0.975], axis=0)
    result = pd.DataFrame(
        {
            "control": base.mean(),
            "response": current.mean(),
            "gain": (base - current).mean(),
            "low": low,
            "high": high,
            "positive_folds": (base - current).groupby(part.fold).mean().gt(0).sum(),
        }
    )
    result["decisions"], result["families"] = len(part), n
    return result.rename_axis("metric")


def summarize(d):
    pre = d.street.eq("preflop")
    multi = d.n_active.gt(2)
    facing = d.situation.str.startswith("facing")
    groups = {
        "All decisions": d.n_active.ge(2),
        "Preflop": pre,
        "Heads-up postflop": ~pre & ~multi,
        "Multiway postflop": ~pre & multi,
        "Postflop facing a wager": ~pre & facing,
        "Multiway unopened": ~pre & multi & ~facing,
        "Multiway facing a wager": ~pre & multi & facing,
        "Multiway facing bet": ~pre & multi & d.situation.eq("facing bet"),
        "Multiway facing raise": ~pre & multi & d.situation.eq("facing raise"),
        "Facing all-in": d.legal_actions.eq("fold call"),
        "Big blind option": d.legal_actions.eq("check raise"),
    }
    groups.update({s.title(): d.street.eq(s) for s in ("flop", "turn", "river")})
    base, current = losses(d, "base_"), losses(d, "p_")
    return pd.concat(
        {name: compare(d.loc[mask], base.loc[mask], current.loc[mask]) for name, mask in groups.items()},
        names=["group", "metric"],
    )


def compare_gru(d):
    """Compare the older observer-aware predictor only where it has matching OOF scores."""
    part = d.loc[d.n_active.eq(2) & d.legal_actions.eq("check bet")].copy()
    keys = KEY + ["family", "fold", "street", "actor"]
    gru = pd.read_csv(
        NEURAL / "oof_target_bet.csv",
        dtype={"family": str},
        usecols=KEY + ["family", "fold", "street", "bettor", "target_bet", "GRU"],
    )
    joined = part.merge(
        gru.rename(columns={"bettor": "actor"}),
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not joined._merge.eq("both").all() or not joined.target_bet.eq(joined.action.eq("bet")).all():
        raise ValueError("Unmatched GRU cases")
    for a in MOVES:
        joined["gru_" + a] = joined.GRU if a == "bet" else 1 - joined.GRU if a == "check" else 0.0
    return compare(joined, losses(joined, "gru_"), losses(joined, "p_"))


def reliability(d):
    """Bin only opportunities where the action is legal. Keep identical predictions together."""
    bins = []
    for a in MOVES:
        eligible = d.legal_actions.str.split().map(lambda moves: a in moves)
        part = d.loc[eligible]
        for name, prefix in [("Response", "p_"), ("Frequency", "base_")]:
            p = part[prefix + a]
            g = pd.DataFrame({"forecast": p, "observed": part.action.eq(a)})
            b = g.groupby(pd.cut(p, np.linspace(0, 1, 11), include_lowest=True), observed=True)
            table = b.mean()
            table["count"] = b.size()
            bins.append(table.reset_index(drop=True).assign(action=a, model=name))
    return pd.concat(bins, ignore_index=True)


def report(d):
    scores = summarize(d)
    gru = compare_gru(d)
    calibration = reliability(d)
    scores.to_csv(OUT / "scores.csv")
    gru.to_csv(OUT / "gru.csv")
    calibration.to_csv(OUT / "calibration.csv", index=False)
    return scores, gru, calibration


if __name__ == "__main__":
    frame = read_oof()
    scores, gru, _ = report(frame)
    print(scores.round(6).to_string(), gru.round(6).to_string(), sep="\n", flush=True)
    checks = verify_prefixes(frame)
    print(checks)
    checks.to_csv(OUT / "replay.csv")
