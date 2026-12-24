"""Train and score range v2 against the frozen v1 out-of-fold predictions."""

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from src.multiway import KEY, SEATS, load
from src.multiway_audit import audit
from src.range_cv import FOLDS, evaluate_holding
from src.range_report import groups, read_scores
from src.range_v2 import BUNDLE, C, HEADS, RangeV2, Spot, card_features, design
from src.ranges import CLASS_ID, INDEX, OUT as V1_OUT, blocked, parse_cards

OUT = V1_OUT.parent / "ranges_v2"
IDS = KEY + ["opponent"]


def context(row):
    board = parse_cards(row.board) if row.board else ()
    return Spot(
        board,
        SEATS.index(row.actor),
        row.street_high,
        row.to_call,
        row.pot,
        row.committed,
        row.n_active,
        row.previous_aggressor == row.actor,
        row.public_history.split("|")[-1].startswith("d db "),
        "raise" in row.legal_actions,
    )


def examples(rows):
    data = defaultdict(list)
    for r in rows.itertuples():
        spot = context(r)
        i = INDEX[frozenset(parse_cards(r.hero_cards))]
        features = card_features(spot.board)[i if spot.board else CLASS_ID[i]]
        data[spot.head].append(
            (r.fold, spot.public(), features.copy(), spot.label(r.action, r.wager_fraction))
        )
    result = {}
    for kind, part in data.items():
        fold, public, cards, y = zip(*part)
        result[kind] = np.array(fold), design(np.stack(public), np.stack(cards)), np.asarray(y)
    return result


def fit(data, folds, actions=HEADS, *, max_iter=500):
    heads = {}
    for kind, labels in actions.items():
        fold, x, y = data[kind]
        keep = np.isin(fold, folds)
        model = LogisticRegression(C=C, max_iter=max_iter, tol=1e-6).fit(x[keep], y[keep])
        if max(model.n_iter_) >= model.max_iter or set(model.classes_) != set(labels):
            raise ValueError(
                f"Failed to fit {kind}, classes={model.classes_}, iterations={model.n_iter_}"
            )
        w, b = model.coef_, model.intercept_
        if len(labels) == 2:
            w = np.vstack([np.zeros_like(w), w])
            b = np.r_[0.0, b]
        order = [list(model.classes_).index(a) for a in labels]
        probe = x[np.flatnonzero(keep)[:100]]
        np.testing.assert_allclose(
            softmax(probe @ w[order].T + b[order], axis=1),
            model.predict_proba(probe)[:, order],
            atol=1e-10,
        )
        heads[kind] = w[order], b[order]
    return RangeV2(heads, folds)


def evaluate(rows, truth, model, fold):
    if set(model.folds) != set(FOLDS) - {fold}:
        raise ValueError("Cross-validation fold overlap")
    results = []
    last = None
    for r in rows[rows.fold == fold].sort_values(KEY).itertuples():
        if last != r.hand_id:
            last, weights = r.hand_id, {}
        spot = context(r)
        legal = ~blocked(parse_cards(r.hero_cards) + spot.board)
        n = int(legal.sum())
        for seat in r.active.split():
            if seat == r.actor:
                continue
            actual = truth[last, seat]
            p, bs, coverage = evaluate_holding(weights.get(seat), legal, actual, n)
            results.append((last, r.action_no, seat, p, bs, *coverage))
        if r.action != "fold":
            factor = model.likelihood(spot, spot.label(r.action, r.wager_fraction))
            weights[r.actor] = weights.get(r.actor, 1.0) * factor
    return pd.DataFrame(results, columns=IDS + ["v2", "v2_brier", "v2_cover50", "v2_cover90"])


def compare(scores, draws=5000):
    out = []
    for name, part in groups(scores):
        d = part.assign(full=-np.log(part.full), v2=-np.log(part.v2))
        cols = ["full", "v2", "full_brier", "v2_brier", "cover50", "v2_cover50", "cover90", "v2_cover90"]
        agg = d.groupby(["family", "fold", *KEY])[cols].mean().reset_index()
        family = agg.groupby("family")
        sizes = family.size().to_numpy()
        k = len(sizes)
        mult = np.random.default_rng(42).multinomial(k, np.full(k, 1 / k), draws)
        for metric, a, b in zip(
            ("log_loss", "brier", "coverage50", "coverage90"), cols[::2], cols[1::2]
        ):
            diff = agg[a] - agg[b]
            samples = (mult @ diff.groupby(agg.family).sum().to_numpy()) / (mult @ sizes)
            lo, hi = np.quantile(samples, [0.025, 0.975])
            out.append(
                dict(
                    group=name,
                    metric=metric,
                    decisions=len(agg),
                    families=k,
                    v1=agg[a].mean(),
                    v2=agg[b].mean(),
                    difference=diff.mean(),
                    low=lo,
                    high=hi,
                    positive_folds=int((diff.groupby(agg.fold).mean() > 0).sum()),
                )
            )
    return pd.DataFrame(out)


@threadpool_limits.wrap(limits=1)
def run():
    tables = load()
    audit(tables)
    baseline = read_scores()
    rows = tables["decisions"].join(tables["outcomes"][["action", "wager_fraction"]])
    truth = {
        (r.hand_id, r.seat): INDEX[frozenset(parse_cards(r.cards))]
        for r in tables["private"].itertuples()
    }
    print("Building candidate features", len(rows), flush=True)
    data = examples(rows)
    OUT.mkdir(exist_ok=True, parents=True)
    parts = []
    for fold in FOLDS:
        model = fit(data, sorted(set(FOLDS) - {fold}))
        path = OUT / f"fold_{fold}.json.gz"
        model.save(path)
        part = evaluate(rows, truth, RangeV2.load(path), fold)
        print("Fold", fold, len(part), flush=True)
        parts.append(part)
    new = pd.concat(parts, ignore_index=True)
    scores = baseline.merge(new, on=IDS, how="outer", validate="one_to_one")
    if (
        len(scores) != len(baseline)
        or scores.v2.isna().any()
        or not scores.v2.between(0, 1, inclusive="right").all()
    ):
        raise ValueError("Mismatched ranges")
    scores.to_csv(OUT / "oof.csv.gz", index=False)
    report = compare(scores)
    report.to_csv(OUT / "comparison.csv", index=False)
    print(report.to_string(index=False), flush=True)
    fit(data, FOLDS).save(OUT / BUNDLE.name)


if __name__ == "__main__":
    run()
