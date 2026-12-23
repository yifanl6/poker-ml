"""Cross-fit opponent ranges and evaluate their mass on recorded holdings."""

import numpy as np
import pandas as pd

from src.multiway import KEY, load
from src.multiway_audit import audit
from src.ranges import (
    BUNDLE,
    OUT,
    INDEX,
    RangeModel,
    blocked,
    context,
    move,
    normalize,
    parse_cards,
    training_examples,
)

FOLDS = (1, 2, 3, 4, 5)
MODELS = ("uniform", "preflop_only", "full")


def mass_coverage(p, actual):
    """Fractional boundary ties for highest-probability sets of exact target mass."""
    mass_above = p[p > p[actual]].sum()
    mass_tied = p[actual] * np.count_nonzero(p == p[actual])
    return tuple(min(1.0, max(0.0, (target - mass_above) / mass_tied)) for target in (0.5, 0.9))


def evaluate_holding(weights, legal, actual, n):
    """Negative log score and multiclass Brier components for one exact holding."""
    if weights is None:
        return 1 / n, 1 - 1 / n, (0.5, 0.9)
    p = normalize(weights, legal)
    if abs(p.sum() - 1) > 1e-12 or p[~legal].any():
        raise ValueError("Range not normalized or assigned blocked cards")
    return p[actual], 1 - 2 * p[actual] + np.dot(p, p), mass_coverage(p, actual)


def predict_fold(tables, model, fold):
    """Score first, then update exactly one seat with the now-observed action."""
    if fold in model.folds or set(model.folds) != set(FOLDS) - {fold}:
        raise ValueError("Unexpected fitting folds")
    d = tables["decisions"]
    selected = d[d.fold.eq(fold)].merge(
        tables["outcomes"][KEY + ["action", "wager_fraction"]], on=KEY, how="left", validate="one_to_one"
    )
    selected = selected.sort_values(KEY)
    labels = tables["private"]
    truth = {
        (r.hand_id, r.seat): INDEX[frozenset(parse_cards(r.cards))]
        for r in labels[labels.hand_id.isin(selected.hand_id)].itertuples()
    }
    hand, results = None, []
    for r in selected.itertuples():
        if r.hand_id != hand:
            hand = r.hand_id
            weights, prior, seen, post = {}, {}, {}, {}
        board = parse_cards(r.board) if r.board else ()
        legal = ~blocked(parse_cards(r.hero_cards) + board)
        n = int(legal.sum())
        if n != {0: 1225, 3: 1081, 4: 1035, 5: 990}[len(board)]:
            raise ValueError("Bad blocker count")
        for opponent in r.active.split():
            if opponent == r.actor:
                continue
            # Opponent cards only index the completed forecast for scoring.
            actual = truth[hand, opponent]
            if not legal[actual]:
                raise ValueError("Impossible label")
            base, bs, coverage = evaluate_holding(prior.get(opponent), legal, actual, n)
            if post.get(opponent):
                full, fs, coverage = evaluate_holding(weights[opponent], legal, actual, n)
            else:
                full, fs = base, bs
            results.append(
                (
                    hand,
                    r.action_no,
                    opponent,
                    r.family,
                    fold,
                    r.street,
                    r.n_active,
                    seen.get(opponent, 0),
                    post.get(opponent, 0),
                    n,
                    1 / n,
                    base,
                    full,
                    1 - 1 / n,
                    bs,
                    fs,
                    *coverage,
                )
            )
        # No hidden information enters the next state. This row's move is now public.
        if r.action != "fold":
            first = r.public_history.split("|")[-1].startswith("d db ")
            kind, detail = context(
                board, r.actor, r.to_call, r.street_high, r.pot, r.previous_aggressor, first
            )
            factor = model.likelihood(kind, detail, move(r.action, r.wager_fraction), board)
            weights[r.actor] = weights.get(r.actor, 1.0) * factor
            seen[r.actor] = seen.get(r.actor, 0) + 1
            if board:
                post[r.actor] = post.get(r.actor, 0) + 1
            else:
                prior[r.actor] = weights[r.actor]
    return pd.DataFrame(
        results,
        columns=KEY
        + [
            "opponent",
            "family",
            "fold",
            "street",
            "n_active",
            "actions_seen",
            "post_actions",
            "legal_count",
            *MODELS,
            *[m + "_brier" for m in MODELS],
            "cover50",
            "cover90",
        ],
    )


def run():
    tables = load()
    audit(tables)
    examples = list(training_examples(tables["decisions"], tables["outcomes"]))
    print("Training actions", len(examples), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for fold in FOLDS:
        model = RangeModel.fit(examples, sorted(set(FOLDS) - {fold}))
        scores = predict_fold(tables, model, fold)
        model.save(OUT / f"fold_{fold}.json.gz")
        print(fold, len(scores), flush=True)
        parts.append(scores)
    scores = pd.concat(parts, ignore_index=True)
    keys = KEY + ["opponent"]
    expected = tables["opponents"][keys + ["actions_so_far"]].rename(
        columns={"actions_so_far": "actions_seen"}
    )
    pd.testing.assert_frame_equal(
        scores[expected.columns].sort_values(keys, ignore_index=True),
        expected.sort_values(keys, ignore_index=True),
    )
    scores.to_csv(OUT / "oof.csv.gz", index=False)
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    RangeModel.fit(examples, FOLDS).save(BUNDLE)
    return scores


if __name__ == "__main__":
    run()
