"""Check Play prefix parity and the downstream strict-lead task on development folds."""

from functools import lru_cache
from random import Random

import eval7
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.multiway import KEY, SEATS, load
from src.multiway_audit import audit
from src.play import Hand
from src.range_v2 import RangeV2
from src.range_v2_cv import FOLDS, OUT, V1_OUT, context
from src.ranges import (
    CARD_PAIRS,
    HOLDINGS,
    INDEX,
    RangeModel,
    blocked,
    context as v1_context,
    move,
    normalize,
    parse_cards,
)
from src.strength import DECK


def play_prefix(row):
    """Translate one public PHH prefix into Play frames without dealing any recorded rivals."""
    hand = Hand([10000] * 6, 50, 100, SEATS.index(row.actor), row.hero_cards, rng=Random(42))
    frames = [hand.view()]
    for raw in row.public_history.split("|") if row.public_history else []:
        seat, token, *args = raw.split()
        if token == "db":
            if hand.actor is not None:
                raise ValueError("Unexpected board")
            cards = list(parse_cards(args[0]))
            hand.deck[-len(cards) - 1 : -1] = cards[::-1]
            hand.advance()
        else:
            if hand.actor != SEATS.index(seat):
                raise ValueError("Turn order mismatch")
            if token == "f":
                hand.act("fold")
            elif token == "cc":
                hand.act("call" if hand.options()["to_call"] else "check")
            elif token == "cbr":
                hand.act("bet" if "bet" in hand.options()["legal_actions"] else "raise", int(args[0]))
            else:
                raise ValueError("Not public")
        frames.append(hand.view())
    if hand.actor != hand.hero or hand.pot != row.pot or "".join(hand.board) != row.board:
        raise ValueError("Decision mismatch")
    return dict(frames=frames, events=list(hand.events))


def check_adapter(rows, truth, scores, model):
    chosen = rows.groupby("street").sample(n=25, random_state=42)
    errors = []
    for r in chosen.itertuples():
        hand = play_prefix(r)
        dist = model.predict_play(hand, len(hand["frames"]) - 1)
        if set(dist) != set(r.active.split()) - {r.actor}:
            raise ValueError("Live seats mismatch")
        for seat, frame in dist.items():
            observed = frame.set_index("holding").at[truth[r.hand_id, seat], "probability"]
            errors.append(abs(observed - scores.at[(r.hand_id, r.action_no, seat), "v2"]))
    if not max(errors) < 1e-12:
        raise ValueError(f"Review vs OOF discrepancy {max(errors)}")
    return dict(decisions=len(chosen), holdings=len(errors), max_error=max(errors))


@lru_cache(maxsize=4)
def ranks(board):
    shared = tuple(DECK[c] for c in board)
    scores = np.zeros(len(CARD_PAIRS), dtype=int)
    for i in np.flatnonzero(~blocked(board)):
        scores[i] = eval7.evaluate(CARD_PAIRS[i] + shared)
    return scores


def strict_leads(rows, v1, v2):
    last = None
    for r in rows.sort_values(KEY).itertuples():
        if last != r.hand_id:
            last, weights = r.hand_id, {}
        spot = context(r)
        if spot.board and r.n_active == 2:
            cards = parse_cards(r.hero_cards)
            legal = ~blocked(cards + spot.board)
            scores = ranks(spot.board)
            lower = scores < scores[INDEX[frozenset(cards)]]
            (rival,) = set(r.active.split()) - {r.actor}
            probs = [float(normalize(w, legal)[lower].sum()) for w in weights[rival]]
            yield (r.family, r.fold, r.street, r.target_ahead, *probs)
        if r.action != "fold":
            kind, detail = v1_context(
                spot.board, r.actor, r.to_call, r.street_high, r.pot, r.previous_aggressor, spot.first
            )
            factors = np.stack(
                [
                    v1.likelihood(kind, detail, move(r.action, r.wager_fraction), spot.board),
                    v2.likelihood(spot, spot.label(r.action, r.wager_fraction)),
                ]
            )
            weights[r.actor] = weights.get(r.actor, 1.0) * factors


@threadpool_limits.wrap(limits=1)
def run():
    tables = load()
    audit(tables)
    rows = tables["decisions"].join(tables["outcomes"][["action", "wager_fraction", "target_ahead"]])
    truth = {
        (r.hand_id, r.seat): HOLDINGS[INDEX[frozenset(parse_cards(r.cards))]]
        for r in tables["private"].itertuples()
    }
    scores = pd.read_csv(OUT / "oof.csv.gz").set_index(KEY + ["opponent"])
    if not scores.index.is_unique:
        raise ValueError("Duplicate range forecasts")
    checks, lead = [], []
    for fold in FOLDS:
        part = rows[rows.fold == fold]
        v1 = RangeModel.load(V1_OUT / f"fold_{fold}.json.gz")
        v2 = RangeV2.load(OUT / f"fold_{fold}.json.gz")
        if v1.folds != v2.folds or set(v2.folds) != set(FOLDS) - {fold}:
            raise ValueError("Fold leakage")
        checks.append(dict(fold=fold, **check_adapter(part, truth, scores, v2)))
        print(checks[-1], flush=True)
        lead.extend(strict_leads(part, v1, v2))
    pd.DataFrame(checks).to_csv(OUT / "play_checks.csv", index=False)
    d = pd.DataFrame(lead, columns=["family", "fold", "street", "y", "v1", "v2"])
    if len(d) != 21551 or d.isna().any().any():
        raise ValueError("Incorrect heads-up cohort")
    records = []
    for street, part in [("all", d), *d.groupby("street")]:
        p = part[["v1", "v2"]].to_numpy().clip(1e-15, 1 - 1e-15)
        y = part.y.to_numpy()[:, None]
        for metric, loss in [("log_loss", -np.log(np.where(y, p, 1 - p))), ("brier", (y - p) ** 2)]:
            diff = pd.Series(loss[:, 0] - loss[:, 1], index=part.index)
            family = diff.groupby(part.family)
            k = family.ngroups
            mult = np.random.default_rng(42).multinomial(k, np.full(k, 1 / k), 5000)
            lo, hi = np.quantile(
                (mult @ family.sum().to_numpy()) / (mult @ family.size().to_numpy()), [0.025, 0.975]
            )
            records.append(
                dict(
                    street=street,
                    decisions=len(part),
                    metric=metric,
                    v1=loss[:, 0].mean(),
                    v2=loss[:, 1].mean(),
                    difference=diff.mean(),
                    low=lo,
                    high=hi,
                )
            )
    report = pd.DataFrame(records)
    report.to_csv(OUT / "heads_up.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    run()
