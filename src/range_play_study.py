"""Measure transfer to the practice policy on independent synthetic hands only."""

from random import Random

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.bots import STYLES
from src.play import Hand
from src.range_v2 import BOT_BUNDLE, BOT_HEADS, RangeV2, Spot, bot_public, card_features, design
from src.range_v2_cv import OUT, fit
from src.ranges import HOLDINGS, INDEX, CLASS_ID
from src.replay import SEATS

TRAIN = 4000
TEST = 1000


def deal(rng, number):
    stacks = [10000] * 6 if number % 2 else [rng.randrange(20, 201) * 100 for _ in SEATS]
    # Use independent draws with replacement, as in Mixed and Hidden tables.
    styles = {seat: rng.choice(STYLES) for seat in SEATS}
    hand = Hand(stacks, 50, 100, number % 6, rng=rng, personalities=styles)
    frames = [hand.view()]
    while not hand.result:
        if hand.actor == hand.hero:
            hand.act(*hand.bot_decision())
        else:
            hand.advance()
        frames.append(hand.view())
    # Mask one in three whole lineups for the unknown-style case.
    visible = styles if number % 3 else {}
    return dict(frames=frames, events=list(hand.events)), hand.holes, visible


def train():
    rng = Random(731)
    groups = {}
    for number in range(TRAIN):
        hand, holes, visible = deal(rng, number)
        previous = None
        for i, event in enumerate(hand["events"][2:]):
            if not event.get("seat"):
                continue
            frame = hand["frames"][i]
            seat = event["seat"]
            spot = Spot.from_frame(frame, previous, "cards" in hand["events"][i + 1])
            action = event["action"]
            if action in ("bet", "raise"):
                previous = seat
            idx = INDEX[frozenset(holes[SEATS.index(seat)])]
            cards = card_features(spot.board)[idx if spot.board else CLASS_ID[idx]].copy()
            public = bot_public(spot, visible.get(seat))
            groups.setdefault(spot.head, []).append((public, cards, action))
        if (number + 1) % 1000 == 0:
            print("Training hands", number + 1, flush=True)
    data = {}
    for kind, rows in groups.items():
        public, cards, y = zip(*rows)
        data[kind] = (
            np.zeros(len(y), dtype=int),
            design(np.stack(public), np.stack(cards)),
            np.asarray(y),
        )
    model = fit(data, [0], BOT_HEADS, max_iter=1500)
    model.save(OUT / BOT_BUNDLE.name)
    return RangeV2.load(OUT / BOT_BUNDLE.name)


def score(models):
    rng = Random(16231)
    result = []
    for number in range(TEST):
        hand, holes, visible = deal(rng, number)
        for cursor, frame in enumerate(hand["frames"][:-1]):
            if frame["actor"] != frame["hero"]:
                continue
            predictions = [m.predict_play(hand, cursor, visible) for m in models]
            for seat, dist in predictions[0].items():
                actual = HOLDINGS[INDEX[frozenset(holes[SEATS.index(seat)])]]
                (idx,) = np.flatnonzero(dist.holding.to_numpy() == actual)
                masses = [1 / len(dist)] + [p[seat].probability.iat[idx] for p in predictions]
                result.append((number, cursor, frame["street"], *[-np.log(p) for p in masses]))
    d = pd.DataFrame(result, columns=["hand", "cursor", "street", "uniform", "professional", "bots"])
    decisions = d.groupby(["hand", "cursor", "street"]).mean().reset_index()
    print(decisions.groupby("street")[["uniform", "professional", "bots"]].mean(), flush=True)
    print("Total", len(decisions), len(d), flush=True)
    print(decisions.groupby(decisions.hand.mod(3).ne(0).rename("visible"))[
        ["uniform", "professional", "bots"]
    ].mean(), flush=True)
    g = decisions.groupby("hand")
    totals = g[["uniform", "professional", "bots"]].sum().to_numpy()
    k = len(totals)
    weights = np.random.default_rng(42).multinomial(k, np.full(k, 1 / k), 5000)
    means = (weights @ totals) / (weights @ g.size().to_numpy())[:, None]
    rows = []
    for j, name in enumerate(["uniform", "professional", "bots"]):
        lo, hi = np.quantile(means[:, j] - means[:, 2], [0.025, 0.975])
        rows.append(
            dict(
                model=name,
                hands=k,
                decisions=len(decisions),
                log_loss=decisions[name].mean(),
                gain_vs_model=(decisions[name] - decisions.bots).mean(),
                low=lo,
                high=hi,
            )
        )
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "bot_comparison_v2.csv", index=False)
    print(report.to_string(index=False))


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    score([RangeV2.load(), train()])


if __name__ == "__main__":
    run()
