"""Estimate each live opponent's marginal range using only their observed actions."""

from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import eval7
import numpy as np
import pandas as pd

from src.multiway import MOVES, OUT as MULTIWAY, public_decision
from src.replay import SEATS, parse_cards, replay_hand
from src.strength import DECK, known_cards

OUT = MULTIWAY.parent / "ranges"
BUNDLE = Path(__file__).resolve().parents[1] / "artifacts/ranges_v1.json.gz"
RANKS = "AKQJT98765432"
CARDS = tuple(r + s for r in RANKS for s in "cdhs")
PAIRS = tuple(combinations(CARDS, 2))
INDEX = {frozenset(pair): i for i, pair in enumerate(PAIRS)}
HOLDINGS = np.array(["".join(pair) for pair in PAIRS])
BITS = {card: 1 << i for i, card in enumerate(CARDS)}
MASKS = np.array([BITS[a] | BITS[b] for a, b in PAIRS], dtype=np.int64)
CARD_PAIRS = [(DECK[a], DECK[b]) for a, b in PAIRS]
ACTIONS = ("fold", "check", "call", "raise", "small", "medium", "large")
# Weights of the parent estimate, in equivalent observations, at each refinement.
PRIOR = (6.0, 12.0, 8.0, 14.0)


def starting_class(pair):
    a, b = sorted(pair, key=lambda card: RANKS.index(card[0]))
    suffix = "" if a[0] == b[0] else "s" if a[1] == b[1] else "o"
    return a[0] + b[0] + suffix


CLASSES = np.array([starting_class(pair) for pair in PAIRS])
CLASS_NAMES, CLASS_ID = np.unique(CLASSES, return_inverse=True)
CLASS_ID = CLASS_ID.reshape(-1)


def preflop_band(name):
    a, b = RANKS.index(name[0]), RANKS.index(name[1])
    if a == b:
        return a // 4
    return 4 + 12 * int(name.endswith("s")) + 3 * int(np.digitize(a, [1, 4, 8])) + min(b - a - 1, 2)


PRE_BANDS = np.array([preflop_band(name) for name in CLASS_NAMES])[CLASS_ID]


def blocked(cards):
    return (MASKS & sum(BITS[c] for c in cards)) != 0


@lru_cache(maxsize=512)
def buckets(board):
    """Candidate features at the time of the action. Never use later board cards."""
    if not board:
        return PRE_BANDS, CLASS_ID
    legal = np.flatnonzero(~blocked(board))
    shared = tuple(DECK[c] for c in board)
    scores = np.array([eval7.evaluate(CARD_PAIRS[i] + shared) for i in legal])
    _, bins, counts = np.unique(scores, return_inverse=True, return_counts=True)
    # Midranks give tied holdings the same strength decile, even on a board that plays.
    decile = ((counts.cumsum() - counts / 2) * 10 / len(legal)).astype(int)
    group = np.full(len(PAIRS), -1, dtype=int)
    group[legal] = decile[bins.reshape(-1)]
    flush_draw = np.zeros(len(PAIRS), dtype=bool)
    if len(board) < 5:
        for suit, count in Counter(c[1] for c in board).items():
            if count in (2, 3):
                flush_draw |= SUIT_COUNTS[suit] == 4 - count
    return group, 2 * group + flush_draw


SUIT_COUNTS = {s: np.array([int(a[1] == s) + int(b[1] == s) for a, b in PAIRS]) for s in "cdhs"}


def context(board, actor, to_call, high, pot, previous_aggressor, first):
    """Public situation before the opponent made the observed choice."""
    if not board:
        # At these stakes any preflop raise must put the high commitment above 100.
        kind = "option" if not to_call else "blind" if high == 100 else "raised"
        detail = f"{actor}-{int(high>350)}"
    else:
        kind = "facing" if to_call else "open"
        detail = f"{len(board)}-{int(previous_aggressor==actor)}-{int(to_call*2>pot) if to_call else int(first)}"
    return kind, detail


def move(kind, size):
    if kind == "bet":
        kind = "small" if size <= 0.5 else "medium" if size <= 1 else "large"
    return ACTIONS.index(kind)


def action_keys(kind, detail, coarse, fine):
    return (kind, f"{kind}/{coarse}", f"{kind}/{coarse}/{fine}", f"{kind}/{coarse}/{fine}/{detail}")


def training_examples(decisions, outcomes):
    """One action per training example. Only the acting seat's own holding is used."""
    cols = [
        "hand_id",
        "action_no",
        "fold",
        "actor",
        "hero_cards",
        "board",
        "pot",
        "to_call",
        "street_high",
        "previous_aggressor",
        "public_history",
    ]
    data = decisions[cols].merge(
        outcomes[["hand_id", "action_no", "action", "wager_fraction"]],
        on=["hand_id", "action_no"],
        validate="one_to_one",
        how="left",
    )
    for r in data.itertuples(index=False):
        board = parse_cards(r.board) if r.board else ()
        i = INDEX[frozenset(parse_cards(r.hero_cards))]
        coarse, fine = buckets(board)
        first = r.public_history.split("|")[-1].startswith("d db ")
        kind, detail = context(
            board, r.actor, r.to_call, r.street_high, r.pot, r.previous_aggressor, first
        )
        yield r.fold, action_keys(kind, detail, coarse[i], fine[i]), move(r.action, r.wager_fraction)


class RangeModel:
    """Smoothed action frequencies. Each opponent starts with equal mass on legal pairs."""

    def __init__(self, counts, folds):
        self.counts = counts
        self.folds = tuple(sorted(folds))
        self._cache = {}

    @classmethod
    def fit(cls, examples, folds):
        counts = {}
        for fold, keys, action in examples:
            if fold in folds:
                for key in keys:
                    counts.setdefault(key, np.zeros(len(ACTIONS), dtype=int))[action] += 1
        return cls(counts, folds)

    def likelihood(self, kind, detail, action, board):
        """Evaluate the probability of one public action for every candidate pair."""
        cache_key = kind, detail, action
        if cache_key not in self._cache:
            if kind in ("blind", "raised", "option"):
                coarse = np.array([preflop_band(s) for s in CLASS_NAMES])
            else:
                coarse = np.arange(20) // 2
            values = []
            for fine, broad in enumerate(coarse):
                choices = {"option": 2, "open": 4}.get(kind, 3)
                p = 1 / choices
                for key, mass in zip(action_keys(kind, detail, broad, fine), PRIOR, strict=True):
                    n = self.counts.get(key)
                    if n is not None:
                        p = (n[action] + mass * p) / (n.sum() + mass)
                values.append(p)
            self._cache[cache_key] = np.asarray(values)
        fine = buckets(board)[1]
        return np.where(fine >= 0, self._cache[cache_key][fine], 0.0)

    def save(self, path):
        import gzip

        meta = dict(
            version=1,
            actions=ACTIONS,
            prior=PRIOR,
            folds=self.folds,
            counts={k: v.tolist() for k, v in self.counts.items()},
        )
        with gzip.open(path, "wt") as f:
            json.dump(meta, f, sort_keys=True)

    @classmethod
    def load(cls, path=BUNDLE):
        import gzip

        with gzip.open(path, "rt") as f:
            obj = json.load(f)
        if obj["version"] != 1 or tuple(obj["actions"]) != ACTIONS or tuple(obj["prior"]) != PRIOR:
            raise ValueError("Incompatible range model")
        return cls({k: np.asarray(v) for k, v in obj["counts"].items()}, obj["folds"])

    def predict(self, hero, cards, actions, *, preflop_only=False):
        """Return a DataFrame per live opponent from one legal public decision prefix."""
        actions = list(actions)
        row, rivals = public_decision(hero, cards, actions)
        board = parse_cards(row["board"]) if row["board"] else ()
        holes, board = known_cards(row["hero_cards"], board)
        live = [r["opponent"] for r in rivals]
        weights = {s: np.ones(len(PAIRS)) for s in live}
        table = dict(
            variant="NT",
            players=SEATS,
            antes=[0] * 6,
            starting_stacks=[10000] * 6,
            blinds_or_straddles=[50, 100, 0, 0, 0, 0],
            source_path="range prefix",
            actions=actions,
        )
        frames = replay_hand(table)
        for before, after in zip(frames, frames[1:]):
            seat = after.raw.split()[0]
            s = before.state
            if seat not in weights or after.kind not in MOVES or (preflop_only and s.board):
                continue
            previous = s.last_wager.seat if s.last_wager else None
            kind, detail = context(
                s.board,
                seat,
                s.to_call(seat),
                max(s.contributions),
                s.pot,
                previous,
                before.kind == "board",
            )
            size = after.state.last_wager.pot_fraction if after.kind == "bet" else None
            weights[seat] *= self.likelihood(kind, detail, move(after.kind, size), s.board)
        legal = ~blocked(holes + board)
        return {
            s: pd.DataFrame(
                dict(
                    holding=HOLDINGS[legal],
                    hand_class=CLASSES[legal],
                    probability=normalize(w, legal)[legal],
                )
            )
            for s, w in weights.items()
        }


def normalize(weights, legal):
    p = np.where(legal, weights, 0.0)
    total = p.sum()
    if not np.isfinite(total) or total <= 0 or (p[legal] <= 0).any():
        raise ValueError("Invalid candidate weights")
    return p / total
