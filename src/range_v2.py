"""Candidate-conditioned betting likelihoods for six-seat opponent ranges."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
from math import log1p

import eval7
import numpy as np
import pandas as pd

from src.bots import STYLES
from src.ranges import (
    BUNDLE as V1,
    CARD_PAIRS,
    CLASSES,
    CLASS_ID,
    CLASS_NAMES,
    HOLDINGS,
    PAIRS,
    RANKS,
    SUIT_COUNTS,
    blocked,
)
from src.strength import DECK, known_cards
from src.table import POSITIONS

BUNDLE = V1.with_name("ranges_v2.json.gz")
BOT_BUNDLE = BUNDLE.with_name("ranges_play_v2.json.gz")
C = 0.25
HEADS = {
    "blind": ("fold", "call", "raise"),
    "option": ("check", "raise"),
    "raised": ("fold", "call", "raise"),
    "open": ("check", "small", "medium", "large"),
    "facing": ("fold", "call", "raise"),
}
# Play bots randomize sizing after deciding to bet.
BOT_HEADS = {**HEADS, "open": ("check", "bet")}
# Limit interactions to the first few card and public features.
NC, NP = 5, 6


def preflop_features():
    hi, lo = np.array([[14 - RANKS.index(r) for r in name[:2]] for name in CLASS_NAMES]).T
    suited = np.array([name.endswith("s") for name in CLASS_NAMES])
    gap = hi - lo
    ranks = np.arange(2, 15)
    return np.column_stack(
        [
            hi / 14,
            lo / 14,
            hi == lo,
            suited,
            gap <= 2,
            (hi == lo) * hi / 14,
            (hi == 14) & (lo <= 5),
            (gap <= 2) & suited,
            (lo >= 10),
            (lo >= 10) & suited,
            hi[:, None] == ranks,
            lo[:, None] == ranks,
            gap[:, None] == np.arange(6),
            0.5 * np.eye(len(CLASS_NAMES)),
        ]
    )


PREFLOP = preflop_features()
RANK_MASK = {rank: 1 << i for i, rank in enumerate(RANKS)}
PAIR_MASK = np.array([RANK_MASK[a[0]] | RANK_MASK[b[0]] for a, b in PAIRS])
STRAIGHTS = [(31 << i) for i in range(9)] + [1 | (15 << 9)]  # Include A2345.


def softmax(logits, axis=None):
    weights = np.exp(logits - np.max(logits, axis=axis, keepdims=True))
    return weights / weights.sum(axis=axis, keepdims=True)


def straight_draws():
    """Count distinct ranks that complete a straight on the next card."""
    masks = np.arange(1 << 13)
    missing = np.zeros_like(masks)
    made = np.zeros(len(masks), dtype=bool)
    for window in STRAIGHTS:
        need = window & ~masks
        made |= need == 0
        missing |= np.where((need & (need - 1)) == 0, need, 0)
    return np.array([int(bits).bit_count() for bits in missing]) * ~made


OUT_RANKS = straight_draws()


@lru_cache(maxsize=12)
def card_features(board):
    """One row per class preflop or per holding postflop, on this board only."""
    if not board:
        return PREFLOP
    ids = np.flatnonzero(~blocked(board))
    shared = tuple(DECK[c] for c in board)
    scores = np.array([eval7.evaluate(CARD_PAIRS[i] + shared) for i in ids])
    _, inv, count = np.unique(scores, return_inverse=True, return_counts=True)
    strength = np.zeros(len(PAIRS))
    strength[ids] = ((count.cumsum() - count / 2) / len(ids))[inv.reshape(-1)]
    flush = np.zeros(len(PAIRS), dtype=bool)
    draws = np.zeros(len(PAIRS), dtype=int)
    if len(board) < 5:
        for suit, n in Counter(c[1] for c in board).items():
            if n in (2, 3):
                flush |= SUIT_COUNTS[suit] == 4 - n
        board_mask = sum({RANK_MASK[c[0]] for c in board})
        draws = OUT_RANKS[PAIR_MASK | board_mask]
    category = np.zeros(len(PAIRS), dtype=int)
    category[ids] = scores >> 24
    return np.column_stack(
        [
            strength,
            strength >= 0.9,
            flush,
            draws > 0,
            category >= 1,
            draws >= 2,
            strength >= 0.97,
            strength >= 0.99,
            (strength[:, None] * 10).astype(int) == np.arange(10),
            category[:, None] == np.arange(9),
            PREFLOP[CLASS_ID, :4],
        ]
    )


@dataclass(frozen=True)
class Spot:
    board: tuple
    position: int  # SB, BB, UTG, HJ, CO, BTN
    high: int
    call: int
    pot: int
    committed: int
    active: int
    initiative: bool
    first: bool
    can_raise: bool
    big: int = 100

    @classmethod
    def from_frame(cls, before, previous, first):
        seat = before["actor"]
        actor = next(p for p in before["players"] if p["seat"] == seat)
        return cls(
            tuple(before["board"]),
            POSITIONS.index(actor["position"]),
            before["high"],
            before["to_call"],
            before["pot"],
            actor["street_commitment"],
            sum(not p["folded"] for p in before["players"]),
            previous == seat,
            first,
            "raise" in before["legal_actions"],
            before["big"],
        )

    @property
    def head(self):
        if self.board:
            return "facing" if self.call else "open"
        if not self.call:
            return "option"
        return "blind" if self.high == self.big else "raised"

    def public(self):
        price = self.call / (self.pot + self.call)
        size = log1p(self.high / self.big)
        if self.board:
            core = [
                price * 3,
                self.initiative,
                self.first,
                self.active > 2,
                len(self.board) == 4,
                len(self.board) == 5,
            ]
        else:
            core = [
                self.position == 1,
                self.position == 0,
                self.position == 5,
                self.high > 3.5 * self.big,
                self.committed > self.big,
                price * 3,
            ]
        return np.array(
            [
                *core,
                size,
                log1p(self.pot / self.big),
                log1p(self.committed / self.big),
                self.active / 6,
                self.can_raise,
                *[i == self.position for i in range(6)],
            ]
        )

    def label(self, action, fraction):
        if action == "bet":
            return "small" if fraction <= 0.5 else "medium" if fraction <= 1 else "large"
        return action


def bot_public(spot, style):
    # All zeros denotes an unknown style. The model sees this case during training.
    return np.append(spot.public(), [style == name for name in STYLES])


def design(public, cards):
    interactions = public[:, :NP, None] * cards[:, None, :NC]
    return np.column_stack([public, cards, interactions.reshape(len(public), -1)])


class RangeV2:
    def __init__(self, heads, folds):
        self.heads = heads
        self.folds = tuple(sorted(folds))
        self.actions = BOT_HEADS if self.folds == (0,) else HEADS

    def likelihood(self, spot, action, style=None):
        """Compute all candidate likelihoods from the same public decision context."""
        names = self.actions[spot.head]
        if spot.head == "open" and "bet" in names and action in HEADS["open"][1:]:
            action = "bet"
        w, bias = self.heads[spot.head]
        public = bot_public(spot, style) if self.actions is BOT_HEADS else spot.public()
        cards = card_features(spot.board)
        start = len(public)
        end = start + cards.shape[1]
        # Contract the interaction coefficients before scoring up to 1,326 candidates.
        beta = w[:, start:end].copy()
        beta[:, :NC] += np.einsum("ijk,j->ik", w[:, end:].reshape(-1, NP, NC), public[:NP])
        logits = cards @ beta.T + (w[:, :start] @ public + bias)
        if not spot.can_raise and "raise" in names:
            logits[:, names.index("raise")] = -np.inf
        p = softmax(logits, axis=1)[:, names.index(action)]
        return p if spot.board else p[CLASS_ID]

    def _play_weights(self, hand, cursor, styles):
        """Read public actions strictly before cursor. Frame zero already includes both blinds."""
        if not 0 <= cursor < len(hand["frames"]):
            raise ValueError("Unknown decision frame")
        current = hand["frames"][cursor]
        if current["actor"] != current["hero"] or current["result"]:
            raise ValueError("Select a pending hero decision")
        holes, board = known_cards(current["hero_cards"], current["board"])
        legal = ~blocked(holes + board)
        weights = {
            p["seat"]: np.zeros(len(PAIRS))
            for p in current["players"]
            if not p["folded"] and p["seat"] != current["hero"]
        }
        previous = None
        for i in range(cursor):
            before, event = hand["frames"][i], hand["events"][i + 2]
            seat, action = event.get("seat"), event["action"]
            if seat != before["actor"]:
                raise ValueError("Frame and event disagree")
            if seat in weights:
                spot = Spot.from_frame(before, previous, "cards" in hand["events"][i + 1])
                size = event["amount"] / spot.pot if action == "bet" else None
                p = self.likelihood(spot, spot.label(action, size), (styles or {}).get(seat))
                weights[seat] += np.log(np.maximum(p, 1e-300))
            if action in ("bet", "raise"):
                previous = seat
        return holes, board, legal, weights

    def live_ranges(self, hand, cursor, styles):
        """Keep aligned pair IDs throughout live inference, avoiding five DataFrame round trips."""
        from src.equity import RangeSet

        holes, board, legal, weights = self._play_weights(hand, cursor, styles)
        seats = tuple(sorted(weights))
        probs = np.zeros((len(seats), len(PAIRS)))
        for i, seat in enumerate(seats):
            probs[i, legal] = softmax(weights[seat][legal])
            probs[i] /= probs[i].sum()
        return RangeSet(holes, board, seats, probs)

    def predict_play(self, hand, cursor, styles=None):
        _, _, legal, weights = self._play_weights(hand, cursor, styles)
        return {
            seat: pd.DataFrame(
                dict(holding=HOLDINGS[legal], hand_class=CLASSES[legal], probability=softmax(w[legal]))
            )
            for seat, w in weights.items()
        }

    def save(self, path):
        payload = dict(
            version=2,
            actions=self.actions,
            folds=self.folds,
            C=C,
            heads={k: [w.tolist(), b.tolist()] for k, (w, b) in self.heads.items()},
        )
        if self.actions is BOT_HEADS:
            payload["styles"] = STYLES
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            gzip.compress(json.dumps(payload, sort_keys=True, allow_nan=False).encode(), mtime=0)
        )

    @classmethod
    def load(cls, path=BUNDLE):
        payload = json.loads(gzip.decompress(path.read_bytes()))
        actions = BOT_HEADS if payload["folds"] == [0] else HEADS
        if (
            payload["version"] != 2
            or payload["actions"] != {k: list(v) for k, v in actions.items()}
            or (actions is BOT_HEADS and payload.get("styles") != list(STYLES))
            or set(payload["heads"]) != set(HEADS)
        ):
            raise ValueError("Unexpected range model schema")
        heads = {}
        for key, (weights, bias) in payload["heads"].items():
            w, b = np.asarray(weights, dtype=float), np.asarray(bias, dtype=float)
            cards = card_features(("As", "Kd", "2h")) if key in ("open", "facing") else PREFLOP
            n = len(actions[key])
            width = 17 + cards.shape[1] + NP * NC
            if actions is BOT_HEADS:
                width += len(STYLES)
            if (
                w.shape != (n, width)
                or b.shape != (n,)
                or not np.isfinite(w).all()
                or not np.isfinite(b).all()
            ):
                raise ValueError(f"Invalid {key} range coefficients")
            heads[key] = w, b
        return cls(heads, payload["folds"])


@lru_cache(maxsize=2)
def practice_model(mode="trained"):
    path, folds = {"trained": (BUNDLE, (1, 2, 3, 4, 5)), "bots": (BOT_BUNDLE, (0,))}[mode]
    model = RangeV2.load(path)
    if model.folds != folds:
        raise ValueError("Unexpected range model training set")
    return model
