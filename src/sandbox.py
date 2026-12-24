"""Card-only Hold'em scenarios. All players reach one shared showdown."""

from itertools import combinations
from random import Random
from typing import Annotated

import eval7
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.strength import DECK

Hole = Annotated[list[str], Field(min_length=2, max_length=2)]


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    hero: Hole
    board: list[str] = Field(default_factory=list, max_length=5)
    opponents: list[Hole | None] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def valid_deck(self):
        if len(self.board) not in (0, 3, 4, 5):
            raise ValueError("Choose zero, three, four or five community cards.")
        cards = self.hero + self.board + [c for pair in self.opponents if pair for c in pair]
        if len(set(cards)) != len(cards) or not set(cards).issubset(DECK):
            raise ValueError("Every card must be valid and appear only once.")
        return self


def _deals(unseen, missing, unknown):
    # Assign unknown pairs first, then complete the board. Unordered pairs and
    # unordered runouts have equal weight because only showdown matters.
    if unknown == 0 and missing <= 2:
        return "exact", combinations(unseen, missing)
    if unknown == 1 and missing == 0:
        return "exact", combinations(unseen, 2)
    if unknown == 1 and missing == 1:
        return "exact", (pair + (river,) for pair in combinations(unseen, 2)
                         for river in unseen if river not in pair)
    # Use a local seed for reproducible comparisons, independent of Play.
    rng = Random(42)
    return "sampled", (rng.sample(unseen, missing + 2 * unknown) for _ in range(10_000))


def sandbox_equity(scenario: Scenario):
    """Compute outright wins, shared wins and fractional pot shares per seat."""
    board = [DECK[c] for c in scenario.board]
    hands = [[DECK[c] for c in pair] if pair else None
             for pair in [scenario.hero, *scenario.opponents]]
    known = set(board + [card for hand in hands if hand for card in hand])
    unseen = [c for c in DECK.values() if c not in known]
    unknown = hands.count(None)
    method, deals = _deals(unseen, 5 - len(board), unknown)
    wins, splits, shares = [0] * len(hands), [0] * len(hands), [0.] * len(hands)
    for total, cards in enumerate(deals, 1):
        final = board + list(cards[2 * unknown:])
        offset = 0
        scores = []
        for hand in hands:
            if hand is None:
                hand = list(cards[offset:offset + 2])
                offset += 2
            scores.append(eval7.evaluate(hand + final))
        best = max(scores)
        count = scores.count(best)
        for seat, score in enumerate(scores):
            if score == best:
                (wins if count == 1 else splits)[seat] += 1
                shares[seat] += 1 / count
    players = [dict(win=w / total, tie=t / total, loss=(total - w - t) / total,
                    equity=share / total)
               for w, t, share in zip(wins, splits, shares, strict=True)]
    return dict(method=method, deals=total, players=players)
