"""Hold'em scenarios with optional current-street commitments and side pots."""

from itertools import combinations
from random import Random
from typing import Annotated

import eval7
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.play import pot_layers
from src.strength import DECK

Hole = Annotated[list[str], Field(min_length=2, max_length=2)]


Chips = Annotated[int, Field(ge=0, le=1_000_000_000)]


class SeatBet(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    stack: Chips
    bet: Chips
    folded: bool = False


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    hero: Hole
    board: list[str] = Field(default_factory=list, max_length=5)
    opponents: list[Hole | None] = Field(min_length=1, max_length=5)

    pot: Chips = 0
    seats: list[SeatBet] | None = Field(default=None, min_length=2, max_length=6)

    @model_validator(mode="after")
    def valid_deck(self):
        if len(self.board) not in (0, 3, 4, 5):
            raise ValueError("Choose zero, three, four or five community cards.")
        cards = self.hero + self.board + [c for pair in self.opponents if pair for c in pair]
        if len(set(cards)) != len(cards) or not set(cards).issubset(DECK):
            raise ValueError("Every card must be valid and appear only once.")
        if self.seats is not None:
            if len(self.seats) != 1 + len(self.opponents):
                raise ValueError("Provide one stack and bet per player, starting with hero.")
            if all(row.folded for row in self.seats):
                raise ValueError("At least one player must stay in the hand.")
            if any(row.bet > row.stack for row in self.seats):
                raise ValueError("A bet cannot exceed the player's starting chips.")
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


def project_bets(rows, pot, live):
    """Match live wagers up to each stack. Already folded bets stay committed."""
    high = max(rows[i].bet for i in live)
    paid = [row.bet if row.folded else min(row.stack, high) for row in rows]
    calls = [paid[i] - row.bet for i, row in enumerate(rows)]
    refunds = [0] * len(rows)
    # Chips from prior streets belong to every live player. Folded-only
    # excess in a manually edited scenario is dead money in the main pot.
    amounts = {tuple(live): pot}
    padded = paid + [0] * (6 - len(rows))
    for eligible, amount, refund in pot_layers(padded, live, 5):
        if not eligible:
            amounts[tuple(live)] += amount
        elif refund:
            refunds[eligible[0]] += amount
        else:
            key = tuple(eligible)
            amounts[key] = amounts.get(key, 0) + amount
    pots = [dict(eligible=list(key), amount=value) for key, value in amounts.items() if value]
    return dict(current=pot + sum(row.bet for row in rows), calls=calls, refunds=refunds,
                final=sum(p["amount"] for p in pots), pots=pots)


def sandbox_equity(scenario: Scenario):
    """Calculate showdown shares and expected chips after projected calls."""
    board = [DECK[c] for c in scenario.board]
    hands = [[DECK[c] for c in pair] if pair else None
             for pair in [scenario.hero, *scenario.opponents]]
    rows = scenario.seats or [SeatBet(stack=0, bet=0) for _ in hands]
    live = [i for i, row in enumerate(rows) if not row.folded]
    betting = project_bets(rows, scenario.pot, live)
    # A known folded hand blocks cards. Unknown folded cards integrate out.
    known = set(board + [card for hand in hands if hand for card in hand])
    unseen = [c for c in DECK.values() if c not in known]
    unknown = sum(hands[i] is None for i in live)
    if len(live) == 1:
        method, deals = "exact", [()]
    else:
        method, deals = _deals(unseen, 5 - len(board), unknown)
    wins, splits, shares = [0] * len(hands), [0] * len(hands), [0.] * len(hands)
    awards = [0.] * len(hands)
    scores = [0] * len(hands)
    for total, cards in enumerate(deals, 1):
        if len(live) > 1:
            final = board + list(cards[2 * unknown:])
            offset = 0
            for i in live:
                hand = hands[i]
                if hand is None:
                    hand = list(cards[offset:offset + 2])
                    offset += 2
                scores[i] = eval7.evaluate(hand + final)
        best = max(scores[i] for i in live)
        winners = [i for i in live if scores[i] == best]
        for i in winners:
            (wins if len(winners) == 1 else splits)[i] += 1
            shares[i] += 1 / len(winners)
        for pot in betting["pots"]:
            eligible = pot["eligible"]
            if eligible == live:
                paid = winners
            else:
                top = max(scores[i] for i in eligible)
                paid = [i for i in eligible if scores[i] == top]
            for i in paid:
                awards[i] += pot["amount"] / len(paid)

    players = []
    for i, row in enumerate(rows):
        payout = awards[i] / total
        eligible = sum(p["amount"] for p in betting["pots"] if i in p["eligible"])
        players.append(dict(win=wins[i] / total, tie=splits[i] / total,
                            loss=(total - wins[i] - splits[i]) / total,
                            equity=shares[i] / total, payout=payout, eligible=eligible,
                            pot_share=payout / betting["final"] if betting["final"] else shares[i] / total))
    return dict(method=method, deals=total, players=players, betting=betting)
