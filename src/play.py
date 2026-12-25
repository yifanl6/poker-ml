"""Live six-handed no-limit hold'em. Seat indices stay fixed as the button moves."""
from collections import deque
from random import Random
from secrets import SystemRandom

import eval7

from src.bots import adjustments, card_grade, choose_action
from src.replay import SEATS, STREETS
from src.strength import DECK, hand_score, known_cards
from src.table import POSITIONS


def clockwise(after):
    return [(after + offset) % 6 for offset in range(1, 7)]


def pot_layers(committed, live, button):
    """Return eligible seats in odd-chip order, layer amount and refund flag."""
    layers = []
    previous = 0
    order = clockwise(button)
    for level in sorted(set(committed) - {0}):
        contributors = [i for i in order if committed[i] >= level]
        amount = (level - previous) * len(contributors)
        previous = level
        eligible = [i for i in contributors if i in live]
        refund = len(contributors) == 1
        # Folded chips can change the layer size without creating a side pot.
        if layers and not refund and layers[-1][0] == eligible:
            amount += layers.pop()[1]
        layers.append((eligible, amount, refund))

    return layers


def payouts(committed, live, scores, button):
    """Split each contribution layer independently. Odd chips go left of the button."""
    awards = [0] * 6
    pots = []
    for eligible, amount, refund in pot_layers(committed, live, button):
        best = max(scores[i] for i in eligible)
        winners = [i for i in eligible if scores[i] == best]
        share, extra = divmod(amount, len(winners))
        for index, winner in enumerate(winners):
            awards[winner] += share + (index < extra)
        pots.append(dict(amount=amount, winners=[SEATS[i] for i in winners],
                         refund=refund))
    return awards, pots


def bot_move(*, cards, board, opponents, pot, options, rng, big, pending_chips=0,
             personality="balanced", adjustment=(0., 0.)):
    """Policy boundary. No deck, other holdings, future board or analyst outputs."""
    grade = card_grade(tuple(cards), tuple(board))
    # Scale the grade for crowding at a full table. This is a decision threshold,
    # not a probability forecast. No opponent hands or runouts are generated.
    strength = (.08 + .053 * grade) / (1 + .31 * (opponents - 1))
    return choose_action(strength, opponents, pot, options, rng, personality,
                         unraised=not board and options["high"] == big,
                         pending_chips=pending_chips, adjustment=adjustment)


class Hand:
    def __init__(self, stacks, small, big, hero, cards=None, *, button=5, rng=None, personalities=None,
                 profiles=None):
        if len(stacks) != 6 or min(stacks) < 1 or not 0 < small < big:
            raise ValueError("Use six positive stacks and a small blind below the big blind.")
        self.personalities = personalities or {}
        self.profiles = profiles or {}
        self.start = list(stacks)
        self.stacks = list(stacks)
        self.small, self.big = small, big
        self.hero, self.button = hero, button
        self.order = clockwise(button)
        self.live = set(self.order)
        self.board = []
        self.paid = [0] * 6
        self.last = [None] * 6
        self.events = deque(maxlen=200)
        self.result = None

        # Keep physical deals independent of policy randomization.
        dealer = rng or SystemRandom()
        chosen = list(known_cards(cards, ())[0]) if cards is not None else []
        self.deck = [card for card in DECK if card not in chosen]
        dealer.shuffle(self.deck)
        self.holes = [chosen if i == hero and chosen else [self.deck.pop(), self.deck.pop()]
                      for i in range(6)]
        self.bot_rng = Random(dealer.getrandbits(128))
        for i, blind, kind in zip(self.order[:2], [small, big], ["small blind", "big blind"]):
            self.pay(i, min(blind, self.stacks[i]))
            self.record(i, kind, self.paid[i])
        self.begin_round(self.order[2:] + self.order[:2])

    @property
    def pot(self):
        return sum(self.start) - sum(self.stacks)

    @property
    def actor(self):
        return self.pending[0] if self.pending else None

    def pay(self, i, amount):
        self.stacks[i] -= amount
        self.paid[i] += amount

    def record(self, i, action, amount=None):
        self.last[i] = action
        self.events.append(dict(seat=SEATS[i], action=action, amount=amount))

    def begin_round(self, order):
        self.aggressor = None
        self.increment = self.big
        self.acted_at = {}
        self.pending = [i for i in order if i in self.live and self.stacks[i]]
        self.close_if_done()

    def close_if_done(self):
        # With only one stack left to act there can be a call, but no dry side bet.
        if len(self.live) == 1:
            self.pending.clear()
        elif len(self.pending) == 1:
            i = self.actor
            if not any(self.stacks[j] for j in self.live if j != i) and self.paid[i] >= max(self.paid):
                self.pending.clear()
        if not self.pending and (len(self.live) == 1 or len(self.board) == 5):
            self.settle()

    def options(self):
        i = self.actor
        if i is None:
            return dict(legal_actions=[], to_call=None, min_to=None, max_to=None, high=None)
        other = any(self.stacks[j] for j in self.live if j != i)
        # A short big blind still establishes the nominal preflop bring-in.
        high = max(max(self.paid), self.big if other and not self.board else 0)
        call = min(self.stacks[i], high - self.paid[i])
        # Practice allows a voluntary fold even when checking is free.
        moves = ["fold", "call" if call else "check"]
        limit = self.stacks[i] + self.paid[i]
        # Multiple short all-ins cumulatively reopen action at a full increment.
        reopened = i not in self.acted_at or high - self.acted_at[i] >= self.increment
        can_raise = other and reopened and limit > high
        if can_raise:
            moves.append("raise" if high else "bet")
        return dict(legal_actions=moves, to_call=call, high=high,
                    min_to=min(high + self.increment, limit) if can_raise else None,
                    max_to=limit if can_raise else None)

    def act(self, action, target=None):
        i = self.actor
        opts = self.options()
        if action not in opts["legal_actions"]:
            raise ValueError("That move is unavailable.")
        aggressive = action in ("bet", "raise")
        if aggressive:
            if type(target) is not int or not opts["min_to"] <= target <= opts["max_to"]:
                raise ValueError("Choose a legal total street commitment.")
        elif target is not None:
            raise ValueError("Only bets and raises take an amount.")

        self.pending.pop(0)
        if action == "fold":
            self.live.remove(i)
        elif aggressive:
            self.aggressor = i
            self.pay(i, target - self.paid[i])
            self.increment = max(self.increment, target - opts["high"])
            self.pending = [j for j in clockwise(i)[:-1] if j in self.live and self.stacks[j]]
        else:
            self.pay(i, opts["to_call"])
        self.acted_at[i] = self.paid[i]
        self.record(i, action, target if aggressive else opts["to_call"] or None)
        self.close_if_done()

    def bot_decision(self):
        """Only use the actor's cards and public commitments, including short stacks."""
        i = self.actor
        opts = self.options()
        target = self.paid[i] + opts["to_call"]
        pending_chips = sum(
            min(self.stacks[j], max(0, target - self.paid[j])) for j in self.pending[1:]
        )
        opts["facing_raise"] = self.aggressor is not None
        style = self.personalities.get(SEATS[i], "balanced")
        context = {}
        if self.profiles and i != self.hero:
            own = self.profiles[SEATS[i]]
            hero = self.profiles[SEATS[self.hero]]
            if self.hero not in self.live or not self.stacks[self.hero] and self.aggressor != self.hero:
                hero = dict(hero, hands=0, faced=0)
            context["adjustment"] = adjustments(style, own, hero, self.aggressor == self.hero)
        return bot_move(cards=self.holes[i], board=self.board, opponents=len(self.live) - 1,
                        pot=self.pot, options=opts, rng=self.bot_rng, big=self.big,
                        personality=style, pending_chips=pending_chips, **context)

    def advance(self):
        """One visible bot action or one street. Never act for the human."""
        if self.result or self.actor == self.hero:
            raise ValueError("Waiting for your decision or the next hand.")
        if self.actor is not None:
            self.act(*self.bot_decision())
            return
        self.deck.pop()  # burn
        new_cards = [self.deck.pop() for _ in range(1 if self.board else 3)]
        self.deal_street(new_cards)

    def deal_street(self, new_cards):
        """Expose one street, shared by the live dealer and the scenario runner."""
        self.board.extend(new_cards)
        self.events.append(dict(action=STREETS[len(self.board)], cards=new_cards))
        self.paid = [0] * 6
        self.last = [None] * 6
        self.begin_round(self.order)

    def settle(self):
        committed = [a - b for a, b in zip(self.start, self.stacks)]
        showdown = len(self.live) > 1
        scores = {i: hand_score(self.holes[i], self.board) if showdown else 0 for i in self.live}
        awards, pots = payouts(committed, self.live, scores, self.button)
        self.result = dict(
            pots=pots, total=self.pot, awards=awards,
            shown={SEATS[i]: dict(cards=self.holes[i], rank=eval7.handtype(scores[i]))
                   for i in self.order if showdown and i in self.live},
        )
        self.stacks = [s + w for s, w in zip(self.stacks, awards)]
        self.paid = [0] * 6
        if self.pot:
            raise RuntimeError("Unbalanced payouts")

    def view(self):
        """A browser-safe snapshot. Only contested showdowns reveal live opponents."""
        return dict(
            hero=SEATS[self.hero], hero_cards=self.holes[self.hero],
            board=list(self.board), street=STREETS[len(self.board)], pot=self.pot,
            actor=SEATS[self.actor] if self.actor is not None else None,
            small=self.small, big=self.big, result=self.result, events=list(self.events),
            players=[dict(seat=seat, position=POSITIONS[self.order.index(i)],
                          stack=self.stacks[i], start=self.start[i], street_commitment=self.paid[i],
                          folded=i not in self.live, all_in=not self.stacks[i] and not self.result,
                          last_action=self.last[i])
                     for i, seat in enumerate(SEATS)],
            **self.options(),
        )
