"""A bounded postflop betting tree with holding-dependent opponent responses."""

from copy import deepcopy
from dataclasses import dataclass
from math import floor

import eval7
import numpy as np
import pandas as pd

from src.equity import RangeSet, sample_deals, EVAL_CARDS
from src.multiway import BB, public_round
from src.ranges import RangeModel, CARD_PAIRS, context, ACTIONS, OUT as RANGES
from src.replay import SEATS, Frame, apply_action, parse_action
from src.response import ResponseModel
from src.sizing import SizingModel, candidates, GRID
from src.strength import DECK


@dataclass(frozen=True)
class Models:
    ranges: RangeModel
    responses: ResponseModel
    sizing: SizingModel

    @classmethod
    def load(cls, fold=None):
        if fold is None:
            return cls(RangeModel.load(), ResponseModel.load(), SizingModel.load())
        from src.response_cv import fold_model as response_fold
        from src.sizing_cv import fold_model as size_fold

        m = cls(RangeModel.load(RANGES / f"fold_{fold}.json.gz"), response_fold(fold), size_fold(fold))
        if set(m.ranges.folds) != set(m.responses.folds) or set(m.sizing.folds) != set(
            m.responses.folds
        ):
            raise ValueError("Inconsistent training folds")
        return m


@dataclass(frozen=True)
class Policy:
    # After hero's initial choice, allow at most one new aggressive action.
    reply: str = "fold"
    opponent_fraction: float = 0.5
    dependence: float = 1.0
    forecast: str = "response"

    def __post_init__(self):
        if (
            self.reply not in ("fold", "call")
            or self.forecast not in ("response", "sized", "control")
            or not 0 <= self.dependence <= 2
            or not 0 < self.opponent_fraction <= 10
        ):
            raise ValueError("Invalid continuation assumptions")


def balanced(likelihood, target, mass):
    """Preserve relative hand/action odds while matching public marginal probabilities."""
    p = np.asarray(likelihood, dtype=float)
    target = np.asarray(target, dtype=float)
    mass = np.asarray(mass, dtype=float)
    if (
        not np.isfinite(p).all()
        or np.any(p <= 0)
        or np.any(target <= 0)
        or not np.isclose(target.sum(), 1)
        or np.any(mass < 0)
        or not mass.sum() > 0
    ):
        raise ValueError("Expected positive likelihoods and a probability target")
    mass = mass / mass.sum()
    p = p / p.sum(axis=1, keepdims=True)
    for _ in range(200):
        marginal = np.sum(p * mass[:, None], axis=0)
        if max(abs(marginal - target)) < 1e-9:
            return p
        p *= target / marginal
        p /= p.sum(axis=1, keepdims=True)
    raise ValueError("Response calibration did not converge")


def advance(state, tracker, raw):
    """Fork the replay so another branch can reuse the original decision."""
    t = deepcopy(tracker)
    s, kind = apply_action(state, parse_action(raw))
    t.advance(Frame(0, "", "", state), Frame(1, raw, kind, s))
    if sum(s.stacks) + s.pot != 60000:
        raise ValueError("Chip conservation failed")
    return s, t


def wager_to(row, fraction):
    """Clamp an opponent's hypothetical raise or bet to the legal interval."""
    requested = row["street_high"] + floor(fraction * (row["pot"] + row["to_call"]) + 0.5)
    return max(row["min_to"], min(row["max_to"], requested))


def hand_likelihoods(model, s, t, moves):
    actor = t.pending[0]
    prev = s.last_wager.seat if s.last_wager else None
    kind, detail = context(
        s.board,
        actor,
        s.to_call(actor),
        max(s.contributions),
        s.pot,
        prev,
        t.history[-1].startswith("d db "),
    )

    def likelihood(a):
        return model.likelihood(kind, detail, ACTIONS.index(a), s.board)

    return np.column_stack(
        [
            sum(likelihood(k) for k in ("small", "medium", "large")) if a == "bet" else likelihood(a)
            for a in moves
        ]
    )


class Decision:
    """Reuse one set of compatible deals across every action and sensitivity run."""

    def __init__(self, models, hero, cards, actions, *, trials=4096, seed=42):
        self.models = models
        self.hero = hero
        self.index = SEATS.index(hero)
        actions = list(actions)
        s, t = public_round(actions)
        if not s.board or not t.pending or hero != t.pending[0]:
            raise ValueError("Expected a postflop decision for hero")
        self.state, self.tracker = s, t
        self.row = t.view(s)[0]
        ranges = models.ranges.predict(hero, cards, actions)
        state = RangeSet.prepare(cards, s.board, ranges)
        self.range_state = state
        self.exact = len(s.board) == 5 and len(ranges) == 1
        hole = tuple(DECK[c] for c in state.hero)
        board = tuple(DECK[c] for c in s.board)
        if self.exact:
            idx = np.flatnonzero(state.probabilities[0])
            self.mass = state.probabilities[0, idx]
            self.ids = {state.seats[0]: idx}
            ours = eval7.evaluate(hole + board)
            self.results = {
                state.seats[0]: np.sign([eval7.evaluate(CARD_PAIRS[i] + board) - ours for i in idx])
            }
        else:
            draws = sample_deals(state, trials, seed)
            self.mass = np.full(trials, 1 / trials)
            self.ids = dict(zip(state.seats, draws.holdings.T, strict=True))
            ends = [board + tuple(EVAL_CARDS[c] for c in extra) for extra in draws.runouts.tolist()]
            ours = np.array([eval7.evaluate(hole + b) for b in ends])
            self.results = {
                seat: np.sign(
                    [eval7.evaluate(CARD_PAIRS[i] + b) for i, b in zip(ids, ends, strict=True)] - ours
                )
                for seat, ids in self.ids.items()
            }
        self._shares = {}

    def shares(self, active):
        if active not in self._shares:
            ties = np.zeros(len(self.mass), dtype=int)
            beaten = np.zeros(len(self.mass), dtype=bool)
            for seat in active:
                if seat != self.hero:
                    ties += self.results[seat] == 0
                    beaten |= self.results[seat] > 0
            self._shares[active] = (~beaten) / (1 + ties)
        return self._shares[active]

    def _walk(self, s, t, mass, can_attack, policy):
        """Return unconditional chip value and terminal probability mass for this branch."""
        cost = self.state.stacks[self.index] - s.stacks[self.index]
        if self.hero not in s.active:
            return -cost * mass.sum(), mass.sum()
        if not t.pending:
            if len(s.active) > 1 and len({s.stacks[SEATS.index(a)] for a in s.active}) != 1:
                raise ValueError("Side pot or unmatched live contribution")
            return np.sum(mass * (s.pot * self.shares(s.active) - cost)), mass.sum()
        row = t.view(s)[0]
        actor = row["actor"]
        if actor == self.hero:
            code = "f" if row["to_call"] and policy.reply == "fold" else "cc"
            return self._walk(*advance(s, t, f"{actor} {code}"), mass, can_attack, policy)
        probs = self.models.responses.probabilities(row)
        if policy.forecast != "response" and row["to_call"]:
            probs = self.models.sizing.score(row)[policy.forecast]
        moves = [a for a, p in probs.items() if p > 0 and (can_attack or a not in ("bet", "raise"))]
        target = np.array([probs[a] for a in moves])
        target /= target.sum()
        if policy.dependence == 0 or len(moves) == 1:
            conditional = np.broadcast_to(target, (len(mass), len(moves)))
        else:
            likelihood = hand_likelihoods(self.models.ranges, s, t, moves)[self.ids[actor]]
            conditional = balanced(likelihood**policy.dependence, target, mass)
        ev = total = 0.0
        for j, a in enumerate(moves):
            attack = a in ("bet", "raise")
            code = (
                f"cbr {wager_to(row,policy.opponent_fraction)}"
                if attack
                else ("f" if a == "fold" else "cc")
            )
            child = advance(s, t, f"{actor} {code}")
            gain, weight = self._walk(
                *child, mass * conditional[:, j], can_attack and not attack, policy
            )
            ev += gain
            total += weight
        return ev, total

    def evaluate(self, policy=Policy(), fractions=GRID):
        """Values are net of chips paid from now on. Flag unsupported first responses."""
        moves = []
        legal = self.row["legal_actions"].split()
        for action in ("fold", "check", "call"):
            if action in legal:
                moves.append((action, None, None, "f" if action == "fold" else "cc"))
        for amount, f in candidates(self.row, fractions).items():
            moves.append(("bet" if "bet" in legal else "raise", amount, f, f"cbr {amount}"))
        result = []
        for action, to, f, code in moves:
            s, t = advance(self.state, self.tracker, f"{self.hero} {code}")
            status = "passive"
            hands = families = None
            if to is not None:
                check = self.models.sizing.score(t.view(s)[0])
                hands, families, status = check["hands"], check["families"], check["support"]
            ev, total = self._walk(s, t, self.mass, True, policy)
            if not np.isclose(total, 1, atol=1e-9, rtol=0) or not np.isfinite(ev):
                raise ValueError("Invalid tree mass or value")
            result.append(
                dict(
                    move=action if to is None else f"{action} to {to}",
                    action=action,
                    to=to,
                    fraction=f,
                    cost=self.state.stacks[self.index] - s.stacks[self.index],
                    support=status,
                    hands=hands,
                    families=families,
                    ev_bb=ev / BB,
                    eligible=status in ("covered", "passive"),
                )
            )
        return pd.DataFrame(result).set_index("move")


def choose(values):
    return values.loc[values.eligible, "ev_bb"].idxmax()
