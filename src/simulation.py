"""Evaluate public decisions using adaptive play or a fixed call-rate comparison."""

from itertools import combinations, product
from math import comb, prod
from typing import Annotated, Literal

import eval7
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.equity import CARD_BITS, EVAL_CARDS, Draws, RangeSet, sample_deals
from src.play import pot_layers
from src.profiles import before_hand
from src.range_v2 import practice_model
from src.rollouts import continuations
from src.ranges import CARD_PAIRS, CLASS_ID, CLASS_NAMES, HOLDINGS, MASKS
from src.replay import SEATS
from src.strength import DECK
from src.table import Seat

EXACT_LIMIT = 50_000
UNIFORM = pd.DataFrame({"holding": HOLDINGS, "probability": 1.0})
Weight = Annotated[float, Field(gt=0, le=1e12, allow_inf_nan=False)]
Holding = Annotated[str, Field(pattern=r"^([2-9TJQKA][cdhs]){2}$")]
SeatRange = Annotated[dict[Holding, Weight], Field(min_length=1, max_length=1326)]


class Settings(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    trials: int = Field(default=4096, ge=256, le=20000)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    ranges: dict[Seat, SeatRange] = Field(default_factory=dict)
    wager_totals: list[Annotated[int, Field(gt=0)]] = Field(default_factory=list, max_length=8)
    call_probability: float = Field(default=1.0, ge=0, le=1)


class ReviewRequest(Settings):
    response_mode: Literal["adaptive", "fixed"] | None = None
    range_mode: Literal["uniform", "trained", "bots"] = "uniform"
    hand_number: int = Field(ge=1, description="One-based hand number in the session")
    cursor: int = Field(ge=0, description="Zero-based frame immediately before your move")


def _deals(state, settings):
    """Return compatible deals and normalized masses. Enumerate small supports only."""
    support = [np.flatnonzero(p) for p in state.probabilities]
    missing = 5 - len(state.board)
    runouts = comb(52 - len(state.board) - 2 - 2 * len(support), missing)
    if prod(map(len, support)) * runouts > EXACT_LIMIT:
        draws = sample_deals(state, settings.trials, settings.seed)
        return draws, np.full(settings.trials, 1 / settings.trials), False

    pairs, boards, weights = [], [], []
    visible = state.visible_mask
    for ids in product(*support):
        used = visible
        for idx in ids:
            if used & MASKS[idx]:
                break
            used |= MASKS[idx]
        else:
            weight = prod(p[i] for p, i in zip(state.probabilities, ids, strict=True))
            remaining = np.flatnonzero((CARD_BITS & used) == 0) if missing else ()
            for extra in combinations(remaining, missing):
                pairs.append(ids)
                boards.append(extra)
                weights.append(weight)
    mass = np.asarray(weights)
    if not mass.sum() > 0:
        raise ValueError("No compatible deals for the specified ranges.")
    draws = Draws(np.asarray(pairs), np.asarray(boards), float(mass.sum() / runouts))
    return draws, mass / mass.sum(), True


def _comparisons(state, draws):
    """Compare each rival to hero once per deal, before considering hypothetical moves."""
    hole = tuple(DECK[c] for c in state.hero)
    board = tuple(DECK[c] for c in state.board)
    ahead = None
    if board:
        scores = np.zeros(len(HOLDINGS), dtype=int)
        for i in np.unique(draws.holdings):
            scores[i] = eval7.evaluate(CARD_PAIRS[i] + board)
        current = scores[draws.holdings] - eval7.evaluate(hole + board)
        ahead = current.max(axis=1) < 0
        if len(board) == 5:
            return ahead, current
    final = [board + tuple(EVAL_CARDS[c] for c in extra) for extra in draws.runouts.tolist()]
    ours = np.array([eval7.evaluate(hole + b) for b in final])
    rivals = np.array(
        [
            [eval7.evaluate(CARD_PAIRS[i] + b) for i in ids]
            for ids, b in zip(draws.holdings.tolist(), final, strict=True)
        ]
    )
    return ahead, rivals - ours[:, None]


def _candidates(frame, settings, played):
    legal = frame["legal_actions"]
    moves = [(a, None) for a in ("fold", "check", "call") if a in legal]
    targets = set(settings.wager_totals)
    if played and played[0] in ("bet", "raise"):
        targets.add(played[1])
    lo, hi = frame["min_to"], frame["max_to"]
    if targets and (lo is None or any(type(t) is not int or not lo <= t <= hi for t in targets)):
        raise ValueError("Wager totals must be within this decision's legal limits.")
    if lo is not None:
        pot = frame["pot"] + frame["to_call"]
        targets.update((lo, hi))
        for increment in (round(pot / 2), pot):
            targets.add(min(hi, max(lo, frame["high"] + increment)))
        action = "bet" if "bet" in legal else "raise"
        moves.extend((action, to) for to in sorted(targets))
    if played and played not in moves:
        raise ValueError("The recorded move is unavailable at this decision.")
    return moves


def _hero_award(eligible, amount, hero, vs):
    """Vectorized equivalent of Play's winner split, including odd chips."""
    if hero not in eligible:
        return 0
    if len(eligible) == 1:
        return amount
    beaten, tied, earlier = False, 1, 0
    for seat in eligible:
        if seat == hero:
            earlier = tied - 1
            continue
        beaten = beaten | (vs[seat] > 0)
        tied = tied + (vs[seat] == 0)
    return np.where(beaten, 0, amount // tied + (amount % tied > earlier))


def _payoffs(frame, hero, button, vs, action, to, call_probability):
    """Integrate caller subsets exactly, using the same card draws for every action."""
    players = frame["players"]
    committed = [p["start"] - p["stack"] for p in players]
    gains = np.zeros(len(next(iter(vs.values()))))
    if action == "fold":
        return 0, gains
    price = frame["high"] if to is None else to
    cost = frame["to_call"] if to is None else to - players[hero]["street_commitment"]
    committed[hero] += cost
    owed = {
        i: min(players[i]["stack"], price - players[i]["street_commitment"])
        for i in vs
        if players[i]["stack"] and players[i]["street_commitment"] < price
    }
    # After a passive move everyone checks or matches any outstanding price.
    p = 1.0 if to is None else call_probability
    for calls in product((False, True), repeat=len(owed)):
        if isinstance(p, dict):
            weight = prod(p[i] if call else 1 - p[i] for i, call in zip(owed, calls, strict=True))
        else:
            weight = p ** sum(calls) * (1 - p) ** (len(owed) - sum(calls))
            if not weight:
                continue
        paid = committed.copy()
        live = {hero, *vs}
        for (seat, chips), called in zip(owed.items(), calls, strict=True):
            if called:
                paid[seat] += chips
            else:
                live.remove(seat)
        for eligible, amount, _ in pot_layers(paid, live, button):
            gains += weight * _hero_award(eligible, amount, hero, vs)
    return cost, gains - cost


def _range_summary(state, custom, inferred, mode):
    """Describe individual priors before sampling compatible joint holdings."""
    result = {}
    for seat, p in zip(state.seats, state.probabilities, strict=True):
        source = "manual" if seat in custom else "uniform"
        if seat in inferred and seat not in custom:
            source = {"trained": "ranges_v2", "bots": "ranges_play_v2"}[mode]
        classes = np.bincount(CLASS_ID, weights=p, minlength=len(CLASS_NAMES))
        result[seat] = dict(
            source=source,
            combinations=int(np.count_nonzero(p)),
            top_classes=(
                {
                    str(CLASS_NAMES[i]): float(classes[i])
                    for i in np.argsort(-classes, kind="stable")[:5]
                    if classes[i] > 0
                }
                if source != "uniform"
                else {}
            ),
        )
    return result


def simulate_decision(frame, settings=None, *, played=None, inferred_ranges=None,
                      continuation=None, live=False):
    """Analyze one public Hand.view() snapshot. No deck, future events or private bots."""
    settings = settings or Settings()
    if frame["actor"] != frame["hero"] or frame["result"]:
        raise ValueError("Choose a decision where you were next to act.")
    rivals = {p["seat"] for p in frame["players"] if not p["folded"] and p["seat"] != frame["hero"]}
    if settings.ranges.keys() - rivals:
        raise ValueError("Specify ranges only for live opponents.")
    range_mode = settings.range_mode if isinstance(settings, ReviewRequest) else "bots" if live else "uniform"
    inferred = inferred_ranges or {}
    if inferred.keys() - rivals:
        raise ValueError("Unexpected opponent in inferred ranges.")
    ranges = {s: inferred.get(s, UNIFORM) for s in rivals}
    for seat, weights in settings.ranges.items():
        ranges[seat] = pd.DataFrame(list(weights.items()), columns=["holding", "probability"])
    moves = live_moves(frame) if live else _candidates(frame, settings, played)
    state = RangeSet.prepare(frame["hero_cards"], frame["board"], ranges)
    summary, actions = _decision_stages(frame, settings, state, moves, continuation, played, live)
    return dict(
        **summary, **actions,
        weighted_seats=sorted(set(settings.ranges) | set(inferred)),
        opponent_ranges=_range_summary(state, settings.ranges, inferred, range_mode),
        range_mode=range_mode,
    )


def _decision_stages(frame, settings, state, moves, continuation, played, live):
    """Compute card-only results before starting the expensive betting continuations."""
    players = frame["players"]
    hero = SEATS.index(frame["hero"])
    button = next(i for i, p in enumerate(players) if p["position"] == "BTN")
    draws, mass, exact = _deals(state, settings)
    ahead, differences = _comparisons(state, draws)
    vs = {SEATS.index(seat): differences[:, j] for j, seat in enumerate(state.seats)}
    best_rival = differences.max(axis=1)
    shares = (best_rival <= 0) / (1 + (differences == 0).sum(axis=1))

    def mean(values):
        if np.all(values == values[0]):
            return float(values[0])
        return float(np.sum(mass * values))

    def se(values):
        return 0.0 if exact else float(np.std(values, ddof=1) / np.sqrt(len(mass)))

    call = frame["to_call"]
    cap = players[hero]["start"] - players[hero]["stack"] + call
    eligible = call + sum(min(cap, p["start"] - p["stack"]) for p in players)
    yield dict(
        method="exact" if exact else "monte_carlo",
        deals=len(mass),
        seed=None if exact and continuation is None else settings.seed,
        opponents=len(state.seats),
        current_ahead=mean(ahead) if ahead is not None else None,
        win=mean(best_rival < 0),
        tie=mean(best_rival == 0),
        loss=mean(best_rival > 0),
        equity=mean(shares),
        equity_mc_se=se(shares),
        call_cost=call,
        pot_odds=call / eligible if call else None,
        eligible_pot_after_call=eligible if call else None,
    )

    values, paired = [], []
    paths = 0
    if continuation is not None:
        # A potentially exact equity calculation is separate from stochastic betting.
        paths = min(settings.trials, 384 if live else 768)
        forecasts, paired = continuations(*continuation, state, moves, paths, settings.seed)
        for (action, to), forecast in zip(moves, forecasts, strict=True):
            cost = (to - players[hero]["street_commitment"] if to is not None
                    else frame["to_call"] if action == "call" else 0)
            values.append(dict(action=action, to=to, cost=cost, played=(action, to) == played,
                               ev_bb=forecast["ev_chips"] / frame["big"], **forecast))
    else:
        for action, to in moves:
            cost, gains = _payoffs(frame, hero, button, vs, action, to, settings.call_probability)
            ev = mean(gains)
            paired.append(gains)
            values.append(dict(action=action, to=to, cost=cost, ev_chips=ev, ev_bb=ev / frame["big"],
                               mc_se_chips=se(gains), played=(action, to) == played))
    # When a check and fold are worth the same, preserve the option to see more cards.
    best = max(range(len(values)), key=lambda i: (values[i]["ev_chips"], values[i]["action"] == "check"))
    for row, gains in zip(values, paired, strict=True):
        row["gap_chips"] = values[best]["ev_chips"] - row["ev_chips"]
        difference = paired[best] - gains
        row["gap_mc_se_chips"] = (float(difference.std(ddof=1) / paths**.5)
                                  if paths else se(difference))

    yield dict(
        values=values,
        best_index=best,
        call_probability=None if paths else settings.call_probability,
        response_mode="adaptive" if paths else "fixed",
        paths=paths,
    )


def simulate_review(review, settings):
    """Frame zero is after the two blind posts. Read only the chosen move for comparison."""
    try:
        hand = review["hands"][settings.hand_number - 1]
        frame = hand["frames"][settings.cursor]
        move = hand["events"][settings.cursor + 2]
    except IndexError as exc:
        raise ValueError("Choose a recorded decision before the end of the hand.") from exc
    if move.get("seat") != frame["hero"]:
        raise ValueError("Select one of your decisions.")
    action = move["action"]
    to = move["amount"] if action in ("bet", "raise") else None
    profiles = before_hand(review, settings.hand_number - 1)
    styles = review.get("bot_personalities", {}) if review.get("table_mode") != "hidden" else {}
    if "table_mode" not in review:
        styles = dict.fromkeys(SEATS, "balanced")
    inferred = {}
    if settings.range_mode != "uniform":
        prior_actors = {e.get("seat") for e in hand["events"][2 : settings.cursor + 2]}
        estimates = practice_model(settings.range_mode).predict_play(hand, settings.cursor, styles)
        inferred = {
            s: dist for s, dist in estimates.items() if s in prior_actors and s not in settings.ranges
        }
    # Explicit call rates keep the legacy sensitivity exercise available.
    adaptive = settings.response_mode == "adaptive" or (
        settings.response_mode is None and "call_probability" not in settings.model_fields_set
    )
    continuation = (hand, settings.cursor, profiles, styles) if adaptive else None
    report = simulate_decision(frame, settings, played=(action, to), inferred_ranges=inferred,
                               continuation=continuation)
    return dict(report, profiles=profiles)


def live_moves(frame):
    moves = [(a, None) for a in frame["legal_actions"] if a in ("fold", "call", "check")]
    if frame["min_to"] is not None:
        pot = frame["pot"] + frame["to_call"]
        sizes = {
            min(frame["max_to"], max(frame["min_to"], frame["high"] + (pot * k + 2) // 4))
            for k in (2, 3)
        }
        wager = "bet" if "bet" in frame["legal_actions"] else "raise"
        moves.extend((wager, t) for t in sorted(sizes))
    return moves


def live_stages(hand, styles=None):
    """One immutable public cutoff, one range estimate and two progressively richer reports."""
    frame = hand["frames"][-1]
    cursor = len(hand["frames"]) - 1
    styles = styles or {}
    state = practice_model("bots").live_ranges(hand, cursor, styles)
    continuation = (hand, cursor, hand.get("profiles", {}), styles)
    stages = _decision_stages(frame, Settings(trials=2048), state, live_moves(frame),
                              continuation, None, True)
    summary = next(stages)
    call = frame["to_call"]
    ratio = (summary["eligible_pot_after_call"] - call) / call if call else None
    equity = dict(deals=summary["deals"], exact=summary["method"] == "exact",
                  pot_ratio=ratio, current_ahead=summary["current_ahead"], equity=summary["equity"])
    yield equity
    actions = next(stages)
    yield dict(equity, paths=actions["paths"], values=actions["values"])


def live_analysis(hand, increment=None, acted_at=None, styles=None):
    """The original JSON interface remains available to API clients."""
    _, complete = live_stages(hand, styles)
    return complete
