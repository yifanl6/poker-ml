"""Paired simulations from public Play prefixes using the same betting rules as Play."""

from copy import copy
from math import exp
from random import Random

import numpy as np

from src.bots import STYLES
from src.equity import sample_deals
from src.play import Hand
from src.ranges import CARDS, PAIRS
from src.replay import SEATS

try:
    from src._betting import Betting
except ModuleNotFoundError as exc:
    if exc.name != "src._betting":
        raise
    Betting = None  # Source installs work without a C compiler.


def decision_table(hand, cursor, profiles):
    """Recover action order and raise rights, including cumulative short all-ins."""
    frame = hand["frames"][cursor]
    button = next(i for i, p in enumerate(frame["players"]) if p["position"] == "BTN")
    table = Hand([p["start"] for p in frame["players"]], frame["small"], frame["big"],
                 SEATS.index(frame["hero"]), button=button, rng=Random(0), profiles=profiles)
    # Discard the constructor's deal. Only sampled hands can enter a continuation.
    table.deck = []
    table.holes = [None] * 6
    table.holes[table.hero] = frame["hero_cards"]
    for event in hand["events"][2:cursor + 2]:
        if "cards" in event:
            table.deal_street(event["cards"])
        else:
            action = event["action"]
            table.act(action, event["amount"] if action in ("bet", "raise") else None)
    if (table.actor != table.hero or table.board != frame["board"] or table.pot != frame["pot"]
            or table.stacks != [p["stack"] for p in frame["players"]]):
        raise ValueError("The recorded prefix does not match the decision.")
    return table


def style_weights(profile):
    """Soft guesses for unlabelled bots from past public actions only."""
    if not profile or not profile["hands"]:
        return None
    # Illustrative VPIP/PFR anchors in STYLES order. No hard classifications.
    anchors = ((.24, .16), (.47, .27), (.22, .04), (.60, .04), (.65, .40), (.33, .12))
    confidence = min(profile["hands"], 30) / 3
    return [exp(-confidence * ((profile["vpip"] - v)**2 + (profile["pfr"] - r)**2))
            for v, r in anchors]


def branch(table, seed):
    """Mutable betting state is private to each branch. Shared hole cards never change."""
    h = copy(table)
    for key in ("board", "stacks", "paid", "last", "pending", "live", "acted_at", "events"):
        setattr(h, key, getattr(table, key).copy())
    h.bot_rng = Random(seed)
    return h


def finish(h, move, future):
    """Play to settlement. The policy sees only cards already exposed on its street."""
    h.act(*move)
    reply = None
    reraised = later_bet = False
    initial = len(h.board)
    offset = 0
    while not h.result:
        if h.hero not in h.live:
            break  # No further action can change Hero's return.
        if h.actor is None:
            count = 1 if h.board else 3
            h.deal_street(future[offset:offset + count])
            offset += count
            continue
        action, target = h.bot_decision()
        if h.actor != h.hero:
            if len(h.board) == initial:
                if move[1] is not None and reply is None:
                    reply = (SEATS[h.actor], action)
                reraised |= action == "raise"
            elif action in ("bet", "raise"):
                later_bet = True
        h.act(action, target)
    return h.stacks[h.hero], reply, reraised, later_bet


def continuations(hand, cursor, profiles, styles, state, moves, trials, seed):
    """Reuse the same mutually compatible holdings, runout and policy seed across moves."""
    table = decision_table(hand, cursor, profiles)
    engine = Betting(table) if Betting is not None else None
    start = table.stacks[table.hero]
    draws = sample_deals(state, trials, seed)
    rng = Random(seed)
    unknown = {s: style_weights(profiles.get(s)) for s in state.seats if s not in styles}
    gains = np.zeros((len(moves), trials))
    counts = [dict(fold=0, call=0, raise_to=0) for _ in moves]
    first = [None] * len(moves)
    raises = [0] * len(moves)
    later = [0] * len(moves)
    for i, (pairs, runout) in enumerate(zip(draws.holdings.tolist(), draws.runouts.tolist(), strict=True)):
        table.personalities = {**styles, **{s: rng.choices(STYLES, weights=w)[0] for s, w in unknown.items()}}
        # After the tested move Hero follows the balanced policy on future decisions.
        table.personalities[SEATS[table.hero]] = "balanced"
        for seat, pair in zip(state.seats, pairs, strict=True):
            table.holes[SEATS.index(seat)] = PAIRS[pair]
        future = [CARDS[c] for c in runout]
        policy_seed = rng.getrandbits(64)
        results = engine.run(table.holes, future, table.personalities, policy_seed, moves) if engine else None
        for j, move in enumerate(moves):
            if move[0] == "fold":
                continue
            end, reply, raised, bet = (results[j] if engine else
                                       finish(branch(table, policy_seed), move, future))
            gains[j, i] = end - start
            if reply:
                first[j], action = reply
                counts[j]["raise_to" if action == "raise" else action] += 1
            raises[j] += raised
            later[j] += bet

    result = []
    for j, net in enumerate(gains):
        reply = None
        if first[j]:
            reply = dict(seat=first[j], **{a: n / trials for a, n in counts[j].items()})
        result.append(dict(reply=reply, raise_rate=raises[j] / trials,
                           later_bet_rate=later[j] / trials, ev_chips=float(net.mean()),
                           mc_se_chips=float(net.std(ddof=1) / trials**.5)))
    return result, gains
