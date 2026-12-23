"""Showdown pot shares under blocker-conditioned, per-seat opponent ranges."""

from dataclasses import dataclass
from itertools import combinations, product
from math import comb, prod

import eval7
import numpy as np
import pandas as pd

from src.ranges import CARDS, CARD_PAIRS, HOLDINGS, MASKS, blocked
from src.replay import parse_cards
from src.strength import DECK, known_cards

CARD_BITS = np.left_shift(np.int64(1), np.arange(52, dtype=np.int64))
EVAL_CARDS = tuple(DECK[c] for c in CARDS)
IDS = {h: i for i, h in enumerate(HOLDINGS.tolist())}
IDS.update({h[2:] + h[:2]: i for h, i in list(IDS.items())})


@dataclass(frozen=True)
class RangeSet:
    """One normalized weight vector per seat, indexed by unordered pair ID."""

    hero: tuple
    board: tuple
    seats: tuple
    probabilities: np.ndarray

    @classmethod
    def prepare(cls, hero, board, ranges):
        hero, board = known_cards(hero, board)
        if not 1 <= len(ranges) <= 5:
            raise ValueError("Expected one to five live opponents")
        seats = tuple(sorted(ranges))
        probs = np.zeros((len(seats), len(HOLDINGS)))
        unavailable = blocked(hero + board)
        for i, seat in enumerate(seats):
            frame = ranges[seat]
            indices = frame["holding"].map(IDS)
            weights = frame["probability"].to_numpy(dtype=float)
            if indices.isna().any() or indices.duplicated().any():
                raise ValueError(f"Invalid or repeated pair for {seat}")
            if not np.isfinite(weights).all() or (weights < 0).any():
                raise ValueError(f"Invalid weights for {seat}")
            probs[i, indices.to_numpy(dtype=int)] = weights
            probs[i, unavailable] = 0
            total = probs[i].sum()
            if not np.isfinite(total) or total <= 0:
                raise ValueError(f"No legal probability mass for {seat}")
            probs[i] /= total
        return cls(hero, board, seats, probs)

    @property
    def visible_mask(self):
        return sum(1 << CARDS.index(c) for c in self.hero + self.board)


@dataclass(frozen=True)
class Draws:
    """Each row contains one compatible set of hole-card IDs and future card IDs."""

    holdings: np.ndarray
    runouts: np.ndarray
    acceptance: float


def sample_deals(state, trials=10000, seed=42, max_factor=100):
    """Reject an entire conflicting tuple, then draw a uniform board without replacement."""
    if not isinstance(trials, int) or trials < 2 or max_factor < 1:
        raise ValueError("Need at least two trials and a positive proposal budget")
    rng = np.random.default_rng(seed)
    n = len(state.seats)
    cdf = state.probabilities.cumsum(axis=1)
    cdf /= cdf[:, -1:]
    holdings = np.empty((trials, n), dtype=int)
    used = np.empty(trials, dtype=np.int64)
    filled, proposed, accepted = 0, 0, 0
    while filled < trials:
        batch = min(
            65536,
            max(128, int((trials - filled) * (1 + 0.06 * n * (n - 1)))),
            trials * max_factor - proposed,
        )
        if batch <= 0:
            raise ValueError(
                "Too few compatible deals. Check range overlap or increase the proposal budget"
            )
        ids = np.empty((batch, n), dtype=int)
        occupied = np.full(batch, state.visible_mask, dtype=np.int64)
        valid = np.ones(batch, dtype=bool)
        for j in range(n):
            ids[:, j] = np.searchsorted(cdf[j], rng.random(batch), side="right")
            cards = MASKS[ids[:, j]]
            valid &= (occupied & cards) == 0
            occupied |= cards
        proposed += batch
        accepted += int(valid.sum())
        take = np.flatnonzero(valid)[: trials - filled]
        holdings[filled : filled + len(take)] = ids[take]
        used[filled : filled + len(take)] = occupied[take]
        filled += len(take)

    future = np.empty((trials, 5 - len(state.board)), dtype=int)
    for j in range(future.shape[1]):
        remaining = np.arange(trials)
        while len(remaining):
            candidate = rng.integers(52, size=len(remaining))
            bits = CARD_BITS[candidate]
            ok = (used[remaining] & bits) == 0
            idx = remaining[ok]
            future[idx, j] = candidate[ok]
            used[idx] |= bits[ok]
            remaining = remaining[~ok]
    return Draws(holdings, future, accepted / proposed)


def hero_share(ours, others):
    """Split only among tied winners. Tying someone below the best hand pays zero."""
    if max(others) > ours:
        return 0.0
    return 1.0 / (1 + others.count(ours))


def trial_shares(state, draws):
    hole = tuple(DECK[c] for c in state.hero)
    board = tuple(DECK[c] for c in state.board)
    if len(board) == 5:
        # One score lookup per candidate, with the same board on every trial.
        score = eval7.evaluate(hole + board)
        values = np.zeros(len(HOLDINGS), dtype=int)
        for i in np.unique(draws.holdings):
            values[i] = eval7.evaluate(CARD_PAIRS[i] + board)
        opponents = values[draws.holdings]
        return (opponents.max(axis=1) <= score) / (1 + (opponents == score).sum(axis=1))
    result = np.empty(len(draws.holdings))
    evaluate = eval7.evaluate
    for i, (pairs, extra) in enumerate(
        zip(draws.holdings.tolist(), draws.runouts.tolist(), strict=True)
    ):
        final = board + tuple(EVAL_CARDS[c] for c in extra)
        score = evaluate(hole + final)
        ties = 0
        for pair in pairs:
            other = evaluate(CARD_PAIRS[pair] + final)
            if other > score:
                result[i] = 0.0
                break
            ties += other == score
        else:
            result[i] = 1.0 / (1 + ties)
    return result


def sensitivity(state, holdings, shares):
    """Use the same draws under two alternate powers of each range."""
    log_mass = np.log(state.probabilities[np.arange(len(state.seats)), holdings]).sum(axis=1)
    stats = {}
    for label, power in [("wider", 0.75), ("narrower", 1.25)]:
        shift = (power - 1) * log_mass
        weights = np.exp(shift - shift.max())
        weights /= weights.mean()
        estimate = np.clip(np.mean(weights * shares), 0.0, 1.0)
        influence = weights * (shares - estimate) - (shares - shares.mean())
        stats[label] = estimate
        stats[label + "_delta_se"] = influence.std(ddof=1) / np.sqrt(len(shares))
        stats[label + "_ess"] = len(shares) / np.mean(weights**2)
    return stats


def simulate(hero, board, ranges, *, trials=10000, seed=42):
    """Hero's expected share of a single pot if all live seats reach showdown."""
    state = RangeSet.prepare(hero, board, ranges)
    draws = sample_deals(state, trials, seed)
    share = trial_shares(state, draws)
    return dict(
        trials=trials,
        win=np.mean(share == 1),
        tie=np.mean((share > 0) & (share < 1)),
        loss=np.mean(share == 0),
        equity=share.mean(),
        mc_se=share.std(ddof=1) / np.sqrt(trials),
        acceptance=draws.acceptance,
        **sensitivity(state, draws.holdings, share),
    )


def exact_equity(hero, board, ranges, *, max_states=2_000_000):
    """Enumerate small weighted cases independently of the Monte Carlo sampler."""
    state = RangeSet.prepare(hero, board, ranges)
    support = [np.flatnonzero(p) for p in state.probabilities]
    missing = 5 - len(state.board)
    runouts = comb(52 - 2 - len(state.board) - 2 * len(support), missing)
    if prod(map(len, support)) * runouts > max_states:
        raise ValueError("Exact enumeration too large for this budget")
    visible = set(state.hero + state.board)
    hole = tuple(DECK[c] for c in state.hero)
    board = tuple(DECK[c] for c in state.board)
    mass, points, cases = 0.0, 0.0, 0
    for ids in product(*support):
        occupied = visible.union(*(parse_cards(HOLDINGS[i]) for i in ids))
        if len(occupied) != len(visible) + 2 * len(ids):
            continue
        weight = prod(p[i] for p, i in zip(state.probabilities, ids, strict=True))
        mass += weight
        deck = [DECK[c] for c in CARDS if c not in occupied]
        for extra in combinations(deck, missing):
            final = board + extra
            scores = [eval7.evaluate(CARD_PAIRS[i] + final) for i in ids]
            points += weight * hero_share(eval7.evaluate(hole + final), scores)
            cases += 1
    if mass <= 0:
        raise ValueError("No compatible deals")
    return dict(equity=points / (mass * runouts), acceptance=mass, cases=cases)


def condition_two(state):
    """Exact joint acceptance and both marginals for a three-player pot."""
    if len(state.seats) != 2:
        raise ValueError("Expected two opponents")
    left, right = state.probabilities
    compatible = (MASKS[:, None] & MASKS[None, :]) == 0
    joint = (left[:, None] * right[None, :]) * compatible
    mass = joint.sum()
    if mass <= 0:
        raise ValueError("No compatible deals")
    marginal = np.stack([joint.sum(axis=1), joint.sum(axis=0)]) / mass
    return mass, pd.DataFrame(marginal, index=state.seats, columns=HOLDINGS)
