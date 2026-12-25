"""Practice opponents. A style is drawn once per bot, independently of the deal."""
from dataclasses import dataclass
from functools import lru_cache
from secrets import choice
from typing import Literal, get_args

import eval7

from src._choices import policy_action
from src.strength import DECK

Personality = Literal[
    "tight_aggressive", "loose_aggressive", "tight_passive",
    "calling_station", "maniac", "balanced",
]
TableMode = Literal["mixed", "hidden", "beginner", "aggressive", "custom"]
STYLES = get_args(Personality)
POOLS = {
    "mixed": STYLES,
    "hidden": STYLES,
    "beginner": ("tight_passive", "calling_station"),
    "aggressive": ("tight_aggressive", "loose_aggressive", "maniac"),
}


def lineup(mode: TableMode, custom=None):
    if mode == "custom":
        return tuple(custom)
    # Sampling with replacement allows even five identical opponents.
    return tuple(choice(POOLS[mode]) for _ in range(5))


@dataclass(frozen=True)
class Policy:
    # Style-specific tolerance for calling.
    willingness: float
    # Baseline aggression, additional aggression for higher card grades and cap.
    pressure: float
    slope: float
    ceiling: float
    sizes: tuple[float, ...]


POLICIES = {
    "tight_aggressive": Policy(-.05, .10, 2.4, .90, (.50, .75, 1.0)),
    "loose_aggressive": Policy(.055, .22, 1.8, .88, (.33, .50, .75, 1.0)),
    "tight_passive": Policy(-.05, .012, .50, .30, (.33, .50)),
    "calling_station": Policy(.13, .008, .28, .16, (.33, .50)),
    "maniac": Policy(.105, .47, 1.8, .96, (.75, 1.0, 1.25)),
    "balanced": Policy(0, .065, 1.5, .78, (.33, .50, .75, 1.0)),
}


# Rank bits run from deuce to ace. Include the ace-low wheel.
_WINDOWS = (0b1111 | (1 << 12), *(31 << i for i in range(9)))
_ONE_SHORT = tuple(any((bits & window).bit_count() == 4 for window in _WINDOWS)
                   for bits in range(1 << 13))
_GRADES = (1, 5, 8, 10, 11, 12, 13, 14, 15)


@lru_cache(maxsize=4096)
def card_grade(cards, board):
    """A playability heuristic. Only the actor's cards and already exposed board enter."""
    high, low = DECK[cards[0]].rank, DECK[cards[1]].rank
    if low > high:
        high, low = low, high
    if not board:
        if high == low:
            return 5.5 + high * .5
        return (high * .55 + low * .32 + (cards[0][1] == cards[1][1]) * 1.15
                + (high - low <= 2) * .85)
    visible = cards + board
    score = eval7.evaluate([DECK[c] for c in visible])
    # eval7 encodes the made-hand category in the high byte.
    category = score >> 24
    grade = _GRADES[category]
    ranks = 0
    for c in board:
        ranks |= 1 << DECK[c].rank
    if category == 1:
        matched = (1 << high | 1 << low) & ranks
        if high == low:
            matched = 1 << high
        if not matched:
            grade = 1.5  # shared board pair
        elif matched.bit_length() >= ranks.bit_length():
            grade += 2
    if len(board) == 5:
        if score == eval7.evaluate([DECK[c] for c in board]):
            grade = min(grade, 3)
    else:
        suits = [c[1] for c in visible]
        if suits.count(cards[0][1]) == 4 or suits.count(cards[1][1]) == 4:
            grade += 2.0
        if _ONE_SHORT[ranks | (1 << high) | (1 << low)]:
            grade += 1.25
    return grade + high / 10


def adjustments(style, own, hero, facing_hero):
    """Bounded style-dependent responses to personal results and public Hero tendencies."""
    # Tight and balanced styles tighten after losses. The others chase a little more.
    sensitivity = {"maniac": -.10, "loose_aggressive": -.08, "calling_station": -.05,
                   "balanced": .025, "tight_aggressive": .05, "tight_passive": .075}
    mood = own["momentum"] * sensitivity[style]
    # Shrink sparse samples toward a neutral read before exploiting them.
    n, faced = hero["hands"], hero["faced"]
    pressure = ((hero["fold_rate"] or 0) - .45) * faced / (faced + 10)
    aggression = ((hero["pfr"] or 0) - .2) * n / (n + 12)
    if hero["aggression"] is not None:
        aggression += (hero["aggression"] - .35) * n / (n + 12)
    defend = max(-.055, min(.075, .12 * aggression)) if facing_hero else 0
    return mood + defend, mood + .24 * pressure


def choose_action(strength, opponents, pot, options, rng, personality: Personality, *,
                  unraised=False, pending_chips=0, adjustment=(0., 0.)):
    """Compare a noisy card grade to the price and draw a legal action."""
    return policy_action(
        strength, opponents, pot, options["to_call"], options.get("high", 0),
        options["min_to"] or 0, options.get("max_to") or 0, options["legal_actions"][-1] if options["min_to"] else None,
        rng, POLICIES[personality], *adjustment, unraised, pending_chips, options.get("facing_raise", False),
    )
