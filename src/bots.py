"""Practice opponents. A style is drawn once per bot, independently of the deal."""
from dataclasses import dataclass
from functools import lru_cache
from secrets import choice
from typing import Literal, get_args

import eval7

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


@lru_cache(maxsize=32768)
def card_grade(cards, board):
    """A playability heuristic. Only the actor's cards and already exposed board enter."""
    high, low = sorted((DECK[c].rank for c in cards), reverse=True)
    if not board:
        if high == low:
            return 5.5 + high * .5
        return (high * .55 + low * .32 + (cards[0][1] == cards[1][1]) * 1.15
                + (high - low <= 2) * .85)
    visible = cards + board
    score = eval7.evaluate([DECK[c] for c in visible])
    # eval7 exposes the made-hand category, from high card through straight flush.
    category = eval7.handtype(score)
    grade = {"High Card": 1, "Pair": 5, "Two Pair": 8, "Trips": 10, "Straight": 11,
             "Flush": 12, "Full House": 13, "Quads": 14, "Straight Flush": 15}[category]
    ranks = [DECK[c].rank for c in board]
    if category == "Pair":
        if high != low and high not in ranks and low not in ranks:
            grade = 1.5  # shared board pair
        elif max(high if high == low or high in ranks else -1, low if low in ranks else -1) >= max(ranks):
            grade += 2
    if len(board) == 5 and score == eval7.evaluate([DECK[c] for c in board]):
        grade = min(grade, 3)
    if len(board) < 5:
        suits = [c[1] for c in visible]
        if any(suits.count(c[1]) == 4 for c in cards):
            grade += 2.0
        runs = set(ranks + [high, low])
        if 12 in runs:
            runs.add(-1)
        if any(len(runs.intersection(range(i, i + 5))) == 4 for i in range(-1, 9)):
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
    policy = POLICIES[personality]
    willingness, pressure = adjustment
    call = options["to_call"]
    odds = call / (pot + call)
    if unraised:
        odds = min(odds, 1 / (opponents + 1) + .08)
    elif call and opponents > 1:
        odds = call / (pot + call + .4 * pending_chips)
    if call and strength + policy.willingness + willingness + rng.uniform(-.09, .12) < odds:
        return "fold", None
    if options["min_to"] is not None:
        edge = strength - 1 / (opponents + 1)
        chance = policy.pressure + pressure + policy.slope * max(0, edge)
        # Avoid treating every subsequent raise as a fresh opening opportunity.
        if call and not unraised and options.get("facing_raise"):
            chance *= .65
        if rng.random() < max(.002, min(policy.ceiling, chance)):
            size = round((pot + call) * rng.choice(policy.sizes))
            target = max(options["min_to"], options["high"] + size)
            return options["legal_actions"][-1], min(target, options["max_to"])
    return ("call" if call else "check"), None
