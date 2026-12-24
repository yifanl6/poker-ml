"""Practice opponents. A style is drawn once per bot, independently of the deal."""
from dataclasses import dataclass
from secrets import choice
from typing import Literal, get_args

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
    # Adjustment to estimated equity when considering a call.
    willingness: float
    # Baseline aggression, additional aggression per unit of equity edge and cap.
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


def choose_action(equity, opponents, pot, options, rng, personality: Personality, *,
                  unraised=False, pending_chips=0):
    """Choose a legal move for a given equity estimate, style and public betting state."""
    policy = POLICIES[personality]
    call = options["to_call"]
    odds = call / (pot + call)
    if unraised:
        # The blind price ignores potential callers, while equity already includes
        # every live seat. Limit the entry hurdle to 8 points over an equal share.
        odds = min(odds, 1 / (opponents + 1) + .08)
    elif call and opponents > 1:
        # Equity includes every live opponent. Give partial credit for callers
        # still to act instead of pricing a multiway draw as if all will fold.
        odds = call / (pot + call + 0.4 * pending_chips)
    if call and equity + policy.willingness + rng.uniform(-0.09, 0.12) < odds:
        return "fold", None
    if options["min_to"] is not None:
        edge = equity - 1 / (opponents + 1)
        if rng.random() < min(policy.ceiling, policy.pressure + policy.slope * max(0, edge)):
            size = round((pot + call) * rng.choice(policy.sizes))
            target = max(options["min_to"], options["high"] + size)
            return options["legal_actions"][-1], min(target, options["max_to"])
    return ("call" if call else "check"), None
