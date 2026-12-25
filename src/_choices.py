"""Single bot policy shared by live Python and compiled simulations."""


def policy_action(strength, opponents, pot, call, high, minimum, maximum, aggressive_move,
                  rng, policy, willingness, pressure, unraised, pending_chips, facing_raise):
    odds = call / (pot + call)
    if unraised:
        odds = min(odds, 1 / (opponents + 1) + .08)
    elif call and opponents > 1:
        odds = call / (pot + call + .4 * pending_chips)
    if call and strength + policy.willingness + willingness + rng.uniform(-.09, .12) < odds:
        return "fold", None
    if minimum > 0:
        edge = strength - 1 / (opponents + 1)
        chance = policy.pressure + pressure + policy.slope * max(0, edge)
        # Avoid treating every subsequent raise as a fresh opening opportunity.
        if call and not unraised and facing_raise:
            chance *= .65
        if rng.random() < max(.002, min(policy.ceiling, chance)):
            size = round((pot + call) * rng.choice(policy.sizes))
            target = max(minimum, high + size)
            return aggressive_move, min(target, maximum)
    return ("call" if call else "check"), None
