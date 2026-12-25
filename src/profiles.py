"""Per-seat public statistics frozen at the start of each practice hand."""

from dataclasses import dataclass

from src.replay import SEATS


@dataclass
class Profile:
    hands: int = 0
    entered: int = 0
    raised: int = 0
    actions: int = 0
    aggressive: int = 0
    faced: int = 0
    folded: int = 0
    net_bb: float = 0
    last_bb: float | None = None
    momentum: float = 0

    def snapshot(self):
        def rate(n, d):
            return n / d if d else None

        return dict(hands=self.hands, vpip=rate(self.entered, self.hands),
                    pfr=rate(self.raised, self.hands), aggression=rate(self.aggressive, self.actions),
                    fold_rate=rate(self.folded, self.faced), faced=self.faced,
                    net_bb=self.net_bb, last_bb=self.last_bb, momentum=self.momentum)


def new_profiles():
    return {s: Profile() for s in SEATS}


def snapshots(profiles):
    return {s: profile.snapshot() for s, profile in profiles.items()}


def observe(profiles, hand):
    """Count a settled hand once, including immediate folds and before any rebuy."""
    final = hand["frames"][-1]
    if not final["result"]:
        return
    entered, raised = set(), set()
    for before, event in zip(hand["frames"][:-1], hand["events"][2:], strict=True):
        if "seat" not in event:
            continue
        seat, action = event["seat"], event["action"]
        p = profiles[seat]
        if before["to_call"]:
            p.faced += 1
            p.folded += action == "fold"
        if before["street"] == "preflop":
            if action in ("call", "raise"):
                entered.add(seat)
            if action == "raise":
                raised.add(seat)
        else:
            p.actions += 1
            p.aggressive += action in ("bet", "raise")
    for row in final["players"]:
        seat = row["seat"]
        p = profiles[seat]
        p.hands += 1
        p.entered += seat in entered
        p.raised += seat in raised
        p.last_bb = (row["stack"] - row["start"]) / final["big"]
        p.net_bb += p.last_bb
        # One large pot cannot dominate a session. The effect halves each hand.
        p.momentum = .5 * p.momentum + .5 * max(-1., min(1., p.last_bb / 10))


def before_hand(review, index):
    hand = review["hands"][index]
    if "profiles" in hand:
        return hand["profiles"]
    # Older recordings contain events but no snapshots.
    profiles = new_profiles()
    for previous in review["hands"][:index]:
        observe(profiles, previous)
    return snapshots(profiles)
