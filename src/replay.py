"""Replay the six-seat, equal-stack Pluribus PHH files, one action at a time."""

import tomllib
from dataclasses import dataclass, replace
from pathlib import Path


def read_hand(path: Path, data_dir: Path) -> dict:
    with path.open("rb") as file:
        hand = tomllib.load(file)
    hand["source_folder"] = path.parent.name
    hand["source_path"] = path.relative_to(data_dir).as_posix()
    return hand


SEATS = ("p1", "p2", "p3", "p4", "p5", "p6")
STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}


@dataclass(frozen=True)
class Action:
    code: str
    seat: str | None = None
    cards: tuple = ()
    target: int | None = None


def parse_action(raw: str) -> Action:
    """Decode the action syntax. The table determines whether cc is a call."""
    def cards(text):
        if len(text) % 2:
            raise ValueError(f"Invalid cards in {raw}")
        return tuple(text[i:i+2] for i in range(0, len(text), 2))

    match raw.split():
        case ["d", "dh", seat, text] if seat in SEATS:
            return Action("dh", seat, cards(text))
        case ["d", "db", text]:
            return Action("db", cards=cards(text))
        case [seat, "cbr", amount] if seat in SEATS:
            return Action("cbr", seat, target=int(amount))
        case [seat, "sm", text] if seat in SEATS:
            return Action("sm", seat, cards(text))
        case [seat, code] if seat in SEATS and code in ("cc", "f", "sm"):
            return Action(code, seat)
        case _:
            raise ValueError(f"Unsupported PHH action {raw!r}")


@dataclass(frozen=True)
class Wager:
    seat: str
    street: str
    target: int
    paid: int
    pot_before: int
    call_cost: int

    @property
    def pot_fraction(self):
        """Bet / prior pot, or raise increment / pot after matching the bet."""
        return (self.paid - self.call_cost) / (self.pot_before + self.call_cost)


@dataclass(frozen=True)
class State:
    # Every per-seat tuple is ordered p1 through p6. Never edit an old frame.
    players: tuple
    stacks: tuple
    contributions: tuple
    pot: int
    active: tuple = SEATS
    holes: tuple = ((),) * 6
    shown: tuple = ()
    board: tuple = ()
    last_wager: Wager | None = None
    last_raiser: str | None = None

    @property
    def street(self):
        return STREETS[len(self.board)]

    @property
    def street_aggressor(self):
        if self.last_wager and self.last_wager.street == self.street:
            return self.last_wager.seat
        return None

    def to_call(self, seat):
        i = SEATS.index(seat)
        return min(self.stacks[i], max(self.contributions) - self.contributions[i])


def initialize(hand):
    blinds = tuple(hand["blinds_or_straddles"])
    stacks = tuple(hand["starting_stacks"])
    if (hand["variant"] != "NT" or len(hand["players"]) != 6 or any(hand["antes"])
            or blinds != (50, 100, 0, 0, 0, 0) or stacks != (10_000,) * 6):
        raise ValueError("Expected a six-seat Pluribus hand with 50/100 blinds")
    remaining = tuple(stack - blind for stack, blind in zip(stacks, blinds))
    return State(tuple(hand["players"]), remaining, blinds, sum(blinds))


def updated(values, i, value):
    """Copy a tuple with one seat changed."""
    return values[:i] + (value,) + values[i+1:]


def apply_action(state, action):
    """Return the new table and a human-readable event name."""
    if action.code == "db":
        board = state.board + action.cards
        if len(action.cards) != (1 if state.board else 3) or len(board) > 5:
            raise ValueError("Unexpected board deal")
        return replace(state, board=board, contributions=(0,) * 6), "board"

    seat = action.seat
    i = SEATS.index(seat)
    if seat not in state.active:
        raise ValueError(f"{seat} has already left the hand")
    if action.code == "dh":
        holes = updated(state.holes, i, action.cards)
        return replace(state, holes=holes), "deal"
    if action.code == "sm" and action.cards:
        if set(action.cards) != set(state.holes[i]):
            raise ValueError(f"Shown cards disagree with the deal for {seat}")
        return replace(state, shown=state.shown + (seat,)), "show"
    if action.code in ("f", "sm"):
        active = tuple(p for p in state.active if p != seat)
        return replace(state, active=active), "fold" if action.code == "f" else "muck"

    committed = state.contributions[i]
    call_cost = state.to_call(seat)
    if action.code == "cc":
        paid = call_cost
        kind = "call" if paid else "check"
    elif action.code == "cbr":
        current = max(state.contributions)
        if action.target <= current:
            raise ValueError("A bet or raise must increase the current wager")
        kind = "raise" if current else "bet"
        paid = action.target - committed
        wager = Wager(seat, state.street, action.target, paid, state.pot, call_cost)
        state = replace(state, last_wager=wager,
                        last_raiser=seat if kind == "raise" else state.last_raiser)
    else:
        raise ValueError(f"Unsupported action {action}")
    if paid > state.stacks[i]:
        raise ValueError(f"{seat} cannot afford {paid}")
    return replace(
        state,
        pot=state.pot + paid,
        stacks=updated(state.stacks, i, state.stacks[i] - paid),
        contributions=updated(state.contributions, i, committed + paid),
    ), kind


@dataclass(frozen=True)
class Frame:
    number: int
    raw: str
    kind: str
    state: State


def replay(hand):
    """Frame 0 includes blinds. Frame n follows the nth recorded action."""
    state = initialize(hand)
    frames = [Frame(0, "blinds", "blinds", state)]
    for number, raw in enumerate(hand["actions"], start=1):
        try:
            state, kind = apply_action(state, parse_action(raw))
        except ValueError as exc:
            raise ValueError(f"{hand['source_path']} action {number} ({raw}): {exc}") from exc
        frames.append(Frame(number, raw, kind, state))
    return frames


def settle(hand, state):
    """Apply recorded payouts, including uncalled chips, after the last frame."""
    final = tuple(hand["finishing_stacks"])
    payouts = [end - start for end, start in zip(final, state.stacks, strict=True)]
    if sum(payouts) != state.pot or any(
        amount < 0 or (amount and seat not in state.active)
        for seat, amount in zip(SEATS, payouts)
    ):
        raise ValueError(f"Inconsistent payouts in {hand['source_path']}")
    return replace(state, stacks=final, pot=0, contributions=(0,) * 6)


def decisions(hand, frames):
    """Pair the actor's view BEFORE each betting decision with its label."""
    for previous, current in zip(frames, frames[1:]):
        if current.kind not in ("check", "call", "fold", "bet", "raise"):
            continue
        state = previous.state
        seat = current.raw.split()[0]
        i = SEATS.index(seat)
        wager = state.last_wager
        yield {
            "source_folder": hand["source_folder"],
            "source_path": hand["source_path"],
            "action_no": current.number,
            "actor": seat,
            "player": state.players[i],
            "hole_cards": state.holes[i],
            "street": state.street,
            "board": state.board,
            "active": state.active,
            "stacks": state.stacks,
            "contributions": state.contributions,
            "pot": state.pot,
            "to_call": state.to_call(seat),
            "last_raiser": state.last_raiser,
            "street_aggressor": state.street_aggressor,
            "last_aggressor": wager.seat if wager else None,
            "last_wager_street": wager.street if wager else None,
            "last_wager_fraction": wager.pot_fraction if wager else None,
            "label": current.kind,
        }
