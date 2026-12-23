"""A stateless, hero-visible view of the existing six-seat PHH replay."""

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.multiway import BB, BettingRound, public_round
from src.replay import SEATS, State
from src.strength import known_cards

Seat = Literal["p1", "p2", "p3", "p4", "p5", "p6"]
POSITIONS = ("SB", "BB", "UTG", "HJ", "CO", "BTN")
PublicEvent = Annotated[
    str,
    Field(max_length=24, pattern=r"^(p[1-6] (cc|f|cbr [1-9][0-9]{0,4})|d db ([2-9TJQKA][cdhs]){1,3})$"),
]


class Prefix(BaseModel):
    """Only hero's two cards and the public actions already observed."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "example": {
                "hero": "p4",
                "cards": "Ah4h",
                "actions": [
                    "p3 f",
                    "p4 cbr 210",
                    "p5 f",
                    "p6 f",
                    "p1 cc",
                    "p2 f",
                    "d db 7d5h9d",
                    "p1 cc",
                    "p4 cc",
                    "d db 7c",
                    "p1 cc",
                    "p4 cc",
                    "d db Qh",
                    "p1 cbr 230",
                ],
            }
        },
    )
    hero: Seat
    cards: str = Field(
        pattern=r"^([2-9TJQKA][cdhs]){2}$", description="Hero cards in PHH notation, e.g. Ah4h"
    )
    actions: list[PublicEvent] = Field(
        default_factory=list,
        max_length=600,
        description="Public PHH prefix. A cbr amount is a street total in chips.",
    )


class Player(BaseModel):
    seat: Seat
    position: str
    stack: int
    street_commitment: int
    hand_commitment: int
    folded: bool
    all_in: bool
    last_action: str | None


class WagerView(BaseModel):
    seat: Seat
    street: str
    action: Literal["bet", "raise"]
    to: int
    paid: int
    pot_before: int
    pot_fraction: float


class TableView(BaseModel):
    hero: Seat
    hero_cards: list[str]
    street: str
    board: list[str]
    pot: int
    players: list[Player]
    pending: list[Seat]
    status: Literal["betting", "awaiting_board", "uncontested", "showdown"]
    actor: Seat | None
    legal_actions: list[str]
    to_call: int | None
    min_to: int | None
    max_to: int | None
    all_in_only: bool
    last_wager: WagerView | None
    street_aggressor: Seat | None
    last_raiser: Seat | None
    event_count: int


class InvalidPrefix(ValueError):
    """Safe error text for invalid public inputs."""


@dataclass(frozen=True)
class Table:
    prefix: Prefix
    state: State
    tracker: BettingRound

    @classmethod
    def replay(cls, prefix: Prefix):
        try:
            state, tracker = public_round(prefix.actions)
        except ValueError as error:
            raise InvalidPrefix(
                "Illegal public sequence. Check turn order, board deals and wager limits."
            ) from error
        try:
            known_cards(prefix.cards, state.board)
        except ValueError as error:
            raise InvalidPrefix("Hero and board cards must be distinct.") from error
        if state.pot + sum(state.stacks) != len(SEATS) * 100 * BB:
            raise RuntimeError("Chip conservation failed")
        return cls(prefix, state, tracker)

    def view(self) -> TableView:
        s, t = self.state, self.tracker
        if t.pending:
            status = "betting"
        elif len(s.active) == 1:
            status = "uncontested"
        elif s.street == "river":
            status = "showdown"
        else:
            status = "awaiting_board"
        row = t.view(s)[0] if t.pending else {}
        players = [
            Player(
                seat=seat,
                position=POSITIONS[i],
                stack=s.stacks[i],
                street_commitment=s.contributions[i],
                hand_commitment=100 * BB - s.stacks[i],
                folded=seat not in s.active,
                all_in=s.stacks[i] == 0,
                last_action=t.previous.get(seat),
            )
            for i, seat in enumerate(SEATS)
        ]
        w = s.last_wager
        wager = (
            None
            if w is None
            else WagerView(
                seat=w.seat,
                street=w.street,
                action="raise" if w.target > w.paid - w.call_cost else "bet",
                to=w.target,
                paid=w.paid,
                pot_before=w.pot_before,
                pot_fraction=w.pot_fraction,
            )
        )
        return TableView(
            hero=self.prefix.hero,
            hero_cards=[self.prefix.cards[:2], self.prefix.cards[2:]],
            street=s.street,
            board=list(s.board),
            pot=s.pot,
            players=players,
            pending=t.pending,
            status=status,
            actor=row.get("actor"),
            legal_actions=row.get("legal_actions", "").split(),
            to_call=row.get("to_call"),
            min_to=row.get("min_to"),
            max_to=row.get("max_to"),
            all_in_only=row.get("all_in_only", False),
            last_wager=wager,
            street_aggressor=s.street_aggressor,
            last_raiser=s.last_raiser,
            event_count=len(t.history),
        )
