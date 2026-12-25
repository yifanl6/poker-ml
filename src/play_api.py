"""Private, process-local practice tables for the single-user app."""

from collections import OrderedDict
from secrets import randbelow, token_urlsafe
from typing import Annotated, Literal
from uuid import uuid4

from anyio import Lock
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src import library
from src.bots import Personality, TableMode, lineup
from src.play import Hand
from src.profiles import new_profiles, observe, snapshots
from src.replay import SEATS
from src.table import Seat

router = APIRouter(prefix="/v1/play", tags=["Play"])
Chips = Annotated[int, Field(ge=1, le=1_000_000_000)]


class Setup(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    name: str = Field(default="You", min_length=1, max_length=24)
    chips: Chips = 10_000
    bot_stacks: list[Chips] | None = Field(default=None, min_length=5, max_length=5)
    table_mode: TableMode = "mixed"
    bot_personalities: list[Personality] | None = Field(default=None, min_length=5, max_length=5)
    small: Chips = 50
    big: Chips = 100
    seat: Seat | None = None
    cards: str | None = Field(default=None, pattern=r"^([2-9TJQKA][cdhs]){2}$")

    @model_validator(mode="after")
    def validate_deal(self):
        if (self.table_mode == "custom") != (self.bot_personalities is not None):
            raise ValueError("Supply five bot personalities only for a custom table.")
        if self.small >= self.big:
            raise ValueError("The small blind must be less than the big blind.")
        if self.cards and self.cards[:2] == self.cards[2:]:
            raise ValueError("Select two different cards.")
        return self


class Move(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    revision: int = Field(ge=0)
    action: Literal[
        "advance", "next", "fold", "call", "check", "bet", "raise", "pause", "resume", "end"
    ]
    to: int | None = None


class Game:
    def __init__(self, setup):
        self.id = token_urlsafe(24)
        self.review_id = uuid4()
        self.status = "active"
        self.hands = []
        self.profiles = new_profiles()
        self.revision = 0
        self.insights_lock = Lock()
        self.insights_cache = None
        hero = SEATS.index(setup.seat) if setup.seat else randbelow(6)
        self.buyins = list(setup.bot_stacks or [setup.chips] * 5)
        self.buyins.insert(hero, setup.chips)
        self.table_mode = setup.table_mode
        seats = [seat for seat in SEATS if seat != SEATS[hero]]
        styles = lineup(self.table_mode, setup.bot_personalities)
        self.personalities = dict(zip(seats, styles, strict=True))
        self.hand = Hand(self.buyins, setup.small, setup.big, hero, setup.cards,
                         personalities=self.personalities)
        bots = iter(["Alex", "Maya", "Leo", "Sam", "Nina"])
        self.names = {seat: setup.name if i == hero else next(bots)
                      for i, seat in enumerate(SEATS)}
        for seat, name in self.names.items():
            if seat != SEATS[hero] and name.casefold() == setup.name.casefold():
                self.names[seat] += " (bot)"

        self.record_deal()

    @property
    def number(self):
        return len(self.hands)

    def record_deal(self):
        # Frame zero contains both forced blinds. No private deck or bot state is stored.
        frame = self.hand.view()
        self.hand.profiles = snapshots(self.profiles)
        self.hands.append(dict(events=frame.pop("events"), frames=[frame],
                               profiles=self.hand.profiles))

    def record_action(self):
        # Store each public event once, independently of the bounded live log.
        frame = self.hand.view()
        self.hands[-1]["events"].append(frame.pop("events")[-1])
        self.hands[-1]["frames"].append(frame)

    def review(self):
        if self.status != "ended":
            raise HTTPException(409, "End the game before reviewing it.")
        return dict(names=self.names, hands=self.hands, **self.public_lineup())

    def public_lineup(self):
        data = dict(table_mode=self.table_mode)
        if self.table_mode != "hidden":
            data["bot_personalities"] = self.personalities.copy()
        return data

    def view(self):
        data = dict(id=self.id, number=self.number, revision=self.revision,
                    status=self.status, names=self.names, state=self.hand.view(),
                    profiles=self.hand.profiles,
                    **self.public_lineup())
        if self.status == "ended":
            data["review"] = self.review()
        return data

    def step(self, move):
        if move.revision != self.revision:
            raise HTTPException(409, "The table has changed. Refresh to resume.")
        hand = self.hand
        if move.to is not None and move.action not in ("bet", "raise"):
            raise ValueError("Only bets and raises take an amount.")
        if self.status == "ended":
            raise ValueError("This game has ended.")
        if move.action == "end":
            self.status = "ended"
        elif move.action == "resume" and self.status == "paused":
            self.status = "active"
        elif self.status == "paused":
            raise ValueError("Resume the game first.")
        elif move.action == "pause":
            self.status = "paused"
        elif move.action == "resume":
            raise ValueError("This game is already active.")
        elif move.action == "next":
            if not hand.result:
                raise ValueError("Finish this hand first.")
            observe(self.profiles, self.hands[-1])
            stacks = [stack or buyin for stack, buyin in zip(hand.stacks, self.buyins)]
            self.hand = Hand(stacks, hand.small, hand.big, hand.hero,
                             button=(hand.button + 1) % 6, personalities=self.personalities)
            self.record_deal()
        else:
            if move.action == "advance":
                hand.advance()
            elif hand.actor == hand.hero:
                hand.act(move.action, move.to)
            else:
                raise ValueError("Wait for your turn.")
            self.record_action()
        self.insights_cache = None
        self.revision += 1


class Tables:
    def __init__(self):
        self.games = OrderedDict()

    def add(self, game):
        self.games[game.id] = game
        if len(self.games) > 128:
            self.games.popitem(last=False)

    def get(self, game_id):
        if game_id not in self.games:
            raise HTTPException(404, "This table has expired. Start a new table.")
        self.games.move_to_end(game_id)
        return self.games[game_id]


@router.post("")
async def start_table(setup: Setup, request: Request):
    """Bot stacks and custom styles follow ascending seat number, skipping the human."""
    game = Game(setup)
    request.app.state.games.add(game)
    return game.view()


@router.get("/{game_id}")
async def resume_table(game_id: str, request: Request):
    return request.app.state.games.get(game_id).view()


@router.post("/{game_id}/step")
async def play_step(game_id: str, move: Move, request: Request):
    """Advance one action. The revision check and mutation run in one event-loop turn."""
    game = request.app.state.games.get(game_id)
    try:
        game.step(move)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return game.view()


@router.post("/{game_id}/save")
async def save_review(game_id: str, request: Request):
    """Save the server's finished recording without its live table token."""
    game = request.app.state.games.get(game_id)
    review = game.review()
    return await run_in_threadpool(library.save_review, request, game.review_id, review)
