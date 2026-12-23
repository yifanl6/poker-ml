"""Single-user PostgreSQL library of public replays and a saved playhead."""

from datetime import datetime
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from src.table import Prefix, Table

router = APIRouter(prefix="/v1", tags=["Saved hands"])


class Replay(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=80)
    hand: Prefix
    cursor: int = Field(ge=0)
    source: str | None = Field(default=None, max_length=30)

    @model_validator(mode="after")
    def check_cursor(self):
        if self.cursor > len(self.hand.actions):
            raise ValueError("Cursor exceeds action count")
        return self


class Saved(Replay):
    id: UUID
    created_at: datetime


def initialize(dsn):
    with psycopg.connect(dsn, connect_timeout=4) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS riverlens_hands (
                id UUID PRIMARY KEY,
                title VARCHAR(80) NOT NULL,
                hand JSONB NOT NULL,
                cursor INTEGER NOT NULL CHECK (cursor >= 0 AND cursor <= jsonb_array_length(hand->'actions')),
                source VARCHAR(30),
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
        """
        )

        db.execute(
            """
            CREATE TABLE IF NOT EXISTS riverlens_reviews (
                id UUID PRIMARY KEY,
                recording JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )


def connect(request):
    if not getattr(request.app.state, "dsn", None):
        raise HTTPException(503, "Start the local PostgreSQL service to use saved hands.")
    return psycopg.connect(request.app.state.dsn, row_factory=dict_row, connect_timeout=4)


@router.get("/hands")
def library(request: Request) -> list[Saved]:
    with connect(request) as db:
        return db.execute("SELECT * FROM riverlens_hands ORDER BY created_at DESC, id").fetchall()


@router.post("/hands", status_code=201)
def save(item: Replay, request: Request) -> Saved:
    Table.replay(item.hand)
    with connect(request) as db:
        return db.execute(
            """
             INSERT INTO riverlens_hands (id,title,hand,cursor,source)
             VALUES (%s,%s,%s,%s,%s) RETURNING *
             """,
            (uuid4(), item.title, Jsonb(item.hand.model_dump()), item.cursor, item.source),
        ).fetchone()


@router.delete("/hands/{hand_id}", status_code=204)
def remove(hand_id: UUID, request: Request):
    with connect(request) as db:
        if not db.execute("DELETE FROM riverlens_hands WHERE id=%s", (hand_id,)).rowcount:
            raise HTTPException(404, "Hand no longer exists")
    return Response(status_code=204)


def save_review(request, review_id, review):
    with connect(request) as db:
        db.execute(
            """INSERT INTO riverlens_reviews (id, recording) VALUES (%s, %s)
               ON CONFLICT (id) DO NOTHING""",
            (review_id, Jsonb(review)),
        )
    return {"id": review_id}


@router.get("/reviews")
def reviews(request: Request):
    with connect(request) as db:
        return db.execute(
            """SELECT id, created_at, jsonb_array_length(recording->'hands') AS count,
                      recording->'names'->>(recording#>>'{hands,0,frames,0,hero}') AS player
               FROM riverlens_reviews ORDER BY created_at DESC, id"""
        ).fetchall()


@router.get("/reviews/{review_id}")
def open_review(review_id: UUID, request: Request):
    with connect(request) as db:
        row = db.execute("SELECT recording FROM riverlens_reviews WHERE id=%s", (review_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Review no longer exists")
        return row["recording"]


@router.delete("/reviews/{review_id}", status_code=204)
def delete_review(review_id: UUID, request: Request):
    with connect(request) as db:
        if not db.execute("DELETE FROM riverlens_reviews WHERE id=%s", (review_id,)).rowcount:
            raise HTTPException(404, "Review no longer exists")
    return Response(status_code=204)
