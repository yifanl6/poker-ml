"""Estimate live practice decisions and simulate ended or saved sessions."""

from functools import partial
import json
from uuid import UUID

from anyio import CapacityLimiter, to_thread
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from src import library
from src.simulation import ReviewRequest, live_analysis, live_stages, simulate_review

router = APIRouter(prefix="/v1", tags=["Practice simulations"])


async def local_simulation(request, fn, *args, **kwargs):
    """Share a single simulation slot across routes. Keep health and table actions responsive."""
    state = request.app.state
    if not hasattr(state, "simulation_capacity"):
        state.simulation_capacity = CapacityLimiter(1)
    return await to_thread.run_sync(partial(fn, *args, **kwargs), limiter=state.simulation_capacity)


def analyze_review(review, settings):
    try:
        return simulate_review(review, settings)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/play/{game_id}/simulate")
async def ended_game(game_id: str, settings: ReviewRequest, request: Request):
    """Compare alternatives to a recorded move after ending the practice game."""
    review = request.app.state.games.get(game_id).review()
    return await local_simulation(request, analyze_review, review, settings)


def _saved_review(review_id, settings, request):
    return analyze_review(library.open_review(review_id, request), settings)


@router.post("/reviews/{review_id}/simulate")
async def saved_game(review_id: UUID, settings: ReviewRequest, request: Request):
    """Analyze a saved decision without the original in-memory table."""
    return await local_simulation(request, _saved_review, review_id, settings, request)


@router.get("/play/{game_id}/insights")
async def practice_insights(game_id: str, revision: int, request: Request, progressive: bool = False):
    """Freeze the current public decision before releasing the event loop."""
    game = request.app.state.games.get(game_id)
    if game.revision != revision or game.status != "active" or game.hand.actor != game.hand.hero:
        raise HTTPException(409, "Insights require your current active turn.")
    # Stored frames and events are append-only. Never pass the private Hand to inference.
    record = game.hands[-1]
    hand = dict(frames=list(record["frames"]), events=list(record["events"]),
                profiles=record["profiles"])
    styles = game.public_lineup().get("bot_personalities", {})

    async def complete(stages=None):
        # Serialize duplicate EV work per game. Never hold the lock while sending data.
        async with game.insights_lock:
            if revision != game.revision:
                return None
            if game.insights_cache is None:
                if stages is None:
                    full = await local_simulation(request, live_analysis, hand, styles=styles)
                else:
                    full = await local_simulation(request, next, stages)
                if revision != game.revision:
                    return None
                game.insights_cache = dict(revision=revision, **full)
            return game.insights_cache

    if progressive:
        async def lines():
            stages = None
            if game.insights_cache is None:
                stages = live_stages(hand, styles)
                equity = await local_simulation(request, next, stages)
                if revision != game.revision:
                    return
                yield json.dumps(dict(revision=revision, **equity), allow_nan=False) + "\n"
            result = await complete(stages)
            if result:
                yield json.dumps(result, allow_nan=False) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson",
                                 headers={"X-Accel-Buffering": "no"})

    result = await complete()
    if result is None:
        raise HTTPException(409, "This turn has changed.")
    return result
