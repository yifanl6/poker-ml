"""Estimate live practice decisions and simulate ended or saved sessions."""

from functools import partial
from uuid import UUID

from anyio import CapacityLimiter, to_thread

from fastapi import APIRouter, HTTPException, Request

from src import library
from src.simulation import ReviewRequest, live_analysis, simulate_review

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
async def practice_insights(game_id: str, revision: int, request: Request):
    """Freeze the current public decision before releasing the event loop."""
    game = request.app.state.games.get(game_id)
    if game.revision != revision or game.status != "active" or game.hand.actor != game.hand.hero:
        raise HTTPException(409, "Insights require your current active turn.")
    # Stored frames and events are append-only. Never pass the private Hand to inference.
    record = game.hands[-1]
    hand = dict(frames=list(record["frames"]), events=list(record["events"]),
                profiles=record["profiles"])
    styles = game.public_lineup().get("bot_personalities", {})
    report = await local_simulation(request, live_analysis, hand, styles=styles)
    return dict(revision=revision, **report)
