"""Private, stateless simulation server. One active CPU job per replica."""

from contextlib import asynccontextmanager

from anyio import CapacityLimiter, to_thread
from fastapi import FastAPI, Request

from src.analysis_service import Analysis, AnalysisInput, AnalysisService
from src.simulation_http import configure_errors
from src.telemetry import monitor


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = AnalysisService()
    app.state.capacity = CapacityLimiter(1)
    try:
        yield
    finally:
        del app.state.engine


app = FastAPI(title="RiverLens worker", lifespan=lifespan, openapi_url=None)
configure_errors(app)
monitor(app, "worker")


@app.get("/health")
async def health():
    return {"status": "ready", "role": "simulation", "bundle_id": app.state.bundle_id}


@app.post("/v1/analyze")
async def analyze(prefix: AnalysisInput, request: Request) -> Analysis:
    state = request.app.state
    return await to_thread.run_sync(state.engine.analyze, prefix, limiter=state.capacity)
