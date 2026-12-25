"""Run locally with python -m uvicorn src.api:app --host 127.0.0.1."""

from contextlib import asynccontextmanager
import json
import os
import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
import httpx
import psycopg
from fastapi.responses import JSONResponse

from src.analysis_service import Analysis, AnalysisInput, AnalysisService, Prediction
from src.table import Prefix, Table, TableView
from src.simulation_http import configure_errors, remote_analysis
from src.telemetry import monitor
from src.dashboard_data import ARTIFACT
from src import library, play_api, simulation_api
from src.sandbox import Scenario, sandbox_equity


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = AnalysisService()
    app.state.games = play_api.Tables()
    app.state.dsn = os.getenv("DATABASE_URL")
    if os.getenv("REQUIRE_DATABASE") == "1" and not app.state.dsn:
        raise RuntimeError("Set DATABASE_URL when REQUIRE_DATABASE=1")
    if app.state.dsn:
        try:
            library.initialize(app.state.dsn)
        except psycopg.Error:
            if os.getenv("REQUIRE_DATABASE") == "1":
                raise
            logging.warning("Saved hands unavailable. Check PostgreSQL and restart the service.")
            app.state.dsn = None
    url = os.getenv("SIMULATION_URL")
    app.state.worker = None
    try:
        if url:
            # A fresh connection lets a Service distribute work across new replicas.
            async with httpx.AsyncClient(
                base_url=url, trust_env=False, timeout=httpx.Timeout(30, connect=2),
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=0),
            ) as worker:
                app.state.worker = worker
                yield
        else:
            yield
    finally:
        app.state.worker = None
        del app.state.games
        del app.state.service


app = FastAPI(
    title="Poker replay and inference",
    version="1.0.0",
    lifespan=lifespan,
    description=(
        "Six seats. Play supports custom blinds and stacks. Replay uses 50/100 blinds "
        "and 10,000 chips per seat. Send only hero cards and public PHH events."
    ),
)
app.include_router(library.router)
app.include_router(play_api.router)
app.include_router(simulation_api.router)
configure_errors(app)
monitor(app, "api")


@app.exception_handler(psycopg.Error)
async def database_error(request: Request, exc: psycopg.Error):
    return JSONResponse(
        status_code=503, content={"detail": "Could not access saved hands. Check PostgreSQL."}
    )


@app.get("/v1/research")
def research():
    """Return development-only aggregate results exported from the research notebooks."""
    return json.loads(ARTIFACT.read_text())


@app.middleware("http")
async def private_response(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/health")
async def health(request: Request):
    """Report readiness once the model artifacts have loaded."""
    models = request.app.state.service.gru.models
    return {
        "status": "ready",
        "bundle_id": request.app.state.bundle_id,
        "library": "postgresql" if request.app.state.dsn else "disabled",
        "simulation": "worker" if request.app.state.worker is not None else "local",
        "gru_models": {key: len(v) for key, v in models.items()},
        "device": "cpu",
        "bundles": ["gru_v1", "ranges_v1", "ranges_v2", "ranges_play_v2", "response_v1", "sizing_v1"],
    }


@app.post("/v1/sandbox")
async def sandbox(scenario: Scenario, request: Request):
    """Compare fixed hands and uniform random opponents without a betting history."""
    return await simulation_api.local_simulation(request, sandbox_equity, scenario)


@app.post("/v1/state")
def state(prefix: Prefix) -> TableView:
    """Rebuild the public table at any legal cutoff, before awarding the pot."""
    return Table.replay(prefix).view()


@app.post("/v1/predict")
def predict(prefix: Prefix, request: Request) -> Prediction:
    """Forecast the next action and, where applicable, opponent opening or hero ahead."""
    return request.app.state.service.predict(Table.replay(prefix))


@app.post("/v1/analyze")
async def analyze(prefix: AnalysisInput, request: Request) -> Analysis:
    """Evaluate hero's legal postflop choices using the assumption-limited betting tree."""
    worker = request.app.state.worker
    if worker is not None:
        return await remote_analysis(worker, prefix)
    return await simulation_api.local_simulation(request, request.app.state.service.analyze, prefix)


dist = Path(__file__).resolve().parents[1] / "web" / "dist"
if (dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=dist, html=True), name="web")
