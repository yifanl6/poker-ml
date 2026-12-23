"""Run locally with python -m uvicorn src.api:app --host 127.0.0.1."""

from contextlib import asynccontextmanager
import json
import os
import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
import psycopg
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.analysis_service import Analysis, AnalysisInput, AnalysisService, Prediction
from src.table import InvalidPrefix, Prefix, Table, TableView
from src.dashboard_data import ARTIFACT
from src import library


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = AnalysisService()
    app.state.dsn = os.getenv("DATABASE_URL")
    if app.state.dsn:
        try:
            library.initialize(app.state.dsn)
        except psycopg.Error:
            logging.warning("Saved hands unavailable. Check PostgreSQL and restart the service.")
            app.state.dsn = None
    try:
        yield
    finally:
        del app.state.service


app = FastAPI(
    title="Poker replay and inference",
    version="1.0.0",
    lifespan=lifespan,
    description="Six seats, 50/100 blinds and 10,000 chips per seat. Send only hero cards and public PHH events through the current moment.",
)
app.include_router(library.router)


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


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # FastAPI's default validation payload can echo a private card deal.
    issues = [{"loc": item["loc"], "msg": item["msg"], "type": item["type"]} for item in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": issues})


@app.exception_handler(InvalidPrefix)
async def invalid_prefix(request: Request, exc: InvalidPrefix):
    return JSONResponse(
        status_code=422,
        content={"detail": [{"loc": ["body"], "msg": str(exc), "type": "invalid_prefix"}]},
    )


@app.get("/health")
def health(request: Request):
    """Report readiness once the model artifacts have loaded."""
    models = request.app.state.service.gru.models
    return {
        "status": "ready",
        "library": "postgresql" if request.app.state.dsn else "disabled",
        "gru_models": {key: len(v) for key, v in models.items()},
        "device": "cpu",
        "bundles": ["gru_v1", "ranges_v1", "response_v1", "sizing_v1"],
    }


@app.post("/v1/state")
def state(prefix: Prefix) -> TableView:
    """Rebuild the public table at any legal cutoff, before awarding the pot."""
    return Table.replay(prefix).view()


@app.post("/v1/predict")
def predict(prefix: Prefix, request: Request) -> Prediction:
    """Forecast the next action and, where applicable, opponent opening or hero ahead."""
    return request.app.state.service.predict(Table.replay(prefix))


@app.post("/v1/analyze")
def analyze(prefix: AnalysisInput, request: Request) -> Analysis:
    """Evaluate hero's legal postflop choices using the assumption-limited betting tree."""
    return request.app.state.service.analyze(prefix)


dist = Path(__file__).resolve().parents[1] / "web" / "dist"
if (dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=dist, html=True), name="web")
