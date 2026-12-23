"""Shared public-input boundary for the API and the private analysis worker."""

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import httpx
from pydantic import ValidationError

from src.analysis_service import Analysis, AnalysisInput
from src.table import InvalidPrefix


def configure_errors(app: FastAPI):
    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # The default validation response can echo private card deals.
        issues = [
            {"loc": item["loc"], "msg": item["msg"], "type": item["type"]}
            for item in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": issues})

    @app.exception_handler(InvalidPrefix)
    async def invalid_prefix(request: Request, exc: InvalidPrefix):
        return JSONResponse(
            status_code=422,
            content={"detail": [{"loc": ["body"], "msg": str(exc), "type": "invalid_prefix"}]},
        )


async def remote_analysis(worker: httpx.AsyncClient, prefix: AnalysisInput) -> Analysis:
    try:
        response = await worker.post("/v1/analyze", json=prefix.model_dump(mode="json"))
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Simulation timed out.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(503, "Simulation worker unavailable.") from exc

    if response.status_code == 422:
        # Only relay the public replay error. Never proxy arbitrary worker payloads.
        try:
            issue = response.json()["detail"][0]
            kind, message = issue["type"], issue["msg"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise HTTPException(502, "Invalid worker response.") from exc
        if kind == "invalid_prefix" and isinstance(message, str):
            raise InvalidPrefix(message)
    if response.status_code in (429, 503):
        raise HTTPException(503, "Simulation worker unavailable.")
    if response.status_code != 200:
        raise HTTPException(502, "Simulation worker failed.")
    try:
        return Analysis.model_validate_json(response.content)
    except ValidationError as exc:
        raise HTTPException(502, "Invalid worker response.") from exc
