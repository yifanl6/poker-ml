"""Bounded route labels and request timings. Never capture public or private hand data."""

import json
import logging
import os
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.exposition import CONTENT_TYPE_LATEST

from src.model_bundle import bundle_id

log = logging.getLogger("riverlens.requests")
if not log.handlers:
    log.addHandler(logging.StreamHandler())
log.setLevel(logging.INFO)
log.propagate = False


def monitor(app: FastAPI, role: str):
    registry = CollectorRegistry()
    digest = bundle_id()
    app.state.bundle_id = digest
    Gauge("riverlens_bundle", "Loaded model bundle", ["role", "sha256"],
          registry=registry).labels(role, digest).set(1)
    count = Counter("riverlens_requests", "Completed HTTP requests",
                    ["role", "route", "status"], registry=registry)
    duration = Histogram("riverlens_request_seconds", "HTTP response latency in seconds",
                         ["role", "route"], registry=registry)
    active = Gauge("riverlens_in_flight", "Active HTTP requests", ["role"],
                   registry=registry).labels(role)

    @app.get("/metrics", include_in_schema=False)
    async def metrics():
        return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.middleware("http")
    async def instrument(request: Request, call_next):
        if request.url.path in ("/metrics", "/health"):
            return await call_next(request)
        start = perf_counter()
        status = 500
        request_id = uuid4().hex
        active.inc()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            status = response.status_code
            return response
        finally:
            active.dec()
            elapsed = perf_counter() - start
            route = getattr(request.scope.get("route"), "path", None) or "other"
            count.labels(role, route, str(status)).inc()
            duration.labels(role, route).observe(elapsed)
            if os.getenv("RIVERLENS_LOG_REQUESTS") == "1":
                log.info(json.dumps(dict(role=role, request_id=request_id, route=route,
                                         status=status, duration_ms=round(elapsed * 1000, 2))))
