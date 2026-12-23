"""Bounded, loopback-only RiverLens integration checks and load generator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request

HAND = dict(
    cards="Ah8h", hero="p6",
    actions=["p3 f", "p4 cbr 225", "p5 f", "p6 cc", "p1 f", "p2 cc",
             "d db KhTh6c", "p2 cc", "p4 cbr 362"],
)


def call(port, path, payload=None, method=None):
    request = Request(f"http://127.0.0.1:{port}{path}", method=method,
                      data=None if payload is None else json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=35) as response:
        return json.load(response) if response.status != 204 else None


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def smoke(port, offline=False):
    health = call(port, "/health")
    check(health["simulation"] == "worker", "API is not in distributed mode")
    check(call(port, "/v1/state", HAND)["pot"] == 1087, "Unexpected hand state")
    check(call(port, "/v1/predict", HAND)["state"]["actor"] == "p6", "Wrong actor")
    if offline:
        try:
            call(port, "/v1/analyze", HAND)
        except HTTPError as exc:
            check(exc.code in (503, 504), f"Unexpected failure status {exc.code}")
            print("Worker unavailable as expected. Replay and prediction still work.")
            return
        raise RuntimeError("Worker unexpectedly available")
    first = call(port, "/v1/analyze", HAND)
    check(first["equity"]["deals"] == 2048, "Expected 2,048 deals")
    check(call(port, "/v1/analyze", HAND) == first, "Seeded replay changed")
    check(health["library"] == "postgresql", "Database disabled")
    item = call(port, "/v1/hands", dict(hand=HAND, cursor=9, title="RiverLens service check"))
    try:
        check(item in call(port, "/v1/hands"), "Saved hand missing")
    finally:
        call(port, "/v1/hands/" + item["id"], method="DELETE")
    print("Replay, prediction, seeded worker analysis and PostgreSQL round trip passed.")


def load(port, seconds, clients, report_path=None, max_p95_ms=None):
    health = call(port, "/health")
    warm = call(port, "/v1/analyze", dict(HAND, trials=2048))
    check(warm["equity"]["deals"] == 2048, "Warm-up failed")
    started = monotonic()
    deadline = started + seconds

    def send(_):
        results = []
        while monotonic() < deadline:
            now = monotonic()
            try:
                data = call(port, "/v1/analyze", dict(HAND, trials=2048))
                code = "ok" if data == warm else "inconsistent result"
            except HTTPError as exc:
                code = str(exc.code)
            except (URLError, OSError, ValueError, KeyError) as exc:
                code = type(exc).__name__
            results.append((code, monotonic() - now))
        return results

    with ThreadPoolExecutor(max_workers=clients) as pool:
        results = [row for batch in pool.map(send, range(clients)) for row in batch]
    elapsed = monotonic() - started
    times = sorted(t * 1000 for code, t in results if code == "ok")
    report = dict(utc=datetime.now(timezone.utc).isoformat(), bundle_id=health["bundle_id"],
                  mode=health["simulation"], trials=2048, port=port,
                  seconds=round(elapsed, 2), clients=clients, requests=len(results),
                  statuses=Counter(code for code, _ in results),
                  success_per_second=round(len(times) / elapsed, 2))
    for p in (50, 95, 99):
        report[f"p{p}_ms"] = round(times[ceil(p / 100 * len(times)) - 1], 1) if times else None
    print(json.dumps(report, indent=2))
    if report_path:
        report_path.parent.mkdir(exist_ok=True, parents=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    check(times and len(times) == len(results), "Load check failed")
    if max_p95_ms is not None:
        check(report["p95_ms"] <= max_p95_ms, "Exceeded the configured latency budget")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "offline", "load"])
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--seconds", type=int, default=15)
    parser.add_argument("--clients", type=int, default=2)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--max-p95-ms", type=float)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 300 or not 1 <= args.clients <= 12:
        parser.error("Use 1–300 seconds and 1–12 clients")
    if args.mode == "load":
        load(args.port, args.seconds, args.clients, args.report, args.max_p95_ms)
    else:
        smoke(args.port, args.mode == "offline")
