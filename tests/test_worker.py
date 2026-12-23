"""Exercise the real worker contract in memory, including upstream failures."""
from contextlib import AsyncExitStack
import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx

from src.api import app
from src.worker import app as worker

HAND = {
    "hero": "p6", "cards": "Ah8h", "seed": 123, "trials": 256, "reply": "call",
    "actions": ["p3 f", "p4 cbr 225", "p5 f", "p6 cc", "p1 f", "p2 cc",
                "d db KhTh6c", "p2 cc", "p4 cbr 362"],
}
RIVER = {
    "hero": "p4", "cards": "Ah4h",
    "actions": ["p3 f", "p4 cbr 210", "p5 f", "p6 f", "p1 cc", "p2 f",
                "d db 7d5h9d", "p1 cc", "p4 cc", "d db 7c", "p1 cc", "p4 cc",
                "d db Qh", "p1 cbr 230"],
}


class WorkerTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stack = AsyncExitStack()
        self.addAsyncCleanup(self.stack.aclose)
        self.stack.enter_context(patch.dict("os.environ", {
            "SIMULATION_URL": "http://worker:8000", "DATABASE_URL": "", "REQUIRE_DATABASE": "0",
        }))
        for application in (worker, app):
            await self.stack.enter_async_context(application.router.lifespan_context(application))
        self.client = await self.client_for(httpx.ASGITransport(app=app))
        self.upstream = await self.client_for(httpx.ASGITransport(app=worker))

    async def client_for(self, transport):
        return await self.stack.enter_async_context(
            httpx.AsyncClient(transport=transport, base_url="http://worker:8000")
        )

    async def test_parity_and_public_errors(self):
        self.assertEqual(str(app.state.worker.base_url), "http://worker:8000")
        self.assertEqual((await self.client.get("/health")).json()["simulation"], "worker")
        self.assertEqual((await self.upstream.get("/health")).json()["role"], "simulation")
        self.assertEqual((await self.upstream.get("/v1/hands")).status_code, 404)
        for hand in (HAND, RIVER, dict(HAND, actions=[]), dict(HAND, actions=["p4 f"])):
            with patch.object(app.state, "worker", None):
                local = await self.client.post("/v1/analyze", json=hand)
            with patch.object(app.state, "worker", self.upstream), patch.object(
                app.state.service, "analyze", side_effect=AssertionError("ran on API")
            ):
                remote = await self.client.post("/v1/analyze", json=hand)
            self.assertEqual(local.status_code, 200 if hand in (HAND, RIVER) else 422)
            self.assertEqual(remote.status_code, local.status_code)
            self.assertEqual(remote.json(), local.json())
        for client in (self.client, self.upstream):
            rejected = await client.post("/v1/analyze", json=dict(HAND, actions=["d dh p2 KcKd"]))
            self.assertEqual(rejected.status_code, 422)
            self.assertNotIn("KcKd", rejected.text)

    async def test_unavailable_worker_does_not_break_replay(self):
        for error, code in [
            (httpx.ConnectError("offline"), 503), (httpx.ReadTimeout("slow"), 504),
            (httpx.Response(500, text="private"), 502), (httpx.Response(200, text="private"), 502),
            (httpx.Response(422, text="private"), 502), (httpx.Response(503), 503),
        ]:
            def handle(request):
                if isinstance(error, Exception):
                    raise error
                return error

            upstream = await self.client_for(httpx.MockTransport(handle))
            with patch.object(app.state, "worker", upstream):
                r = await self.client.post("/v1/analyze", json=HAND)
                self.assertEqual(r.status_code, code)
                self.assertNotIn("private", r.text)
                r = await self.client.post("/v1/state", json=dict(hero="p6", cards="Ah8h", actions=[]))
                self.assertEqual(r.status_code, 200)

    async def test_metrics_and_logs_do_not_expose_hands(self):
        for client in (self.client, self.upstream):
            with patch.dict("os.environ", {"RIVERLENS_LOG_REQUESTS": "1"}), self.assertLogs(
                "riverlens.requests", level="INFO"
            ) as logs:
                sent = await client.post("/v1/analyze?private=KcKd", json=dict(HAND, cards="KcKdX"))
                self.assertEqual(sent.status_code, 422)
            metrics = (await client.get("/metrics")).text
            record = json.loads(logs.records[-1].getMessage())
            self.assertEqual(record["request_id"], sent.headers["x-request-id"])
            self.assertEqual(record["route"], "/v1/analyze")
            self.assertNotIn("KcKd", metrics + str(logs.output))
            self.assertIn('status="422"', metrics)
            self.assertIn("riverlens_request_seconds_bucket", metrics)
            self.assertIn((await client.get("/health")).json()["bundle_id"], metrics)
