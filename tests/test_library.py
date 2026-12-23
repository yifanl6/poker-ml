"""Library and dashboard contract tests independent of the hand dataset."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import patch
from importlib.util import find_spec

import httpx
from src.api import app
from src.serve import local_db


class LibraryTests(IsolatedAsyncioTestCase):
    async def test_no_database(self):
        with patch.dict("os.environ", {"DATABASE_URL": ""}):
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://localhost"
            ) as client:
                self.assertEqual((await client.get("/v1/hands")).status_code, 503)
                self.assertEqual((await client.get("/health")).json()["library"], "disabled")
                result = (await client.get("/v1/research")).json()
                self.assertEqual({r["families"] for r in result["scores"]}, {57})
                self.assertEqual({r["cohort"] for r in result["scores"]}, {"development_oof"})
                self.assertEqual(
                    {r["target"] for r in result["calibration"]}, {"target_bet", "target_ahead"}
                )

    @skipUnless(
        find_spec("pgserver"), "Install requirements-local.txt to run a temporary PostgreSQL cluster"
    )
    async def test_round_trip(self):
        with TemporaryDirectory() as folder, local_db(Path(folder) / "test") as dsn, patch.dict(
            "os.environ", {"DATABASE_URL": dsn}
        ):
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://localhost"
            ) as client:
                hand = dict(hero="p2", cards="AsAd", actions=["p3 f", "p4 cbr 200"])
                data = dict(hand=hand, cursor=1, title="Hero's hand")
                for invalid in [
                    dict(data, cursor=4),
                    dict(data, hand=dict(hand, actions=["p2 cc"])),
                    dict(data, hand=dict(hand, actions=["d dh p3 QhQs"])),
                ]:
                    self.assertEqual((await client.post("/v1/hands", json=invalid)).status_code, 422)
                self.assertEqual((await client.get("/v1/hands")).json(), [])
                r = await client.post("/v1/hands", json=data)
                self.assertEqual(r.status_code, 201)
                saved = r.json()
                self.assertEqual(saved["hand"], hand)
                self.assertEqual(saved["cursor"], 1)
                self.assertEqual((await client.get("/v1/hands")).json(), [saved])
                for status in (204, 404):
                    self.assertEqual(
                        (await client.delete("/v1/hands/" + saved["id"])).status_code, status
                    )
