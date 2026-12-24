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

                for target, guide in result["guide"].items():
                    scores = guide["scores"]
                    self.assertEqual(sum(m.startswith("XGB") for m in scores), 16)
                    self.assertEqual(sum(m.startswith("LR_") for m in scores), 4)
                    for row in result["scores"]:
                        if row["target"] == target:
                            for metric in ("auc", "log_loss", "brier"):
                                self.assertAlmostEqual(row[metric], scores[row["model"]][metric], places=6)
                    self.assertEqual([f["fold"] for f in guide["folds"]], [1, 2, 3, 4, 5])
                    for fold in guide["folds"]:
                        self.assertIn(fold["selected"], fold["losses"])
                        self.assertEqual(len(fold["train"]), len(fold["validation"]))
                        self.assertEqual(fold["validation"][fold["best"]-1], min(fold["validation"]))
                    self.assertAlmostEqual(guide["tuning"]["gain"],
                        scores["GRU"]["log_loss"] - scores["tuned"]["log_loss"])
                    self.assertAlmostEqual(guide["order"]["gain"],
                        scores["shuffled"]["log_loss"] - scores["GRU"]["log_loss"])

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

    @skipUnless(find_spec("pgserver"), "Requires temporary PostgreSQL")
    async def test_saved_review_survives_expired_live_table(self):
        with TemporaryDirectory() as folder, local_db(Path(folder) / "test") as dsn, patch.dict(
            "os.environ", {"DATABASE_URL": dsn}
        ):
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://localhost"
            ) as client:
                game = (await client.post("/v1/play", json=dict(seat="p3", name="Review test"))).json()
                path = "/v1/play/" + game["id"]
                await client.post(path + "/step", json=dict(action="call", revision=0))
                end = await client.post(path + "/step", json=dict(action="end", revision=1))
                params = dict(hand_number=1, cursor=0, trials=256, seed=33)
                expected = await client.post(path + "/simulate", json=params)
                self.assertEqual(expected.status_code, 200)
                saved = (await client.post(path + "/save")).json()
                self.assertEqual((await client.post(path + "/save")).json(), saved)
                app.state.games.games.clear()
                item, = (await client.get("/v1/reviews")).json()
                self.assertEqual(item["player"], "Review test")
                self.assertEqual(item["count"], 1)
                key = "/v1/reviews/" + item["id"]
                recording = await client.get(key)
                self.assertNotIn(game["id"], recording.text)
                self.assertEqual(recording.json(), end.json()["review"])
                actual = await client.post(key + "/simulate", json=params)
                self.assertEqual(actual.json(), expected.json())
                self.assertEqual((await client.get("/v1/hands")).json(), [])
                self.assertEqual((await client.delete(key)).status_code, 204)
                self.assertEqual((await client.get(key)).status_code, 404)
