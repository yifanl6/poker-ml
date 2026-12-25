"""HTTP integration tests use the packaged models and public inputs only."""

from contextlib import AsyncExitStack
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx

from src.api import app

RIVER = [
    "p3 f",
    "p4 cbr 210",
    "p5 f",
    "p6 f",
    "p1 cc",
    "p2 f",
    "d db 7d5h9d",
    "p1 cc",
    "p4 cc",
    "d db 7c",
    "p1 cc",
    "p4 cc",
    "d db Qh",
]
BET = [*RIVER, "p1 cbr 230"]
FLOP = ["p3 f", "p4 cbr 225", "p5 f", "p6 f", "p1 cc", "p2 cc", "d db 3d6h9d"]


class APITests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        stack = AsyncExitStack()
        self.addAsyncCleanup(stack.aclose)
        # Neither startup nor inference may silently depend on the training dataset.
        stack.enter_context(patch("pandas.read_csv", side_effect=AssertionError("training data access")))
        await stack.enter_async_context(app.router.lifespan_context(app))
        self.client = await stack.enter_async_context(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")
        )

    async def post(self, actions, path="state", hero="p4", cards="Ah4h", **options):
        response = await self.client.post(
            "/v1/" + path, json=dict(hero=hero, cards=cards, actions=actions, **options)
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
        return response.json()

    async def test_ready_and_schema(self):
        health = (await self.client.get("/health")).json()
        self.assertEqual(health["gru_models"], {"target_bet": 3, "target_ahead": 3})
        api = (await self.client.get("/openapi.json")).json()
        self.assertTrue({"/v1/state", "/v1/analyze", "/v1/predict"}.issubset(api["paths"]))
        self.assertTrue(
            all(not model.training for v in app.state.service.gru.models.values() for model in v)
        )

    async def test_sandbox_splits_and_dead_cards(self):
        spot = dict(hero=["Ah", "8h"], board=["Kh", "Th", "6c", "2d"],
                    opponents=[["Ks", "Kd"]])
        async def calculate(**changes):
            response = await self.client.post("/v1/sandbox", json={**spot, **changes})
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            self.assertAlmostEqual(sum(p["equity"] for p in result["players"]), 1)
            for p in result["players"]:
                self.assertAlmostEqual(p["win"] + p["tie"] + p["loss"], 1)
            return result

        turn = await calculate()
        self.assertEqual((turn["method"], turn["deals"]), ("exact", 44))
        # The 2h and 6h complete a flush but also give the set a full house.
        self.assertAlmostEqual(turn["players"][0]["win"], 7 / 44)
        self.assertEqual((await calculate(board=spot["board"][:3]))["deals"], 990)
        self.assertEqual((await calculate(opponents=[None]))["deals"], 45540)
        river = await calculate(board=spot["board"] + ["Jh"], opponents=[None])
        self.assertEqual(river["deals"], 990)
        split = await calculate(board=["As", "Ks", "Qs", "Js", "Ts"],
                                opponents=[["2h", "3h"], ["4d", "5d"]])
        self.assertEqual(split["deals"], 1)
        for row in split["players"]:
            self.assertEqual(row["tie"], 1)
            self.assertEqual(row["equity"], 1 / 3)
        mixed = dict(board=[], opponents=[["Ks", "Kd"], None, None, None, None])
        sampled = await calculate(**mixed)
        self.assertEqual((sampled["method"], sampled["deals"]), ("sampled", 10000))
        self.assertEqual(sampled, await calculate(**mixed))

    async def test_sandbox_rejects_impossible_scenarios(self):
        for invalid in (dict(board=["Ks"]), dict(hero=["Ah", "Ah"]), dict(board=["Kc", "7x", "Tc"]),
                        dict(opponents=[]), dict(opponents=[None] * 6), dict(opponents=[["Ah", "7d"]]),
                        dict(opponents=[["5c", "Td"], ["Td", "5h"]]), dict(opponents=[["As"]])):
            payload = {"hero": ["Ah", "8h"], "opponents": [None], **invalid}
            response = await self.client.post("/v1/sandbox", json=payload)
            self.assertEqual(response.status_code, 422, invalid)

    async def test_sandbox_side_pots_and_refunds(self):
        spot = dict(hero=["Ah", "Ac"], board=["2h", "4c", "6s", "8d", "Th"],
                    opponents=[["Ks", "Kd"], ["Qs", "Qc"], ["Ts", "Td"]], pot=400,
                    seats=[dict(stack=100, bet=20), dict(stack=500, bet=300),
                           dict(stack=250, bet=0), dict(stack=500, bet=50, folded=True)])
        result = (await self.client.post("/v1/sandbox", json=spot)).raise_for_status().json()
        self.assertEqual(result["betting"], dict(
            current=770, calls=[80, 0, 250, 0], refunds=[0, 50, 0, 0], final=1050,
            pots=[dict(amount=750, eligible=[0, 1, 2]), dict(amount=300, eligible=[1, 2])]))
        self.assertEqual([p["payout"] for p in result["players"]], [750, 300, 0, 0])
        self.assertEqual(result["players"][0]["eligible"], 750)
        self.assertAlmostEqual(sum(p["pot_share"] for p in result["players"]), 1)
        # Folded cards still block deals, but unknown folded cards need no sampling.
        spot["opponents"] = [None, None, ["Ts", "Td"]]
        spot["seats"][2]["folded"] = True
        result = (await self.client.post("/v1/sandbox", json=spot)).raise_for_status().json()
        self.assertEqual(result["deals"], 903)
        self.assertEqual(result["players"][2]["equity"], 0)
        spot["seats"][0]["folded"] = True
        result = (await self.client.post("/v1/sandbox", json=spot)).raise_for_status().json()
        self.assertEqual(result["deals"], 1)
        self.assertEqual(result["players"][1]["equity"], 1)
        self.assertEqual(result["players"][1]["payout"] + result["betting"]["refunds"][1], 770)

    async def test_sandbox_rejects_invalid_seats(self):
        valid = dict(stack=100, bet=40)
        for seats in ([valid], [valid] * 3, [valid, dict(stack=10, bet=11)],
                      [valid, dict(stack=20, bet=-1)], [dict(**valid, folded=True)] * 2):
            response = await self.client.post("/v1/sandbox", json=dict(
                hero=["Ah", "Ad"], opponents=[None], seats=seats))
            self.assertEqual(response.status_code, 422)

    async def test_blinds_streets_and_conservation(self):
        initial = await self.post([])
        self.assertEqual(
            [p["position"] for p in initial["players"]], ["SB", "BB", "UTG", "HJ", "CO", "BTN"]
        )
        self.assertEqual((initial["pot"], initial["to_call"], initial["actor"]), (150, 100, "p3"))
        self.assertEqual([p["stack"] for p in initial["players"][:2]], [9950, 9900])
        self.assertEqual(initial["min_to"], 200)
        for cutoff in range(1, len(BET) + 1):
            s = await self.post(BET[:cutoff])
            self.assertEqual(s["event_count"], cutoff)
            self.assertEqual(sum(p["stack"] for p in s["players"]) + s["pot"], 60000)
            self.assertEqual(sum(p["hand_commitment"] for p in s["players"]), s["pot"])
            self.assertTrue(s["players"][2]["folded"])
            self.assertFalse(any("cards" in p for p in s["players"]))
            if cutoff == 6:
                self.assertEqual(s["status"], "awaiting_board")
                self.assertIsNone(s["actor"])
            if cutoff == 7:
                self.assertEqual(s["board"], ["7d", "5h", "9d"])
                self.assertTrue(all(p["street_commitment"] == 0 for p in s["players"]))
        self.assertEqual(s["street_aggressor"], "p1")
        self.assertEqual(s["last_raiser"], "p4")
        self.assertAlmostEqual(s["last_wager"]["pot_fraction"], 230 / 520)
        self.assertEqual(s["players"][0]["street_commitment"], 230)
        self.assertEqual(await self.post([]), initial)

    async def test_gru_and_public_probability(self):
        engine = app.state.service.gru
        with patch("src.analysis_service.CompactPredictor", side_effect=AssertionError("unexpected reload")):
            for line, target, p, actor in [
                (RIVER, "target_bet", 0.37768793, "p1"),
                (BET, "target_ahead", 0.19339519, "p4"),
            ]:
                reply = await self.post(line, "predict")
                self.assertIsNone(reply["gru_unavailable"])
                self.assertIs(engine, app.state.service.gru)
                self.assertEqual(reply["gru"]["target"], target)
                self.assertAlmostEqual(reply["gru"]["probability"], p, delta=2e-6)
                self.assertEqual(reply["public_action"]["actor"], actor)
                probs = reply["public_action"]["probabilities"]
                self.assertAlmostEqual(sum(probs.values()), 1)
                self.assertEqual(
                    {a for a, v in probs.items() if v > 0}, set(reply["state"]["legal_actions"])
                )
        again = await self.post(RIVER, "predict", cards="AsAd")
        self.assertEqual(again["public_action"], (await self.post(RIVER, "predict"))["public_action"])

    async def test_unavailable_and_complete(self):
        for line in [[], FLOP, BET + ["p4 cbr 600"]]:
            r = await self.post(line, "predict")
            self.assertIsNone(r["gru"])
            self.assertTrue(r["gru_unavailable"])
            self.assertIsNotNone(r["public_action"])
        for action, status in [("p4 cc", "showdown"), ("p4 f", "uncontested")]:
            r = await self.post(BET + [action], "predict")
            self.assertEqual(r["state"]["status"], status)
            self.assertEqual(r["state"]["legal_actions"], [])
            self.assertIsNone(r["public_action"])
            self.assertIsNone(r["gru"])

    async def test_all_in_runout(self):
        prefix = FLOP + ["p1 cbr 9775"]
        s = await self.post(prefix)
        self.assertEqual(s["legal_actions"], ["fold", "call"])
        self.assertTrue(s["players"][0]["all_in"])
        self.assertIsNone(s["min_to"])
        s = await self.post(prefix + ["p2 f", "p4 cc", "d db 5c", "d db 6d"])
        self.assertEqual(s["status"], "showdown")
        self.assertEqual(s["pot"], 20225)

    async def test_exact_value_and_sampled_value(self):
        result = await self.post(BET, "analyze")
        eq = result["equity"]
        self.assertEqual((eq["method"], eq["deals"], eq["seed"]), ("exact", 990, None))
        self.assertGreaterEqual(eq["showdown_share"], eq["current_ahead"])
        self.assertEqual(eq["showdown_mc_se"], 0.0)
        by_action = {v["move"]: v for v in result["values"]}
        self.assertIsNone(by_action["fold"]["to"])
        self.assertEqual(by_action["fold"]["ev_bb"], 0.0)
        self.assertAlmostEqual(by_action["call"]["ev_bb"], (980 * eq["showdown_share"] - 230) / 100)
        self.assertTrue(by_action[result["best_eligible_move"]]["eligible"])
        args = dict(
            actions=FLOP + ["p1 cbr 170"], path="analyze", hero="p2", cards="2hKc", trials=256, seed=7
        )
        sampled = await self.post(**args)
        self.assertEqual(sampled, await self.post(**args))
        self.assertIsNone(sampled["gru"])
        self.assertEqual(sampled["equity"]["method"], "monte_carlo")
        self.assertEqual(set(sampled["equity"]["top_range_classes"]), {"p1", "p4"})
        self.assertTrue(all(not v["eligible"] for v in sampled["values"] if v["action"] == "raise"))

    async def test_reject_hidden_malformed_or_impossible_input(self):
        for update in [
            {"actions": ["d dh p1 KcKd"]},
            {"actions": ["p1 sm KcKd"]},
            {"opponent_cards": "KcKd"},
            {"actions": ["p4 f"]},
            {"actions": ["p3 cbr 120"]},
            {"actions": ["p3 cbr 10001"]},
            {"actions": ["d db AcKc2s"]},
            {"actions": RIVER + ["p1 f"]},
            {"hero": "p8"},
            {"cards": "AhAh"},
            {"actions": RIVER, "cards": "QhKs"},
            {"actions": RIVER[:6] + ["d db AhAh7h"]},
            {"actions": RIVER[:6] + ["d db 5d"]},
            {"actions": BET + ["p4 f", "d db 5d"]},
        ]:
            with self.subTest(update=update):
                r = await self.client.post("/v1/predict", json={"hero": "p4", "cards": "Ah4h", **update})
                self.assertEqual(r.status_code, 422, r.text)
                self.assertNotIn("KcKd", r.text)
        for more in [dict(actions=RIVER), dict(actions=[]), dict(actions=BET, trials=900000)]:
            r = await self.client.post("/v1/analyze", json=dict(hero="p4", cards="Ah4h", **more))
            self.assertEqual(r.status_code, 422)
