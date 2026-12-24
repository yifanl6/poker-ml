"""Synthetic Play decisions, including independently known chip outcomes."""

from copy import deepcopy
from random import Random
from unittest import IsolatedAsyncioTestCase, TestCase

import httpx
from fastapi import FastAPI
import numpy as np

from src import play_api, simulation_api
from src.play import Hand, payouts
from src.simulation import Settings, _hero_award, simulate_decision
from src.strength import hand_strength, showdown_equity

RIVER = ["2c", "3d", "4h", "8s", "9c"]


def table(stacks, hero=2):
    """Raise to 20 from UTG, three folds, both blinds call, then check through."""
    hand = Hand(stacks + [200] * 3, 5, 10, hero, "AsAh")
    hand.act("raise", 20)
    for _ in range(3):
        hand.act("fold")
    hand.act("call")
    hand.act("call")
    for n in (3, 4, 5):
        hand.advance()
        hand.board = RIVER[:n]
        if n < 5:
            for _ in range(3):
                hand.act("check")
    return hand


def heads_up():
    hand = Hand([100] * 6, 5, 10, 0, "AsAh")
    for _ in range(4):
        hand.act("fold")
    hand.act("call")
    hand.act("check")
    for n in (3, 4, 5):
        hand.advance()
        hand.board = RIVER[:n]
        if n < 5:
            hand.act("check")
            hand.act("check")
    return hand


def value(result, action, to=None):
    return next(v for v in result["values"] if v["action"] == action and v["to"] == to)


class SimulationTests(TestCase):
    def test_exact_heads_up(self):
        h = heads_up()
        for n, count in ((5, 990), (4, 45540)):
            h.board = RIVER[:n]
            r = simulate_decision(h.view())
            self.assertEqual((r["method"], r["deals"]), ("exact", count))
            self.assertEqual(r["equity_mc_se"], 0)
            self.assertAlmostEqual(r["equity"], showdown_equity("AsAh", h.board))
            self.assertAlmostEqual(r["current_ahead"], hand_strength("AsAh", h.board)["p_ahead"])
            self.assertAlmostEqual(r["win"] + r["tie"] + r["loss"], 1)
            self.assertAlmostEqual(value(r, "check")["ev_chips"], r["equity"] * 20)

    def test_weighted_blockers_and_joint_collisions(self):
        h = table([200] * 3, hero=0)
        ranges = {"p2": {"KcKd": 7, "9d9h": 3, "AsQd": 500}, "p3": {"KcQc": 6, "8d7d": 4}}
        r = simulate_decision(h.view(), Settings(ranges=ranges))
        self.assertEqual(r["deals"], 3)
        self.assertAlmostEqual(r["equity"], 28 / 58)
        self.assertAlmostEqual(value(r, "check")["ev_chips"], 60 * 28 / 58)

    def test_hero_loses_main_but_wins_side(self):
        h = table([100, 40, 120])
        h.act("bet", 80)
        h.act("call")
        r = simulate_decision(h.view(), Settings(ranges={"p1": {"KcKd": 1}, "p2": {"9d9h": 1}}))
        self.assertEqual(r["loss"], 1)
        self.assertEqual(r["eligible_pot_after_call"], 240)
        self.assertEqual(r["pot_odds"], 80 / 240)
        self.assertEqual(value(r, "call")["ev_chips"], 120 - 80)
        self.assertEqual(value(r, "call")["ev_bb"], 4)
        self.assertEqual(len(r["values"]), 2)

    def test_short_call_excludes_unreachable_side_pot(self):
        h = table([200, 200, 40])
        h.act("bet", 180)
        h.act("call")
        r = simulate_decision(h.view(), Settings(ranges={"p1": {"KcKd": 1}, "p2": {"7h7d": 1}}))
        self.assertEqual(r["eligible_pot_after_call"], 120)
        self.assertEqual(r["pot_odds"], 20 / 120)
        self.assertEqual(value(r, "call")["ev_chips"], 100)

    def test_uncalled_excess_and_all_in_player_cannot_fold(self):
        h = table([200, 40, 120])
        h.act("check")
        h.act("bet", 20)
        r = simulate_decision(
            h.view(), Settings(ranges={"p1": {"KcKd": 1}, "p2": {"9d9h": 1}}, call_probability=0)
        )
        # p1 gives up 20. p2 is all in and wins. Hero gets the uncalled 80 back.
        self.assertEqual(value(r, "raise", 100)["ev_chips"], -20)
        self.assertEqual(value(r, "fold")["ev_chips"], 0)

    def test_fixed_call_frequency_and_custom_sizes(self):
        h = heads_up()
        settings = Settings(ranges={"p2": {"9d9h": 1}}, call_probability=0.25, wager_totals=[28])
        r = simulate_decision(h.view(), settings, played=("bet", 37))
        self.assertAlmostEqual(value(r, "bet", 28)["ev_chips"], 0.75 * 20 - 0.25 * 28)
        chosen = value(r, "bet", 37)
        self.assertTrue(chosen["played"])
        self.assertAlmostEqual(chosen["gap_chips"], 0.25 * (37 - 10))
        self.assertEqual(chosen["gap_mc_se_chips"], 0)

    def test_odd_chips_and_dead_money(self):
        h = heads_up()
        h.board = ["Ac", "Kc", "Qc", "Jc", "Tc"]
        r = simulate_decision(h.view())
        self.assertEqual(r["tie"], 1)
        self.assertEqual(r["equity"], 0.5)
        self.assertAlmostEqual(value(r, "bet", 90)["ev_chips"], 10)
        # Both ways around the button, tied winners with a folded third contributor.
        for button, expected in [(5, 11), (0, 10)]:
            eligible = [0, 1] if button == 5 else [1, 0]
            self.assertEqual(_hero_award(eligible, 21, 0, {1: np.array([0])})[0], expected)
            awards, _ = payouts([10, 10, 1, 0, 0, 0], {0, 1}, {0: 2, 1: 2}, button)
            self.assertEqual(awards[0], expected)

    def test_seeded_multiway_and_illegal_inputs(self):
        h = Hand([150] * 6, 2, 7, 2, "AsAh", rng=Random(123))
        before = deepcopy(h.view())
        r = simulate_decision(before, Settings(trials=512, seed=8))
        self.assertEqual(r["method"], "monte_carlo")
        self.assertIsNone(r["current_ahead"])
        self.assertEqual(r["opponents"], 5)
        self.assertEqual(r, simulate_decision(before, Settings(trials=512, seed=8)))
        self.assertEqual(h.view(), before)
        self.assertGreater(r["equity_mc_se"], 0)
        for options in [
            dict(wager_totals=[8]),
            dict(ranges={"p3": {"KcKd": 1}}),
            dict(ranges={"p1": {"AhKd": 1}}),
            dict(ranges={"p1": {"KdKc": 1, "KcKd": 2}}),
        ]:
            with self.assertRaises(ValueError):
                simulate_decision(before, Settings(**options))


class SimulationAPITests(IsolatedAsyncioTestCase):
    async def test_only_ended_decisions_no_future_events(self):
        app = FastAPI()
        app.include_router(play_api.router)
        app.include_router(simulation_api.router)
        app.state.games = play_api.Tables()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            game = (await client.post("/v1/play", json={"seat": "p3", "cards": "AsAd"})).json()
            path = "/v1/play/" + game["id"]

            async def run(**kw):
                return await client.post(path + "/simulate", json={"hand_number": 1, "cursor": 0, **kw})

            self.assertEqual((await run()).status_code, 409)
            for i, move in enumerate(
                [{"action": "raise", "to": 357}, {"action": "advance"}, {"action": "end"}]
            ):
                await client.post(path + "/step", json={"revision": i, **move})
            first = await run()
            self.assertEqual(first.status_code, 200, first.text)
            self.assertTrue(value(first.json(), "raise", 357)["played"])
            for invalid in [
                dict(cursor=1),
                dict(cursor=2),
                dict(hand_number=2),
                dict(call_probability=1.1),
                dict(trials=20001),
                dict(deck=[]),
            ]:
                self.assertEqual((await run(**invalid)).status_code, 422)
            hand = app.state.games.get(game["id"]).hands[0]
            hand["frames"][1:] = []
            hand["events"][3:] = []
            self.assertEqual((await run()).json(), first.json())

    async def test_visible_forecasts_use_style_hidden_forecasts_cannot(self):
        app = FastAPI()
        app.include_router(play_api.router)
        app.include_router(simulation_api.router)
        app.state.games = play_api.Tables()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            async def forecast(mode, style):
                setup = dict(seat="p3", cards="AsAd", table_mode=mode)
                if mode == "custom":
                    setup["bot_personalities"] = [style] * 5
                initial = (await client.post("/v1/play", json=setup)).json()
                game = app.state.games.get(initial["id"])
                if mode == "hidden":
                    game.personalities.update(dict.fromkeys(game.personalities, style))
                r = await client.get(f"/v1/play/{game.id}/insights?revision=0")
                self.assertEqual(r.status_code, 200)
                return r.json()["values"][-1]["reply"]

            tight = await forecast("custom", "tight_passive")
            wild = await forecast("custom", "maniac")
            self.assertGreater(tight["fold"], wild["fold"])
            self.assertLess(tight["raise_to"], wild["raise_to"])
            self.assertEqual(await forecast("hidden", "tight_passive"),
                             await forecast("hidden", "maniac"))

    async def test_live_insights_only_for_current_public_turn(self):
        app = FastAPI()
        app.include_router(play_api.router)
        app.include_router(simulation_api.router)
        app.state.games = play_api.Tables()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            initial = (await client.post("/v1/play", json={"seat": "p3", "cards": "AsAd"})).json()
            path = "/v1/play/" + initial["id"]
            game = app.state.games.get(initial["id"])

            async def report(revision):
                return await client.get(path + "/insights", params={"revision": revision})

            first = (await report(0)).json()
            self.assertEqual(game.view(), initial)
            self.assertEqual(first["pot_ratio"], 1.5)
            self.assertEqual(first["deals"], 2048)
            self.assertIsNone(first["current_ahead"])
            self.assertEqual([v["to"] for v in first["values"]], [None, None, 225, 288])
            for row in first["values"][2:]:
                r = row["reply"]
                self.assertEqual(r["seat"], "p4")
                self.assertAlmostEqual(r["call"] + r["raise_to"] + r["fold"], 1)
                self.assertTrue(all(0 <= r[k] <= 1 for k in ("call", "raise_to", "fold")))

            game.hand.deck.reverse()
            game.hand.holes[0], game.hand.holes[1] = game.hand.holes[1], game.hand.holes[0]
            self.assertEqual((await report(0)).json(), first)
            for i, action in enumerate(("pause", "resume", "call", "end")):
                game.step(play_api.Move(action=action, revision=i))
                self.assertEqual((await report(i)).status_code, 409)
                self.assertEqual((await report(i + 1)).status_code, 200 if action == "resume" else 409)

    async def test_live_short_all_in_cannot_be_reraised_heads_up(self):
        game = play_api.Game(play_api.Setup(seat="p1", chips=275, bot_stacks=[1000] * 5))
        for action in ["fold"] * 4 + ["call", "check", "advance"]:
            if action == "advance":
                game.hand.advance()
            else:
                game.hand.act(action)
            game.record_action()
        hand = game.hands[-1]
        report = simulation_api.live_analysis(hand, game.hand.increment, game.hand.acted_at)
        self.assertTrue(0 <= report["current_ahead"] <= 1)
        self.assertTrue(0 <= report["equity"] <= 1)
        self.assertEqual(report["values"][1]["action"], "check")
        self.assertEqual(report["values"][-1]["reply"]["seat"], "p2")
        self.assertGreater(report["values"][-1]["reply"]["raise_to"], 0)
        game.hand.act("check")
        game.record_action()
        game.hand.act("bet", 100)
        game.record_action()
        report = simulation_api.live_analysis(hand, game.hand.increment, game.hand.acted_at)
        self.assertEqual(len(report["values"]), 3)
        self.assertEqual(report["values"][-1]["to"], 175)
        self.assertEqual(report["values"][-1]["reply"]["raise_to"], 0)
