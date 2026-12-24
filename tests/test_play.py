"""Synthetic practice hands only. No research recordings are accessed."""
from random import Random
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

import httpx
from fastapi import FastAPI

from src.bots import STYLES, choose_action, lineup
from src.play import Hand, payouts
from src.play_api import Game, Move, Setup, Tables, router
from src.replay import SEATS


class PlayTests(TestCase):
    def test_custom_cards_and_all_six_positions(self):
        for seat in range(6):
            h = Hand([400] * 6, 2, 5, seat, "AhKs", button=seat, rng=Random(1))
            s = h.view()
            self.assertEqual(s["hero_cards"], ["Ah", "Ks"])
            self.assertEqual(len(set(h.deck + sum(h.holes, []))), 52)
            self.assertEqual(s["hero"], SEATS[seat])
            self.assertEqual(s["players"][seat]["position"], "BTN")
            self.assertEqual(s["players"][(seat + 1) % 6]["position"], "SB")
            self.assertEqual(s["players"][(seat + 2) % 6]["position"], "BB")
            self.assertEqual((h.actor, h.pot), ((seat + 3) % 6, 7))
            self.assertEqual(h.options()["min_to"], 10)

    def test_big_blind_option_and_check_through(self):
        h = Hand([1000] * 6, 3, 7, 1)
        for i in [2, 3, 4, 5, 0]:
            self.assertEqual(h.actor, i)
            h.act("call")
        self.assertEqual(h.options()["legal_actions"], ["fold", "check", "raise"])
        h.act("check")
        for count in [3, 4, 5]:
            self.assertIsNone(h.actor)
            h.advance()
            self.assertEqual(len(h.board), count)
            self.assertEqual(h.paid, [0] * 6)
            self.assertEqual(h.options()["min_to"], 7)
            for i in range(6):
                self.assertEqual(h.actor, i)
                h.act("check")
        self.assertEqual(h.result["total"], 42)
        self.assertEqual(set(h.result["shown"]), set(SEATS))
        self.assertEqual(sum(h.stacks), 6000)
        self.assertEqual(h.pot, 0)

    def test_fold_when_check_is_free_preflop_and_postflop(self):
        for street in ("preflop", "flop", "turn", "river"):
            with self.subTest(street=street):
                h = Hand([300] * 6, 3, 7, 1)
                for _ in range(4):
                    h.act("fold")
                h.act("call")
                while h.view()["street"] != street:
                    h.act("check")
                    h.advance()
                    h.act("check")
                self.assertEqual(h.actor, h.hero)
                self.assertEqual(h.options()["to_call"], 0)
                self.assertIn("fold", h.options()["legal_actions"])
                h.act("fold")
                self.assertEqual(h.stacks, [307, 293, 300, 300, 300, 300])
                self.assertFalse(h.result["shown"])
                self.assertEqual(h.events[-1]["action"], "fold")

    def test_fold_to_big_blind(self):
        h = Hand([100] * 6, 3, 8, 0)
        for _ in range(5):
            h.act("fold")
        self.assertEqual(h.stacks, [97, 103, 100, 100, 100, 100])
        self.assertEqual(h.result["shown"], {})
        self.assertEqual(h.result["pots"][-1], dict(amount=5, winners=["p2"], refund=True))

    def test_short_raises_and_cumulative_reopening(self):
        for final in (45, 50):
            h = Hand([200, 200, 200, 40, final, 200], 5, 10, 2)
            h.act("raise", 30)
            h.act("raise", 40)
            h.act("raise", final)
            for _ in range(3):
                h.act("call")
            self.assertEqual(h.actor, 2)
            self.assertEqual(h.options()["min_to"], 70 if final == 50 else None)
            if final == 45:
                with self.assertRaises(ValueError):
                    h.act("raise", 65)
                self.assertEqual(h.actor, 2)

    def test_short_big_blind_and_no_dry_side_pot(self):
        h = Hand([30, 2, 15, 20, 40, 8], 5, 10, 0)
        self.assertEqual(h.options()["to_call"], 10)
        for _ in range(4):
            h.act("fold")
        self.assertIsNone(h.actor)
        for _ in range(3):
            h.advance()
        self.assertEqual(h.result["pots"][0]["amount"], 4)
        self.assertEqual(h.result["pots"][1]["amount"], 3)
        self.assertEqual(set(h.result["shown"]), {"p1", "p2"})

    def test_side_pots_refund_and_odd_chip(self):
        awards, pots = payouts([20, 50, 80, 10, 0, 0], {0, 1, 2}, {0: 8, 1: 6, 2: 3}, 5)
        self.assertEqual(awards, [70, 60, 30, 0, 0, 0])
        self.assertEqual([p["refund"] for p in pots], [False, False, True])
        awards, pots = payouts([10, 10, 1, 2, 0, 0], {0, 1}, {0: 5, 1: 5}, 0)
        self.assertEqual(len(pots), 1)
        self.assertEqual(awards[:2], [11, 12])

    def test_random_legal_moves_conserve_chips(self):
        rng = Random(73)
        for _ in range(250):
            h = Hand([rng.randint(1, 90) for _ in range(6)], 4, 9, rng.randrange(6),
                     button=rng.randrange(6), rng=rng)
            while not h.result:
                if h.actor is None:
                    h.advance()
                else:
                    opts = h.options()
                    move = rng.choice(opts["legal_actions"])
                    to = rng.randint(opts["min_to"], opts["max_to"]) if move in ("raise", "bet") else None
                    h.act(move, to)
                self.assertGreaterEqual(min(h.stacks), 0)
                self.assertEqual(sum(h.stacks) + h.pot, sum(h.start))
            self.assertEqual(h.pot, 0)

    def test_bots_do_not_see_hidden_cards(self):
        h = Hand([100] * 6, 1, 2, 5)
        with patch("src.play.bot_move", return_value=("fold", None)) as bot:
            h.advance()
        self.assertEqual(bot.call_args.kwargs["cards"], h.holes[2])
        self.assertEqual(set(bot.call_args.kwargs), {"cards", "board", "opponents", "pot", "rng", "options", "big", "personality", "pending_chips"})
        self.assertFalse(any("cards" in p for p in h.view()["players"]))

    def test_possible_calls_exclude_folds_and_cap_both_short_stacks(self):
        h = Hand([90, 1000, 1000, 1000, 140, 1000], 50, 100, 5)
        h.act("raise", 300)
        h.act("fold")
        # The acting bot can only contest 140. Remaining calls can add 140, 40 and 40.
        with patch("src.play.bot_move", return_value=("call", None)) as bot:
            h.advance()
        self.assertEqual(bot.call_args.kwargs["pending_chips"], 220)
        self.assertEqual(h.pot, 590)
        self.assertEqual(h.stacks[4], 0)

    def test_busted_seats_rebuy_others_carry(self):
        game = Game(Setup(seat="p3", chips=3, small=1, big=3))
        while not game.hand.result:
            if game.hand.actor is None:
                game.hand.advance()
            else:
                game.hand.act("call")
        stacks = game.hand.stacks
        game.step(Move(revision=0, action="next"))
        self.assertEqual(game.hand.start, [s or 3 for s in stacks])
        self.assertEqual((game.hand.button, game.hand.hero, game.number), (0, 2, 2))


class PersonalityTests(TestCase):
    def test_independent_equal_draws_with_replacement(self):
        self.assertEqual(len(set(STYLES)), 6)
        for mode in ("mixed", "hidden"):
            for style in STYLES:
                with patch("src.bots.choice", return_value=style) as draw:
                    self.assertEqual(lineup(mode), (style,) * 5)
                    self.assertEqual(draw.call_count, 5)
                    for args in draw.call_args_list:
                        self.assertEqual(args.args, (STYLES,))

    def test_presets_and_custom_order_follow_bots_across_hands(self):
        for mode, pool in [
            ("beginner", {"calling_station", "tight_passive"}),
            ("aggressive", {"tight_aggressive", "loose_aggressive", "maniac"}),
        ]:
            self.assertLessEqual(set(lineup(mode)), pool)
        for hero in SEATS:
            game = Game(Setup(seat=hero, table_mode="custom", bot_personalities=list(STYLES[:5])))
            expected = dict(zip([s for s in SEATS if s != hero], STYLES[:5]))
            self.assertEqual(game.view()["bot_personalities"], expected)
            for _ in range(5):
                game.hand.act("fold")
            game.step(Move(action="next", revision=0))
            self.assertEqual(game.hand.personalities, expected)
            if game.hand.actor != game.hand.hero:
                actor = SEATS[game.hand.actor]
                with patch("src.play.bot_move", return_value=("fold", None)) as bot:
                    game.step(Move(action="advance", revision=1))
                    self.assertEqual(bot.call_args.kwargs["personality"], expected[actor])
            game.step(Move(action="end", revision=game.revision))
            self.assertEqual(game.review()["bot_personalities"], expected)

    def test_blind_entry_adjustment_only_for_unraised_pots(self):
        opts = dict(to_call=100, high=100, min_to=None)
        rng = Mock()
        rng.uniform.return_value = 0
        args = (.26, 5, 150, opts, rng, "balanced")
        self.assertEqual(choose_action(*args, unraised=True)[0], "call")
        self.assertEqual(choose_action(*args, unraised=False)[0], "fold")

    def test_multiway_call_estimate_only_credits_pending_opponents(self):
        rng = Mock()
        rng.uniform.return_value = 0
        opts = dict(to_call=100, high=100, min_to=None)
        def decide(opponents, pending):
            return choose_action(.27, opponents, 200, opts, rng, "balanced", pending_chips=pending)
        self.assertEqual(decide(3, 200)[0], "call")
        self.assertEqual(decide(3, 0)[0], "fold")
        self.assertEqual(decide(1, 0)[0], "fold")

    def test_styles_change_real_decisions_and_sizes(self):
        # A fixed equity and random draw isolate the policy differences.
        opts = dict(to_call=100, high=100, min_to=200, max_to=1000,
                    legal_actions=["fold", "call", "raise"])

        def act(style, equity, draw):
            rng = Mock()
            rng.uniform.return_value = 0
            rng.random.return_value = draw
            rng.choice.side_effect = lambda values: values[-1]
            return choose_action(equity, 1, 300, opts, rng, style)

        self.assertEqual(act("tight_aggressive", .25, .15)[0], "fold")
        self.assertEqual(act("loose_aggressive", .25, .15), ("raise", 500))
        self.assertEqual(act("tight_passive", .55, .08)[0], "call")
        self.assertEqual(act("tight_aggressive", .55, .08)[0], "raise")
        self.assertEqual(act("calling_station", .125, .30)[0], "call")
        self.assertEqual(act("balanced", .125, .30)[0], "fold")
        self.assertEqual(act("maniac", .25, .30), ("raise", 600))
        self.assertEqual(act("balanced", .25, .30)[0], "call")


class PlayAPITests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app = FastAPI()
        app.include_router(router)
        app.state.games = Tables()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    async def test_hidden_lineup_never_leaves_the_server(self):
        with patch("src.bots.choice", return_value="maniac"):
            game = (await self.client.post("/v1/play", json={"table_mode":"hidden", "seat":"p3"})).json()
        path = "/v1/play/" + game["id"]
        for action in ("pause", "resume", "fold", "end"):
            self.assertEqual(game["table_mode"], "hidden")
            self.assertNotIn("bot_personalities", game)
            self.assertEqual(game, (await self.client.get(path)).json())
            game = (await self.client.post(path + "/step", json=dict(
                action=action, revision=game["revision"]
            ))).json()
        self.assertNotIn("bot_personalities", game["review"])
        self.assertNotIn("maniac", str(game))

    async def test_reject_malformed_lineups(self):
        for body in [
            dict(table_mode="invalid"), dict(table_mode="custom"),
            dict(table_mode="hidden", bot_personalities=["balanced"] * 5),
            dict(table_mode="custom", bot_personalities=["balanced"] * 4),
            dict(table_mode="custom", bot_personalities=["balanced"] * 6),
            dict(table_mode="custom", bot_personalities=["unknown"] * 5),
        ]:
            self.assertEqual((await self.client.post("/v1/play", json=body)).status_code, 422)

    async def test_setup_validation_and_random_defaults(self):
        for body in [dict(name=" "), dict(chips=0), dict(chips=True), dict(chips=2.5),
                     dict(small=100), dict(big=-1), dict(seat="p0"), dict(cards="AsAs"),
                     dict(cards="Jd"), dict(bot_stacks=[10]*4), dict(deck=[])]:
            response = await self.client.post("/v1/play", json=body)
            self.assertEqual(response.status_code, 422, body)
        with patch("src.play_api.randbelow", return_value=4):
            s = (await self.client.post("/v1/play", json={})).json()["state"]
        self.assertEqual(s["hero"], "p5")
        self.assertEqual(len(set(s["hero_cards"])), 2)
        self.assertEqual((await self.client.get("/v1/play/missing")).status_code, 404)

    async def test_turn_ownership_stale_and_resume(self):
        body = dict(name="Alex", seat="p3", chips=500, bot_stacks=[30, 40, 50, 60, 70],
                    small=3, big=8, cards="KdKs")
        game = (await self.client.post("/v1/play", json=body)).json()
        self.assertEqual(len(set(game["names"].values())), 6)
        self.assertEqual([p["stack"] for p in game["state"]["players"]], [27, 32, 500, 50, 60, 70])
        path = "/v1/play/" + game["id"]
        async def act(action, revision=0, **kw):
            return await self.client.post(path + "/step", json=dict(revision=revision, action=action, **kw))

        for invalid in [await act("advance"), await act("check"), await act("next"),
                        await act("raise", to=15), await act("call", to=8)]:
            self.assertEqual(invalid.status_code, 422)
        self.assertEqual((await self.client.get(path)).json(), game)
        first = await act("raise", to=30)
        self.assertEqual(first.json()["state"]["pot"], 41)
        self.assertEqual((await act("raise", to=30)).status_code, 409)
        self.assertEqual((await act("fold", 1)).status_code, 422)
        second = await act("advance", 1)
        self.assertEqual(second.json()["revision"], 2)
        self.assertEqual((await self.client.get(path)).json(), second.json())

    async def test_free_fold_recorded_in_review(self):
        game = (await self.client.post("/v1/play", json={"seat": "p2"})).json()
        path = "/v1/play/" + game["id"] + "/step"
        with patch("src.play.bot_move", return_value=("call", None)):
            for revision in range(5):
                await self.client.post(path, json=dict(action="advance", revision=revision))
        response = await self.client.post(path, json=dict(action="fold", revision=5))
        self.assertEqual(response.status_code, 200)
        state = response.json()["state"]
        self.assertTrue(state["players"][1]["folded"])
        self.assertEqual(state["pot"], 600)
        self.assertEqual(state["players"][1]["stack"], 9900)
        review = (await self.client.post(path, json=dict(action="end", revision=6))).json()["review"]
        self.assertEqual(review["hands"][0]["events"][-1], dict(seat="p2", action="fold", amount=None))

    async def test_pause_resume_end_and_read_only_review(self):
        game = (await self.client.post("/v1/play", json={"seat": "p3", "cards": "AsAd"})).json()
        path = "/v1/play/" + game["id"]

        async def step(action, revision, status=200):
            r = await self.client.post(path + "/step", json=dict(action=action, revision=revision))
            self.assertEqual(r.status_code, status, r.text)
            return r.json()

        self.assertEqual((await self.client.post(path + "/save")).status_code, 409)
        await step("resume", 0, 422)
        paused = await step("pause", 0)
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(paused["state"], game["state"])
        self.assertNotIn("review", paused)
        for action in ("call", "advance", "pause", "next", "fold"):
            await step(action, 1, 422)
        self.assertEqual((await self.client.get(path)).json(), paused)
        await step("end", 0, 409)
        resumed = await step("resume", 1)
        self.assertEqual(resumed["state"], game["state"])
        called = await step("call", 2)
        await step("pause", 3)
        await step("advance", 4, 422)
        ended = await step("end", 4)
        self.assertEqual(ended["status"], "ended")
        self.assertEqual(ended["state"], called["state"])
        self.assertIsNone(ended["state"]["result"])
        hand, = ended["review"]["hands"]
        self.assertEqual(hand["events"], called["state"]["events"])
        self.assertEqual(len(hand["frames"]), 2)
        self.assertEqual(hand["frames"][0]["pot"], 150)
        self.assertEqual(hand["frames"][1]["pot"], 250)
        self.assertEqual(hand["frames"][0]["players"][2]["stack"], 10000)
        for action in ("advance", "end", "next", "resume", "pause", "fold"):
            await step(action, 5, 422)
        self.assertEqual((await self.client.get(path)).json(), ended)
        self.assertEqual((await self.client.post(path + "/save")).status_code, 503)

    async def test_review_multiple_hands_and_showdown_timing(self):
        setup = dict(seat="p3", chips=7, small=3, big=7, cards="AsAd")
        game = (await self.client.post("/v1/play", json=setup)).json()
        path = "/v1/play/" + game["id"] + "/step"
        async def step(action):
            nonlocal game
            response = await self.client.post(path, json=dict(revision=game["revision"], action=action))
            self.assertEqual(response.status_code, 200, response.text)
            game = response.json()

        with patch("src.play.bot_move", return_value=("call", None)):
            await step("call")
            while not game["state"]["result"]:
                await step("advance")
        result = game["state"]["result"]
        await step("pause")
        await step("resume")
        await step("next")
        await step("end")
        first, last = game["review"]["hands"]
        self.assertEqual(len(first["events"]), len(first["frames"]) + 1)
        self.assertEqual([len(f["board"]) for f in first["frames"][-4:]], [0, 3, 4, 5])
        for frame in first["frames"][:-1]:
            self.assertIsNone(frame["result"])
            self.assertNotIn("deck", frame)
            self.assertNotIn("holes", frame)
            self.assertFalse(any("cards" in p for p in frame["players"]))
        self.assertEqual(first["frames"][-1]["result"], result)
        self.assertEqual(first["frames"][-1]["hero_cards"], ["As", "Ad"])
        self.assertEqual(len(last["frames"]), 1)
        self.assertEqual(last["frames"][0]["players"][2]["position"], "BB")
        self.assertEqual(last["events"][0]["seat"], "p2")
        self.assertIsNone(last["frames"][0]["result"])
