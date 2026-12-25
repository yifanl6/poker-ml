"""Keep accelerated Play decisions identical to the full hand state machine."""
from random import Random
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import patch
import json

from fastapi import FastAPI
import httpx

from src import play_api, simulation_api
from src.bots import STYLES
from src.play import Hand
from src.profiles import Profile
from src.replay import SEATS
from src.rollouts import Betting, branch, finish
from src.simulation import live_moves, live_stages


@skipUnless(Betting, "Build with python ops/build_betting.py build_ext --inplace")
class NativeTests(TestCase):
    def test_seeded_paths_match_full_engine(self):
        rng = Random(20261225)
        checked = 0
        streets = set()
        for n in range(100):
            stacks = [rng.choice([1, 4, 10, 13, 37, 201, 550, 10**9]) for _ in SEATS]
            profiles = {s: Profile(hands=15, raised=7, actions=10, aggressive=2,
                                   folded=6, faced=8, momentum=rng.uniform(-1, 1)).snapshot()
                        for s in SEATS}
            hand = Hand(stacks, 5, 10, n % 6, button=rng.randrange(6), rng=rng, profiles=profiles,
                        personalities={s: rng.choice(STYLES) for s in SEATS})
            while not hand.result:
                if hand.actor is None:
                    hand.advance()
                    continue
                # Test every actor's legal moves, including side pots, reopens and all-ins.
                hand.hero = hand.actor
                hand.personalities[SEATS[hand.hero]] = "balanced"
                frame = hand.view()
                moves = [move for move in live_moves(frame) if move[0] != "fold"]
                if frame["min_to"]:
                    moves.extend((frame["legal_actions"][-1], v) for v in (frame["min_to"], frame["max_to"]))
                future = rng.sample(hand.deck, 5 - len(hand.board))
                seed = rng.getrandbits(64)
                actual = Betting(hand).run(hand.holes, future, hand.personalities, seed, moves)
                for move, result in zip(moves, actual, strict=True):
                    expected = finish(branch(hand, seed), move, future)
                    self.assertEqual(result, expected, (n, frame, move))
                    checked += 1
                streets.add(len(hand.board))
                hand.act(*hand.bot_decision())
        self.assertEqual(streets, {0, 3, 4, 5})
        self.assertGreater(checked, 1000)


class ProgressiveTests(IsolatedAsyncioTestCase):
    async def test_equity_first_then_cached_values_and_revision_change(self):
        app = FastAPI()
        app.include_router(play_api.router)
        app.include_router(simulation_api.router)
        app.state.games = play_api.Tables()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            data = (await client.post("/v1/play", json={"seat": "p3", "cards": "AsAd"})).json()
            path = "/v1/play/" + data["id"]
            game = app.state.games.get(data["id"])
            with patch("src.simulation.continuations", side_effect=AssertionError("EV started early")):
                first = next(live_stages(game.hands[-1], game.public_lineup()["bot_personalities"]))
            response = await client.get(path + "/insights?revision=0&progressive=true")
            self.assertEqual(response.headers["content-type"], "application/x-ndjson")
            equity, complete = [json.loads(line) for line in response.text.splitlines()]
            self.assertEqual(dict(first, revision=0), equity)
            self.assertEqual(complete["paths"], 384)
            self.assertEqual(equity["deals"], 2048)
            self.assertNotIn("values", equity)
            self.assertEqual({k: complete[k] for k in equity}, equity)
            with patch("src.simulation.continuations", side_effect=AssertionError("cache miss")):
                repeat = await client.get(path + "/insights?revision=0")
                self.assertEqual(repeat.json(), complete)
            game.step(play_api.Move(action="call", revision=0))
            self.assertIsNone(game.insights_cache)
            stale = await client.get(path + "/insights?revision=0&progressive=true")
            self.assertEqual(stale.status_code, 409)
