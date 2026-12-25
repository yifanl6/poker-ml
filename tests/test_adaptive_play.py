from copy import deepcopy
from random import Random
from unittest import TestCase
from unittest.mock import Mock, patch

from src.bots import STYLES, adjustments, choose_action
from src.play import Hand, bot_move
from src.play_api import Game, Move, Setup
from src.profiles import Profile, before_hand
from src.rollouts import decision_table, finish
from src.simulation import ReviewRequest, simulate_review


def custom(style="balanced"):
    return Game(Setup(seat="p3", cards="AsAd", table_mode="custom", bot_personalities=[style] * 5))


def act(game, action, to=None):
    game.hand.act(action, to)
    game.record_action()


class AdaptivePlayTests(TestCase):
    def test_decision_policy_has_no_runout_or_equity_access(self):
        game = custom()
        act(game, "call")
        hand = game.hand
        state = hand.bot_rng.getstate()
        with patch("src.play.bot_move", wraps=bot_move) as policy, \
                patch("src.strength.showdown_equity", create=True, side_effect=AssertionError), \
                patch("src.simulation.live_analysis", side_effect=AssertionError), \
                patch("src.equity.sample_deals", side_effect=AssertionError), \
                patch.object(hand.bot_rng, "sample", side_effect=AssertionError):
            move = hand.bot_decision()
            inputs = policy.call_args.kwargs
            self.assertEqual(set(inputs), {"cards", "board", "opponents", "pot", "options", "rng",
                                           "big", "personality", "pending_chips", "adjustment"})
            self.assertEqual(inputs["cards"], hand.holes[3])
            self.assertNotIn("equity", inputs["options"])
            hand.holes[0], hand.holes[2] = hand.holes[2], hand.holes[0]
            hand.deck.reverse()
            hand.bot_rng.setstate(state)
            self.assertEqual(hand.bot_decision(), move)

    def test_history_is_prior_only_and_follows_the_player(self):
        game = custom()
        act(game, "raise", 300)
        for _ in range(5):
            act(game, "fold")
        first = deepcopy(game.hands[0]["profiles"])
        self.assertIsNone(first["p3"]["pfr"])
        game.step(Move(action="next", revision=0))
        current = game.view()["profiles"]
        self.assertEqual(current["p3"]["pfr"], 1)
        self.assertEqual(current["p3"]["vpip"], 1)
        self.assertEqual(current["p3"]["last_bb"], 1.5)
        self.assertEqual(current["p2"]["last_bb"], -1)
        self.assertEqual(current["p2"]["vpip"], 0)
        self.assertEqual(current["p2"]["fold_rate"], 1)
        self.assertEqual(current["p3"]["hands"], 1)
        self.assertEqual(game.view()["state"]["players"][2]["position"], "BB")
        self.assertEqual(game.hands[0]["profiles"], first)
        self.assertAlmostEqual(sum(p["net_bb"] for p in current.values()), 0)
        # Rebuild a legacy snapshot without consulting this hand's events.
        old = deepcopy(game.hands)
        del old[1]["profiles"]
        old[1]["events"] = None
        self.assertEqual(before_hand(dict(hands=old), 1), current)
        self.assertEqual(custom().view()["profiles"], first)

    def test_style_and_hero_reads_change_actual_moves_with_identical_draws(self):
        neutral = Profile().snapshot()
        tight = Profile(hands=40, faced=40, folded=39).snapshot()
        loose = Profile(hands=40, raised=38, faced=40, folded=1).snapshot()
        rng = Mock()
        rng.uniform.return_value = 0
        rng.random.return_value = .095
        rng.choice.return_value = .5
        opts = dict(to_call=100, high=100, min_to=200, max_to=2000,
                    legal_actions=["fold", "call", "raise"])
        def move(own, hero, strength):
            return choose_action(strength, 1, 300, opts, rng, "balanced",
                                 adjustment=adjustments("balanced", own, hero, True))[0]
        self.assertEqual(move(neutral, tight, .32), "raise")
        self.assertEqual(move(neutral, loose, .32), "call")
        self.assertEqual(move(neutral, neutral, .22), "fold")
        self.assertEqual(move(neutral, loose, .22), "call")
        win, loss = Profile(momentum=.5).snapshot(), Profile(momentum=-.5).snapshot()
        self.assertEqual(move(win, neutral, .25), "call")
        self.assertEqual(move(loss, neutral, .25), "fold")
        for style in STYLES:
            self.assertNotEqual(adjustments(style, win, neutral, False),
                                adjustments(style, loss, neutral, False))

    def test_reraise_then_later_bet_costs_chips_even_if_hero_folds(self):
        game = custom()
        table = decision_table(game.hands[0], 0, {})
        script = [("raise", 800), *[("fold", None)] * 4, ("call", None),
                  ("check", None), ("bet", 1000), ("fold", None)]
        with patch.object(table, "bot_decision", side_effect=script):
            end, first, raised, later = finish(table, ("raise", 300), ["3h", "6s", "8d", "Jh", "Qh"])
        self.assertEqual(first, ("p4", "raise"))
        self.assertTrue(raised and later)
        self.assertEqual(end, 9200)
        self.assertEqual(table.board, ["3h", "6s", "8d"])
        self.assertEqual(sum(table.stacks), 60000)

    def test_review_uses_known_styles_no_future_or_secret_styles(self):
        game = custom("tight_passive")
        act(game, "raise", 300)
        game.step(Move(action="end", revision=0))
        review = game.review()
        request = ReviewRequest(hand_number=1, cursor=0, trials=256, range_mode="bots")
        def run():
            return simulate_review(review, request)
        def wager(result):
            return next(v for v in result["values"] if v["played"])
        tight = run()
        self.assertEqual(tight["response_mode"], "adaptive")
        self.assertEqual(tight["paths"], 256)
        review["hands"][0]["frames"][1:] = [{"result": {"shown": {"p4": "AcAh"}}}]
        review["hands"][0]["events"].append(dict(action="river", cards=["2s"]))
        self.assertEqual(tight, run())
        review["bot_personalities"]["p4"] = "maniac"
        wild = run()
        self.assertLess(wager(tight)["reply"]["raise_to"], wager(wild)["reply"]["raise_to"])
        self.assertNotEqual(wager(tight)["ev_chips"], wager(wild)["ev_chips"])
        self.assertGreater(wager(wild)["later_bet_rate"], 0)
        review["table_mode"] = "hidden"
        hidden = run()
        review["bot_personalities"]["p4"] = "balanced"
        self.assertEqual(run(), hidden)
        fixed = simulate_review(review, request.model_copy(update={"response_mode": "fixed"}))
        self.assertEqual(fixed["paths"], 0)
        self.assertEqual(fixed["equity"], hidden["equity"])

    def test_randomized_bot_games_settle_across_all_styles(self):
        rng = Random(975)
        for i in range(120):
            hand = Hand([rng.randrange(1, 300) for _ in range(6)], 2, 5, hero=i % 6,
                        button=(i + 1) % 6, rng=rng,
                        personalities={f"p{s+1}": STYLES[(i+s) % 6] for s in range(6)})
            while not hand.result:
                if hand.actor is None:
                    hand.advance()
                else:
                    hand.act(*hand.bot_decision())
            self.assertEqual(sum(hand.start), sum(hand.stacks))
            self.assertGreaterEqual(min(hand.stacks), 0)
