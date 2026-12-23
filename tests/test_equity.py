"""Equity engine tests use synthetic hands and development forecasts only."""

import unittest

import numpy as np
import pandas as pd

from src.equity import (
    RangeSet,
    condition_two,
    exact_equity,
    hero_share,
    sample_deals,
    simulate,
)
from src.equity_report import read_forecasts, audit, paired_errors
from src.equity_study import decisions, estimate, fold_model
from src.ranges import CARDS, HOLDINGS, PAIRS
from src.strength import showdown_equity


def dist(*pairs):
    return pd.DataFrame(pairs, columns=["holding", "probability"])


RIVER = "2c3d4h8s9c"
CONFLICT = {"p1": dist(("KcKd", 0.7), ("9d9h", 0.3)), "p2": dist(("KcQc", 0.6), ("8d7d", 0.4))}
FLAT = pd.DataFrame({"holding": HOLDINGS, "probability": 1.0})


class SimulationTests(unittest.TestCase):
    def test_weighted_collision(self):
        exact = exact_equity("AsAh", RIVER, CONFLICT)
        self.assertEqual(exact["cases"], 3)
        self.assertAlmostEqual(exact["acceptance"], 0.58)
        self.assertAlmostEqual(exact["equity"], 0.28 / 0.58)
        state = RangeSet.prepare("AsAh", RIVER, CONFLICT)
        mass, post = condition_two(state)
        self.assertAlmostEqual(mass, 0.58)
        self.assertAlmostEqual(post.loc["p1", "KcKd"], 0.28 / 0.58)
        self.assertAlmostEqual(post.loc["p2", "KcQc"], 0.18 / 0.58)
        est = simulate("AsAh", RIVER, CONFLICT, trials=30000)
        self.assertLess(abs(est["equity"] - exact["equity"]), 4 * est["mc_se"])
        self.assertAlmostEqual(est["acceptance"], 0.58, delta=0.01)
        self.assertEqual(est, simulate("AsAh", RIVER, dict(reversed(CONFLICT.items())), trials=30000))
        for name, power in [("wider", 0.75), ("narrower", 1.25)]:
            truth = 0.28**power / sum(x**power for x in (0.28, 0.18, 0.12))
            error = (est[name] - est["equity"]) - (truth - exact["equity"])
            self.assertLess(abs(error), 5 * est[name + "_delta_se"])

    def test_split_pots(self):
        self.assertEqual(hero_share(3, [3, 4]), 0)
        self.assertEqual(hero_share(3, [3, 2]), 0.5)
        self.assertEqual(hero_share(3, [3, 3]), 1 / 3)
        for n in (1, 2, 5):
            est = simulate("2s2h", "AcKcQcJcTc", {f"p{i}": FLAT for i in range(n)}, trials=256)
            self.assertEqual(est["tie"], 1)
            self.assertAlmostEqual(est["equity"], 1 / (n + 1))
            self.assertAlmostEqual(est["mc_se"], 0)

    def test_distinct_cards(self):
        for board in ("", "2c3d4h", "2c3d4h8s", RIVER):
            state = RangeSet.prepare("AsAh", board, {str(i): FLAT for i in range(5)})
            draws = sample_deals(state, 500)
            for ids, extra in zip(draws.holdings, draws.runouts, strict=True):
                cards = (
                    list(state.hero + state.board)
                    + [c for p in ids for c in PAIRS[p]]
                    + [CARDS[i] for i in extra]
                )
                self.assertEqual(len(set(cards)), 17)

    def test_uniform_and_weighted_runouts(self):
        for board in ("2c3d4h8s", RIVER):
            result = exact_equity("AsAh", board, {"p1": FLAT})
            self.assertAlmostEqual(result["equity"], showdown_equity("AsAh", board))
        exact = exact_equity("AsAh", "2c3d4h", CONFLICT)
        self.assertEqual(exact["cases"], 3 * 903)
        est = simulate("AsAh", "2c3d4h", CONFLICT, trials=30000)
        self.assertLess(abs(est["equity"] - exact["equity"]), 4 * est["mc_se"])

    def test_bad_inputs(self):
        for frame in [
            dist(("AsKs", 1)),
            dist(("KdKc", 1), ("KcKd", 1)),
            dist(("XX4h", 1)),
            dist(("QcQs", np.nan)),
            dist(("QcQs", -1)),
            dist(("QcQs", 0)),
        ]:
            with self.assertRaises(ValueError):
                simulate("AsAh", RIVER, {"x": frame})
        bad = {"x": dist(("KdKs", 1)), "y": dist(("KsQs", 1))}
        with self.assertRaisesRegex(ValueError, "compatible"):
            simulate("AsAh", RIVER, bad, trials=10)
        with self.assertRaisesRegex(ValueError, "compatible"):
            exact_equity("AsAh", RIVER, bad)
        with self.assertRaisesRegex(ValueError, "too large"):
            exact_equity("AsAh", "", {"x": FLAT})

    def test_saved_development_decisions(self):
        forecasts = read_forecasts()
        self.assertEqual(len(forecasts), 24328)
        self.assertEqual(forecasts.family.nunique(), 57)
        for r in decisions().groupby("fold").head(1).itertuples(index=False):
            saved = forecasts.loc[
                (forecasts.hand_id == r.hand_id) & (forecasts.action_no == r.action_no)
            ].iloc[0]
            for key, value in estimate(r, fold_model(r.fold)).items():
                self.assertAlmostEqual(value, saved[key], places=8)
        multiway = audit(forecasts)
        self.assertEqual(len(multiway), 2777)
        self.assertTrue(multiway.loc[multiway.street.eq("river"), "runouts"].eq(1).all())
        self.assertEqual(paired_errors(multiway).loc["equity", "delta"], 0)
