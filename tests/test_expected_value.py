import unittest

import numpy as np

from src.expected_value import Decision, Models, Policy, balanced, choose
from src.equity import exact_equity

HEADS = [
    "p3 f",
    "p4 f",
    "p5 f",
    "p6 f",
    "p1 cc",
    "p2 cc",
    "d db 2c3d8h",
    "p1 cc",
    "p2 cc",
    "d db Qs",
    "p1 cc",
    "p2 cc",
    "d db Kc",
]
THREE = ["p3 f", "p4 cbr 225", "p5 f", "p6 f", "p1 cc", "p2 cc", "d db 3d6h9d"]


class ValueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = Models.load(1)

    def test_balancing(self):
        weights = np.array([0.1, 0.2, 0.7])
        target = [0.5, 0.4, 0.1]
        p = balanced([[4, 2, 1], [2, 2, 1], [1, 2, 4]], target, weights)
        np.testing.assert_allclose(weights @ p, target, atol=1e-9)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        self.assertGreater(p[2, 2], p[0, 2])
        self.assertAlmostEqual(p[2, 2] * p[0, 0] / (p[0, 2] * p[2, 0]), 16)

    def test_heads_up_river(self):
        line = HEADS + ["p1 cc"]
        d = Decision(self.models, "p2", "AdAh", line)
        q = exact_equity("AdAh", "2c3d8hQsKc", self.models.ranges.predict("p2", "AdAh", line))["equity"]
        v = d.evaluate(Policy(dependence=0))
        self.assertAlmostEqual(v.loc["check", "ev_bb"], 2 * q)
        r = self.models.responses.predict(line + ["p2 cbr 100"])["probabilities"]
        expected = r["fold"] * 2 + r["call"] * (4 * q - 1) - r["raise"]
        self.assertAlmostEqual(v.loc["bet to 100", "ev_bb"], expected)
        self.assertTrue(v.loc[choose(v), "eligible"])
        self.assertTrue(d.exact)

    def test_all_in_and_split(self):
        line = [
            "p3 f",
            "p4 f",
            "p5 f",
            "p6 f",
            "p1 cc",
            "p2 cc",
            "d db AcKcQc",
            "p1 cc",
            "p2 cc",
            "d db Jc",
            "p1 cc",
            "p2 cc",
            "d db Tc",
            "p1 cbr 9900",
        ]
        v = Decision(self.models, "p2", "AdAh", line).evaluate()
        self.assertEqual(list(v.index), ["fold", "call"])
        self.assertAlmostEqual(v.loc["call", "ev_bb"], 1)
        self.assertAlmostEqual(v.loc["fold", "ev_bb"], 0)

    def test_multiway_betting_round(self):
        d = Decision(self.models, "p2", "2hKc", THREE + ["p1 cbr 170"], trials=300)
        v = d.evaluate()
        self.assertEqual(v.loc["raise to 340", "cost"], 340)
        self.assertTrue(np.isfinite(v.ev_bb).all())
        self.assertFalse(v.loc["raise to 9775", "eligible"])
        self.assertEqual(d.tracker.pending, ["p2", "p4"])
        self.assertAlmostEqual(
            v.loc["raise to 9775", "ev_bb"],
            d.evaluate(Policy(reply="call")).loc["raise to 9775", "ev_bb"],
        )
        self.assertTrue(
            np.isfinite(Decision(self.models, "p1", "8d8s", THREE, trials=200).evaluate().ev_bb).all()
        )

    def test_wrong_round(self):
        with self.assertRaises(ValueError):
            Decision(self.models, "p3", "AdAh", [])
        with self.assertRaises(ValueError):
            Decision(self.models, "p2", "AdAh", HEADS)
