import unittest
import numpy as np
import pandas as pd

from src.expected_value import Decision, Models
from src.strategy import defender, payoff, policy_moves, evaluate_one, OUT, read, cohort, DEFENDERS
from src.strategy_report import recorded_cards, summarize


class StrategyTests(unittest.TestCase):
    def test_synthetic_policy(self):
        strength = np.linspace(0.05, 0.95, 10)
        for threshold in DEFENDERS.values():
            q = defender(strength, 0.25, threshold, True)
            self.assertTrue((np.diff(q[0]) < 0).all())
            self.assertTrue((np.array(q) > 0).all())
            np.testing.assert_allclose(sum(q), 1)
            allin = defender(strength, 0.25, threshold, False)
            np.testing.assert_allclose(allin[2], 0)
            np.testing.assert_allclose(allin[1], q[1] + q[2])

    def test_payoff(self):
        # Already-committed chips are sunk. A tie after a call returns half the old pot.
        self.assertEqual(payoff(0, 200, 150, [1, 0, 0]), 200)
        self.assertEqual(payoff(0.5, 200, 150, [0, 1, 0]), 100)
        self.assertEqual(payoff(1, 200, 150, [0, 1, 0]), 350)
        self.assertEqual(payoff(1, 200, 150, [0, 0, 1]), -150)
        self.assertEqual(payoff(0, 200, 150, [0, 1, 0]), -150)

    def test_support_and_fallback(self):
        table = pd.DataFrame(
            dict(
                action=["check", "bet"],
                eligible=[True, False],
                ev_bb=[0.0, 10.0],
                fraction=[np.nan, 1.0],
            ),
            index=["check", "bet to 500"],
        )
        moves = policy_moves(table)
        self.assertEqual(moves["Unrestricted"], "bet to 500")
        self.assertEqual(moves["Screened"], "check")
        self.assertEqual(moves["Half pot"], "check")

    @unittest.skipUnless((OUT / "scenarios.csv.gz").exists(), "Run notebook 25 first")
    def test_saved_evaluation(self):
        d = read()
        self.assertEqual(len(d), 1313 * 3 * 4)
        self.assertEqual(d.family.nunique(), 57)
        row = cohort().iloc[0]
        decision = Decision(
            Models.load(row.fold), row.actor, row.hero_cards, row.public_history.split("|")
        )
        fresh = pd.DataFrame(evaluate_one(decision))
        saved = d[d.hand_id == row.hand_id].reset_index(drop=True)
        pd.testing.assert_frame_equal(saved[fresh.columns], fresh, check_dtype=False)
        x = recorded_cards(d)
        self.assertTrue(x.loc[x.strategy == "Check", "recorded_delta_bb"].eq(0).all())
        report = summarize(x)
        for label in DEFENDERS:
            part = x[(x.defender == label) & (x.strategy == "Unrestricted")]
            expected = part.delta_bb.where(~part.all_in, 0.0).mean()
            self.assertAlmostEqual(report.loc[(label, "Check instead of jam"), "delta_bb"], expected)
            self.assertTrue(
                (report.loc[label, "regret_bb"].drop("Screened minus unrestricted") >= 0).all()
            )
