import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.diagnostics import loss_differences, reliability, tail_analysis
from src.grouped_cv import DATA, OUTPUT, KEY, TARGET, baseline_logit
from src.logit_m1 import LOGIT_B, RESULTS
from src.logistic import B
from src.opponent_actions import (ACTION_B, BET, DEST, check_or_bet, observed_loss_gaps)
from src.replay import read_hand


class DualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen = pd.read_csv(OUTPUT/"oof.csv")
        cls.logit = pd.read_csv(RESULTS/"oof.csv")
        cls.dual = pd.read_csv(DEST/"probabilities.csv")

    def test_diagnostics(self):
        d = loss_differences(self.frozen)
        gap = log_loss(d[TARGET], d.M1) - log_loss(d[TARGET], d.recalibrated)
        self.assertAlmostEqual(d.delta.mean(), gap)
        for row in tail_analysis(d.delta).itertuples():
            middle = sorted(d.delta)[row.per_tail:-row.per_tail]
            self.assertAlmostEqual(row.mean_after_trimming_both, np.mean(middle))
        bins = reliability(d, draws=50)
        self.assertTrue(bins.groupby("model").n.sum().eq(len(d)).all())

    def test_isolated_change(self):
        self.assertEqual(LOGIT_B[1:], B[1:])
        z = baseline_logit(pd.DataFrame({"p_ahead": [0, .5, 1]})).ravel()
        self.assertTrue(np.isfinite(z).all())
        self.assertAlmostEqual(z[1], 0)
        cols = [*KEY, TARGET, "fold", "M1", "recalibrated"]
        pd.testing.assert_frame_equal(self.logit[cols].sort_values(KEY, ignore_index=True),
                                      self.frozen[cols].sort_values(KEY, ignore_index=True))
        self.assertTrue(self.logit.logit_M1.between(0, 1).all())

    def test_prebet_features_use_no_future_or_hidden_cards(self):
        raw = DATA/"raw/pluribus"
        hand = read_hand(raw/"100/0.phh", raw)
        actual = list(check_or_bet(hand))
        self.assertEqual([r[BET] for r in actual], [0,0,0,0,1])
        self.assertEqual([r["pot"] for r in actual], [520]*5)
        self.assertEqual(actual[-1]["actor"], "p4")
        self.assertAlmostEqual(actual[-1]["p_ahead"], 404/990)
        changed = [a.replace("TcQc", "2c3c") for a in hand["actions"][:19]] + ["p1 cc"]
        counterfactual = list(check_or_bet(dict(hand, actions=changed)))[-1]
        self.assertEqual(counterfactual, dict(actual[-1], target_bet=0))
        self.assertFalse(set(ACTION_B) & {BET, TARGET, "last_wager_fraction", "to_call"})

    def test_distinct_moments(self):
        d = self.dual
        self.assertFalse(d.duplicated(["hand_id", "opportunity_no"]).any())
        self.assertTrue(d.p_opp_bets.between(0,1).all())
        self.assertTrue(d.p_ahead_logit_M1.notna().eq(d.target_bet.eq(1)).all())
        bets = d.loc[d.target_bet.eq(1)].copy()
        self.assertTrue(bets.response_no.eq(bets.opportunity_no + 1).all())
        join = bets.merge(self.logit, left_on=["hand_id", "response_no", "fold", "actor", "bettor"],
                          right_on=[*KEY, "fold", "actor", "bettor"], validate="one_to_one")
        self.assertEqual(len(join), len(self.frozen))
        np.testing.assert_allclose(join.logit_M1, join.p_ahead_logit_M1)
        self.assertTrue(join.target_ahead_x.eq(join.target_ahead_y).all())
        self.assertTrue(d.groupby("family").fold.nunique().eq(1).all())
        self.assertTrue(set(d.family).issubset(self.frozen.family))

    def test_no_history_is_not_no_loss(self):
        gaps = observed_loss_gaps(self.dual, draws=100)
        for r in gaps.itertuples():
            known = self.dual.dropna(subset=[r.target, "large_loss_last"])
            self.assertEqual(r.other_n + r.loss_n, len(known))
            self.assertAlmostEqual(r.difference, r.loss_rate - r.other_rate)
