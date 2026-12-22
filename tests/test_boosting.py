"""Integrity checks for the saved development experiment and feature timing."""
import unittest
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import log_loss

from src.boosting import BET, TARGET, KEY, OUT, DEST, OUTPUT, specs, fold_features
from src.boost_analysis import METHODS, SPECS, column_groups


class BoostTests(unittest.TestCase):
    def test_feature_timing(self):
        for target in [BET, TARGET]:
            previous = set()
            for name, cols in specs(target).items():
                self.assertTrue(previous < set(cols))
                self.assertEqual(len(cols), len(set(cols)))
                self.assertTrue({TARGET, BET, "family", "fold", "target_tie"}.isdisjoint(cols))
                previous = set(cols)
            if target == BET:
                self.assertTrue({"last_wager_fraction", "to_call", "bet_multiple_smoothed",
                                 "bet_deviation_smoothed", "expected_loss_x_bet"}.isdisjoint(previous))
        self.assertEqual(column_groups(["actor_p1", "actor_p2", "net_bb_10",
                                         "missingindicator_net_bb_10"]),
                         {"actor": [0, 1], "net_bb_10": [2, 3]})

    def test_held_out_families_do_not_influence_training(self):
        players = pd.DataFrame(dict(source_folder=["1","2","3","4"], vpip=[1,0,1,0],
                                    pfr=[0,0,1,0], postflop_actions=[3]*4, bet_count=[1]*4,
                                    aggressive=[1]*4, bet_sum=[.5]*4, profit_bb=[0]*4))
        data = pd.DataFrame({"family":["1","2","3"], "checked_to":[1,0,0], "large_loss_last":[0]*3})
        for col in ["hands_seen", "hands_seen_20", "actions_seen", "actions_seen_20", "bets_seen", "bets_seen_20"]:
            data[col] = 1
        for col in ["vpip_prior","pfr_prior","agg_rate_prior","avg_bet_prior","vpip_20",
                    "pfr_20","agg_rate_20","mean_bet_20"]:
            data[col] = .5
        before = fold_features(data, players, {"3"}, BET)
        players.loc[2:, ["vpip", "profit_bb", "bet_sum"]] = -999
        after = fold_features(data, players, {"3"}, BET)
        for a,b in zip(before,after):
            pd.testing.assert_frame_equal(a,b)

    def test_rounds_and_early_stopping(self):
        trace = pd.read_csv(OUT / "curves.csv")
        rounds = pd.read_csv(OUT / "rounds.csv")
        keys = ["target", "spec", "depth", "fold"]
        self.assertEqual(len(rounds),160)
        winners = trace.loc[trace.iteration.eq(trace.best)]
        self.assertEqual(len(winners),480)
        self.assertTrue(winners.groupby(keys).inner.nunique().eq(3).all())
        minimum = trace.groupby(keys+["inner"]).validation_loss.min()
        np.testing.assert_allclose(winners.set_index(keys+["inner"]).validation_loss.sort_index(),minimum)
        np.testing.assert_array_equal(winners.groupby(keys).best.median(),
                                      rounds.set_index(keys).rounds.sort_index())

    def test_folds_and_logistic_controls(self):
        previous = pd.read_csv(DEST/"probabilities.csv")
        folds = pd.read_csv(OUTPUT/"oof.csv").groupby("family").fold.first()
        for target in (BET, TARGET):
            frame = pd.read_csv(OUT/f"oof_{target}.csv")
            self.assertTrue(frame.family.map(folds).eq(frame.fold).all())
            self.assertFalse(frame.duplicated(KEY).any())
            self.assertTrue((frame[METHODS].ge(0) & frame[METHODS].le(1)).all().all())
            action = target == BET
            prior = previous.dropna(subset=[target]).rename(columns={
                "opportunity_no" if action else "response_no":"action_no"}).sort_values(KEY)
            self.assertEqual(len(prior),len(frame))
            np.testing.assert_array_equal(frame[KEY+[target]],prior[KEY+[target]])
            names = (["p_opp_bets","p_opp_bets_history","p_opp_bets_finance"] if action else
                     ["p_ahead_logit_M1","p_ahead_history","p_ahead_finance"])
            np.testing.assert_allclose(frame[["LR_M1","LR_M2","LR_M3"]],prior[names],atol=1e-6)

    def test_shap_and_scores(self):
        report = pd.read_csv(OUT/"metrics.csv")
        gains = pd.read_csv(OUT/"paired_gains.csv")
        for target in (BET,TARGET):
            frame = pd.read_csv(OUT/f"oof_{target}.csv")
            shap = pd.read_csv(OUT/f"shap_{target}.csv").sort_values(KEY)
            np.testing.assert_array_equal(shap[KEY],frame[KEY])
            margin = shap.drop(columns=KEY+["fold","target"]).sum(axis=1)
            np.testing.assert_allclose(expit(margin),frame.XGB3_M4,atol=2e-5)
            perf = report.loc[report.target.eq(target)].set_index("model")
            for model in METHODS:
                self.assertAlmostEqual(log_loss(frame[target],frame[model]),perf.at[model,"log_loss"],places=6)
            for row in gains.loc[gains.target.eq(target)].itertuples():
                delta = perf.at[row.candidate,row.metric] - perf.at[row.reference,row.metric]
                self.assertAlmostEqual(row.gain,delta if row.metric=="auc" else -delta,places=6)
