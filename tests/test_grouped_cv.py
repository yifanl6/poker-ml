import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.cv_analysis import (METHODS, bootstrap_scores, calibration, concordance,
                             error_slices, improvements, metrics)
from src.grouped_cv import (DATA, OUTPUT, TARGET, grouped_folds, load_development,
                            recalibrate, validate_oof)


class GroupedCVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev, cls.players = load_development()
        cls.oof = pd.read_csv(OUTPUT / "oof.csv", dtype={"family": str, "source_folder": str})

    def test_no_test_families_or_duplicate_predictions(self):
        assignments = pd.read_csv(DATA / "interim/behavior_priors.csv", dtype={"family": str})
        reserved = set(assignments.loc[assignments.split.eq("test"), "family"])
        self.assertTrue(reserved.isdisjoint(self.oof.family))
        self.assertTrue(reserved.isdisjoint(self.players.source_folder.str.removesuffix("b")))
        self.assertEqual(len(self.oof), 5278)
        validate_oof(self.dev, self.oof)
        self.assertEqual(self.oof.fold.nunique(), 5)
        self.assertTrue(self.oof.groupby("family").fold.nunique().eq(1).all())

    def test_validation_outcomes_cannot_change_fit(self):
        _, train, hold = next(grouped_folds(self.dev, self.players, 5))
        players = self.players.copy()
        outside = players.source_folder.str.removesuffix("b").isin(hold.family)
        players.loc[outside, ["vpip", "bet_sum", "profit_bb"]] = 999
        _, train2, hold2 = next(grouped_folds(self.dev, players, 5))
        pd.testing.assert_frame_equal(train, train2)
        pd.testing.assert_frame_equal(hold, hold2)
        hold2[TARGET] = 1 - hold2[TARGET]
        np.testing.assert_allclose(recalibrate(train, hold)[0], recalibrate(train, hold2)[0])

    def test_inner_choices(self):
        grid = pd.read_csv(OUTPUT / "inner_search.csv")
        for _, group in grid.groupby("fold"):
            self.assertEqual(group.inner_fold.nunique(), 3)
            loss = (group.mean_loss * group.n).groupby(group.C).sum()
            self.assertTrue(group.chosen_C.eq(loss.idxmin()).all())

    def test_resampled_auc_with_ties(self):
        y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
        p = np.array([.5, .5, .9, .7, .3, .1, .8, .8])
        group = np.repeat(np.arange(4), 2)
        mult = np.array([2, 0, 1, 1])
        weight = mult[group]
        calc = mult @ concordance(p, y, group, 4) @ mult
        calc /= (weight @ y) * (weight @ (1-y))
        self.assertAlmostEqual(calc, roc_auc_score(y, p, sample_weight=weight))

    def test_paired_metric_sign_and_denominators(self):
        observed = metrics(self.oof).set_index("model")
        scores = bootstrap_scores(self.oof, draws=20)
        for name in METHODS:
            for metric, values in scores[name].items():
                self.assertAlmostEqual(values[0], observed.at[name, metric])
        for row in improvements(self.oof, draws=50).itertuples():
            delta = observed.at[row.candidate, row.metric] - observed.at[row.reference, row.metric]
            self.assertAlmostEqual(row.gain, delta if row.metric == "auc" else -delta)
            self.assertLessEqual(row.low, row.high)

    def test_analysis_coverage(self):
        self.assertTrue(calibration(self.oof).groupby("model").n.sum().eq(len(self.oof)).all())
        slices = error_slices(self.oof)
        self.assertTrue(slices.groupby(["dimension", "model"]).n.sum().eq(len(self.oof)).all())
