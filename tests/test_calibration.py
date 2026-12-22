"""Leakage, numerical and integration checks for notebook 16."""
import json
import unittest

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import log_loss

from src.calibration import (EPS, BET, TARGET, TASKS, KEY, METHODS, PAIRS, OUT, calibrate,
                             fit_maps, transform, read_inner, split_pair, pair_path)
from src.calibration_report import load_forecasts, slices, bias_intervals, evaluate


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({"family": np.repeat(list("abcde"), 4),
                                  "fold": np.repeat(np.arange(1, 6), 4),
                                  "hand_id": np.arange(20), "action_no": 1,
                                  "GRU": np.tile([.15, .4, .6, .85], 5),
                                  BET: np.tile([0, 1, 0, 1], 5)})

    def test_rotating_stopping_fold(self):
        stops = []
        for a, b in PAIRS:
            train, stop, refit, held = split_pair(self.rows, a, b)
            self.assertEqual(set(train) | set(stop), set(refit))
            self.assertFalse(set(train) & set(stop))
            self.assertFalse(set(refit) & set(held))
            self.assertEqual(set(self.rows.fold.iloc[held]), {a,b})
            stops.append(self.rows.fold.iloc[stop[0]])
        self.assertCountEqual(stops, list(range(1,6))*2)
        self.rows.loc[0,"family"] = "b"
        with self.assertRaises(ValueError):
            split_pair(self.rows, 1, 2)

    def test_calibration_does_not_use_outer_labels(self):
        inner = pd.concat([self.rows[self.rows.fold.ne(f)].assign(outer=f)
                           for f in range(1,6)]).rename(columns={"GRU":"probability"})
        result, maps, _ = calibrate(self.rows, inner, BET)
        changed = self.rows.copy()
        changed.loc[changed.fold.eq(1), BET] = 1-changed.loc[changed.fold.eq(1), BET]
        result2, maps2, _ = calibrate(changed, inner, BET)
        self.assertEqual(maps["1"], maps2["1"])
        np.testing.assert_equal(result[list(METHODS)].values, result2[list(METHODS)].values)
        inner.loc[inner.outer.eq(1), "family"] = "a"
        with self.assertRaises(ValueError):
            calibrate(self.rows, inner, BET)

    def test_known_calibration_and_endpoints(self):
        # Bin frequencies .2 and .8 are generated from .1 and .9 by a known temperature.
        p = np.repeat([.1,.9], 10)
        y = [1]*2+[0]*8+[1]*8+[0]*2
        maps = fit_maps(p, y)
        self.assertAlmostEqual(maps["temperature"]["T"], logit(.9)/logit(.8), places=4)
        for method in METHODS[1:]:
            result = transform([.1, .9], maps)[method]
            np.testing.assert_allclose(result,[.2,.8],atol=1e-5)
            self.assertLess(log_loss(y,transform(p,maps)[method]),log_loss(y,p))
        points = np.linspace(0,1,101)
        estimates = transform(points, json.loads(json.dumps(maps)))
        np.testing.assert_equal(estimates["GRU"],points)
        for method in METHODS[1:]:
            self.assertTrue(np.all(np.diff(estimates[method]) >= 0))
            self.assertTrue(np.all((estimates[method] >= EPS) & (estimates[method] <= 1-EPS)))
        self.assertAlmostEqual(estimates["temperature"][50],.5)
        self.assertAlmostEqual(estimates["isotonic"][0],.2)
        self.assertAlmostEqual(estimates["isotonic"][-1],.8)

    def test_invalid_probabilities(self):
        for p in ([np.nan, .4], [1.1, 0], [-.1,.5]):
            with self.assertRaises(ValueError):
                fit_maps(p,[0,1])
        with self.assertRaises(ValueError):
            fit_maps([.4,.5],[1,1])

    def test_cutoff_and_boundaries(self):
        part = self.rows.iloc[:3].assign(actor="p4",bettor="p1",street="river",
                                        checked_to=0,pot=[500,1000,5001])
        self.assertNotIn("Opening size",slices(part,BET))
        self.assertEqual(slices(part,BET)["Pot in BB"].tolist(),["≤5","5–10",">50"])
        after = slices(part.assign(last_wager_fraction=[.5,1,1.01]),TARGET)
        self.assertNotIn("Opportunity",after)
        self.assertEqual(after["Opening size"].tolist(),["≤½ pot","½–1 pot",">1 pot"])
        self.assertEqual(set(after["Opponent position"]),{"Out of position"})

    def test_family_interval_keeps_rows_together(self):
        rows = self.rows.copy()
        for method in METHODS:
            rows[method] = .6
        np.testing.assert_allclose(bias_intervals(rows, BET, 500), .1, atol=1e-12)


@unittest.skipUnless(all(pair_path(t,*pair).exists() for t in TASKS for pair in PAIRS),
                     "Generate nested predictions with src.calibration_cv")
class SavedCalibrationTests(unittest.TestCase):
    def test_coverage_and_calibration_maps(self):
        for target, rows in load_forecasts().items():
            inner = read_inner(rows, target)
            self.assertTrue(inner.groupby(KEY).outer.nunique().eq(4).all())
            result, maps, audit = calibrate(rows,inner,target)
            self.assertTrue((audit.fit_families+audit.score_families).eq(57).all())
            self.assertTrue(result[list(METHODS)].apply(lambda x:x.between(0,1)).all().all())
            for fold, part in result.groupby("fold"):
                params = maps[str(fold)]["platt"]
                p = expit(params["intercept"] + params["slope"]*logit(part.GRU))
                np.testing.assert_allclose(p, part.platt, atol=EPS)
            tables = evaluate(result,target,draws=50)
            self.assertTrue(tables["reliability"].groupby("model").n.sum().eq(len(rows)).all())
            self.assertTrue(tables["slices"].groupby(["model","dimension"]).n.sum().eq(len(rows)).all())
            loss = tables["scores"].set_index("model").log_loss
            for row in tables["gains"].query("metric == 'log_loss'").itertuples():
                self.assertAlmostEqual(row.gain,loss.GRU-loss[row.candidate])
