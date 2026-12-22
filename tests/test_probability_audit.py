"""Check pooled scoring, bootstrap pairing, calibration and development coverage."""
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

from src.cv_analysis import bootstrap_scores
from src.probability_audit import (BET, TARGET, TREE, SCORES, load_forecasts,
                                   methods, evaluate, reliability)
from src.sequences import OUT as NEURAL


class ProbabilityAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = load_forecasts()
        cls.tables = evaluate(cls.frames)

    def test_coverage_and_calibration(self):
        for target, n in [(TARGET, 5278), (BET, 15475)]:
            frame = self.frames[target]
            self.assertEqual(len(frame), n)
            self.assertEqual(frame.family.nunique(), 57)
            self.assertEqual(frame.fold.nunique(), 5)
            bins = reliability(frame, target)
            for model in methods(target):
                d = bins[bins.model.eq(model)]
                self.assertEqual(d.n.sum(), n)
                self.assertAlmostEqual((d.n*d.predicted).sum()/n, frame[model].mean())
                self.assertAlmostEqual((d.n*d.observed).sum()/n, frame[target].mean())
                self.assertTrue(d.loc[d.n.eq(0), "gap"].isna().all())

    def test_reliability_boundaries(self):
        data = {model: [0., .1, 1.] for model in methods(BET)}
        out = reliability(pd.DataFrame({**data, BET: [0, 1, 1]}), BET)
        self.assertEqual(set(out.loc[out.n.gt(0), "bin"]), {0, 1, 9})

    def test_signs_and_previous_intervals(self):
        scores, gains = self.tables["scores"], self.tables["gains"]
        for target in TREE:
            t = scores[scores.target.eq(target)].set_index("model")
            for r in gains[gains.target.eq(target)].itertuples():
                delta = t.at[r.candidate, r.metric] - t.at[r.reference, r.metric]
                self.assertAlmostEqual(r.gain, delta if r.metric == "auc" else -delta)
        keys = ["target","reference","candidate","metric"]
        old = pd.read_csv(NEURAL / "paired_gains.csv")
        matched = gains.merge(old, on=keys, validate="one_to_one")
        self.assertEqual(len(matched), 2*3*len(SCORES))
        for name in ["gain", "low", "high"]:
            np.testing.assert_allclose(matched[name+"_x"], matched[name+"_y"], atol=1e-12)

    def test_explicit_family_resampling(self):
        # Compare the optimized paired bootstrap to duplicated raw rows on real data.
        for target, frame in self.frames.items():
            names = [TREE[target], "GRU"]
            scores = bootstrap_scores(frame, draws=3, methods=names, target=target)
            codes, families = pd.factorize(frame.family, sort=True)
            k = len(families)
            weights = np.random.default_rng(42).multinomial(k, np.full(k, 1/k), 3)
            for i, draw in enumerate(weights, 1):
                part = frame.iloc[np.repeat(np.arange(len(frame)), draw[codes])]
                for metric, fn in [("auc", roc_auc_score), ("log_loss", log_loss),
                                   ("brier", brier_score_loss)]:
                    for model in names:
                        self.assertAlmostEqual(fn(part[target], part[model]), scores[model][metric][i])
