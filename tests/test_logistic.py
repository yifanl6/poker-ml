import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.logistic import MODELS, TARGET, design, fit_model, partitions, evaluate, paired_deltas


class LogisticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = pd.read_csv(Path(__file__).resolve().parents[1] / "data/processed/enhanced_decisions.csv")
        cls.train, cls.val, cls.test = partitions(data)
        cls.models = {k: fit_model(cls.train, f, .01) for k, f in MODELS.items()}

    def test_nested_independent_models(self):
        last = set()
        self.assertEqual(len({id(m[-1]) for m in self.models.values()}), 4)
        for key, features in MODELS.items():
            self.assertTrue(last < set(features))
            self.assertFalse(set(features) & {"target_ahead", "target_tie", "split", "family"})
            last = set(features)
            model = self.models[key]
            self.assertEqual(model[0].named_transformers_["numeric"][-1].n_samples_seen_, len(self.train))
            X = design(self.val, features)
            p = model.predict_proba(X)[:, 1]
            np.testing.assert_allclose(p, expit(model.decision_function(X)))
            self.assertTrue(np.isfinite(p).all())

    def test_group_overlap_rejected(self):
        row = self.train.iloc[[0]].assign(split="test", action_no=1000)
        with self.assertRaises(ValueError):
            partitions(pd.concat([self.train, self.val, self.test, row]))

    def test_predictions_ignore_answers(self):
        metrics, pred = evaluate(self.models, self.test)
        _, flipped = evaluate(self.models, self.test.assign(target_ahead=1-self.test[TARGET]))
        pd.testing.assert_frame_equal(pred[list(MODELS)], flipped[list(MODELS)])
        losses = metrics.set_index("model").log_loss
        delta = paired_deltas(pred, draws=50)
        self.assertAlmostEqual(delta.iloc[1].delta_log_loss, losses.M3 - losses.M2)
