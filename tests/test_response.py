"""Public-only action probabilities and held-out recording-family comparisons."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.multiway import MOVES, public_response
from src.response import BUNDLE, ResponseModel, features, fit_head, softmax
from src.response_cv import FOLDS, OUT, baseline, fold_model, validate
from src.response_report import compare, compare_gru, losses, read_oof, reliability

FLOP = ["p3 f", "p4 cbr 225", "p5 f", "p6 f", "p1 cc", "p2 cc", "d db 3d6h9d"]
BET = FLOP + ["p1 cbr 170"]


class ResponseTests(unittest.TestCase):
    def test_excludes_hidden_inputs(self):
        row, _ = public_response(BET)
        self.assertNotIn("hero_cards", row)
        self.assertEqual(row["actor"], "p2")
        self.assertEqual(
            features(row),
            features(
                dict(
                    row,
                    hero_cards="AsAh",
                    action="fold",
                    fold=2,
                    wager_to=999,
                    family="xyz",
                    target_ahead=1,
                )
            ),
        )
        for line in [
            ["d dh p1 AhAc"],
            ["p3 sm"],
            FLOP + ["p1 f"],
            BET + ["p4 cc"],
            BET + ["p2 cbr 171"],
            FLOP[:-1] + ["d db 3d3d6s"],
            FLOP[:-1] + ["d db 9d"],
            ["p3 f", "p4 f", "p5 f", "p6 f", "p1 f"],
        ]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                public_response(line)

    def test_legal_probabilities_and_support(self):
        model = ResponseModel.load()
        for line, actor, legal in [
            ([], "p3", "fold call raise"),
            (["p3 cc", "p4 f", "p5 f", "p6 f", "p1 f"], "p2", "check raise"),
            (FLOP, "p1", "check bet"),
            (BET + ["p2 cc"], "p4", "fold call raise"),
            (BET + ["p2 cbr 600"], "p4", "fold call raise"),
            (BET + ["p2 cbr 9775"], "p4", "fold call"),
        ]:
            pred = model.predict(line)
            self.assertEqual(pred["actor"], actor)
            self.assertEqual(pred["legal"], legal.split())
            self.assertEqual(set(pred["context_counts"]), set(legal.split()))
            p = pred["probabilities"]
            self.assertAlmostEqual(sum(p.values()), 1.0)
            self.assertEqual(set(p), set(MOVES))
            self.assertEqual({key for key in MOVES if p[key] > 0}, set(legal.split()))
        self.assertEqual(model.predict(BET + ["p2 cbr 600"])["context_counts"]["call"], 0)

    def test_smoothing_missing_context(self):
        m = ResponseModel([1], {}, {"fold call|river|facing bet|heads-up": {"fold": 9}})
        row, _ = public_response(BET + ["p2 cbr 9775"])
        p = baseline(m, row)
        self.assertAlmostEqual(p["call"], 1 / 11)
        self.assertEqual(p["raise"], 0.0)
        self.assertAlmostEqual(sum(p.values()), 1.0)

    def test_fit_and_save(self):
        for legal in ("fold call", "fold call raise"):
            y = legal.split() * 10
            x = [{"size": i % 4} for i in range(len(y))]
            weights = fit_head(x, y, legal)
            model = ResponseModel([2], {"head": weights}, {})
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "test.json.gz"
                model.save(path)
                self.assertEqual(ResponseModel.load(path).weights, model.weights)
            p = softmax(weights, {"unseen": 1.0})
            self.assertAlmostEqual(sum(p.values()), 1.0)
            self.assertEqual(p["check"], 0.0)

    def test_paired_family_scores(self):
        d = pd.DataFrame(
            {
                "family": ["a", "a", "b"],
                "fold": [1, 1, 2],
                "action": ["fold", "call", "fold"],
                **{"p_" + a: [0.5] * 3 if a in ("call", "fold") else [0.0] * 3 for a in MOVES},
            }
        )
        loss = losses(d, "p_")
        np.testing.assert_allclose(loss.log_loss, np.log(2))
        np.testing.assert_allclose(loss.brier, 0.5)
        extra = pd.DataFrame({"log_loss": [1.0, 1.0, 0.0], "brier": [1.0, 1.0, 0.0]})
        scored = compare(d, loss + extra, loss)
        np.testing.assert_allclose(scored.gain, 2 / 3)
        np.testing.assert_allclose(scored.low, 0.0)
        np.testing.assert_allclose(scored.high, 1.0)


@unittest.skipUnless((OUT / "oof.csv.gz").exists() and BUNDLE.exists(), "Run Notebook 22 first")
class OOFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = read_oof()

    def test_folds_and_keys(self):
        self.assertEqual(len(self.d), 74575)
        self.assertEqual(self.d.family.nunique(), 57)
        self.assertEqual(set(ResponseModel.load().folds), set(FOLDS))
        for f in FOLDS:
            m = fold_model(f)
            self.assertEqual(set(m.folds), set(FOLDS) - {f})
            self.assertEqual(sum(sum(v.values()) for v in m.counts.values()), self.d.fold.ne(f).sum())
        pred = fold_model(1).predict(BET + ["p2 f"])
        r = self.d.query("hand_id=='100_3' and action_no==16").iloc[0]
        self.assertEqual(pred["actor"], r.actor)
        for a in MOVES:
            self.assertAlmostEqual(pred["probabilities"][a], r["p_" + a])
        bad = self.d.copy()
        bad.loc[bad.legal_actions.eq("check bet"), "p_call"] = 0.1
        with self.assertRaises(ValueError):
            validate(bad)

    def test_calibration_denominator_and_gru(self):
        bins = reliability(self.d)
        for a in MOVES:
            eligible = self.d.legal_actions.str.contains(a).sum()
            self.assertTrue(bins[bins.action == a].groupby("model")["count"].sum().eq(eligible).all())
        self.assertEqual(compare_gru(self.d).loc["log_loss", "decisions"], 15475)
