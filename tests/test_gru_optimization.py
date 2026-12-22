"""Verify that tuning and held-out performance are separated by recording family."""
import unittest
import numpy as np
import pandas as pd

from src.gru_optimization import (OUT, DEFAULT, LONG, SEEDS, CONFIGS, FOLDS, SEARCH,
                                  MIN_GAIN, TARGET, BET, select, summarize, trials)
from src.gru_analysis import aligned
from src.probability_audit import load_forecasts, TREE, SCORES


class SelectionTests(unittest.TestCase):
    def test_threshold_and_invalid_input(self):
        self.assertEqual(select(pd.Series(dict(original=.54, change=.54))), "original")
        self.assertEqual(select(pd.Series(dict(original=.54, change=.5395))), "original")
        self.assertEqual(select(pd.Series(dict(original=.54, change=.5395)), 0), "change")
        self.assertEqual(select(pd.Series(dict(original=.54, change=.538))), "change")
        with self.assertRaises(ValueError):
            select(pd.Series(dict(original=.54, change=np.nan)))

    def test_uses_all_seeds_and_only_inner_loss(self):
        # Seed 42 alone would switch to a worse configuration in every fold.
        rows = []
        for t, names in SEARCH.items():
            for f in FOLDS:
                for name in names:
                    for s in SEEDS:
                        loss = .5 if name == "original" else (.46 if s == 42 else .53)
                        rows.append(dict(target=t, fold=f, candidate=name, seed=s,
                                         inner_fold=f % 5 + 1, epoch=1, best=1, validation_loss=loss))
        data = pd.DataFrame(rows)
        expected = summarize(data)
        self.assertTrue(expected.loc[expected.selected].candidate.eq("original").all())
        pd.testing.assert_frame_equal(expected, summarize(data.assign(outer_loss=-data.validation_loss)))
        with self.assertRaises(ValueError):
            summarize(data.iloc[:-1])
        with self.assertRaises(ValueError):
            summarize(data.assign(inner_fold=data.fold))

    def test_search_space(self):
        self.assertEqual(len(set(trials())), 40)
        self.assertEqual((LONG.epochs, LONG.patience), (100, 10))
        self.assertEqual((DEFAULT.epochs, DEFAULT.patience), (50, 7))
        self.assertEqual(len(SEARCH[TARGET]), 3)
        self.assertEqual(len(SEARCH[BET]), 7)
        for n, cfg in CONFIGS.items():
            if n not in ["original", "extended"]:
                differences = [k for k,v in vars(cfg).items() if vars(LONG)[k] != v]
                self.assertEqual(len(differences), 1)


class ResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curves = pd.read_csv(OUT / "curves.csv")
        cls.choices = pd.read_csv(OUT / "selection.csv")
        cls.frames = load_forecasts()

    def test_early_stopping_and_alignment(self):
        groups = self.curves.groupby(["target","candidate","fold","seed"])
        self.assertEqual(groups.ngroups, 150)
        for (t, name, fold, seed), d in groups:
            self.assertTrue(d.inner_fold.eq(fold % 5 + 1).all())
            frame = self.frames[t]
            self.assertTrue(d.validation_n.eq(frame.fold.eq(fold % 5 + 1).sum()).all())
            self.assertTrue(d.train_n.eq(len(frame) - frame.fold.eq(fold).sum() - d.validation_n).all())
            best = d.loc[d.validation_loss.idxmin(), "epoch"]
            self.assertTrue(d.best.eq(best).all())
            self.assertEqual(d.epoch.max(), min(CONFIGS[name].epochs, best + CONFIGS[name].patience))
            if name == "original":
                extended = groups.get_group((t, "extended", fold, seed))
                np.testing.assert_allclose(extended.validation_loss.iloc[:len(d)],
                                           d.validation_loss, atol=1e-6)

    def test_choices_before_refit(self):
        pd.testing.assert_frame_equal(self.choices, summarize(self.curves))
        self.assertEqual(self.choices.selected.sum(), 10)
        for (target, fold), group in self.choices.groupby(["target", "fold"]):
            chosen = group.loc[group.selected].iloc[0]
            if chosen.candidate == "original":
                self.assertLess(group.gain.max(), MIN_GAIN)
            else:
                self.assertGreaterEqual(chosen.gain, MIN_GAIN)
                self.assertAlmostEqual(chosen.mean_loss, group.mean_loss.min())

    def test_predictions_and_unchanged_refits(self):
        for t, reference in self.frames.items():
            frame = aligned(t, reference)
            winners = self.choices.loc[self.choices.target.eq(t) & self.choices.selected]
            self.assertTrue(frame.fold.map(winners.set_index("fold").candidate).eq(frame.selected).all())
            unchanged = frame.loc[frame.selected.eq("original")]
            for s in SEEDS:
                np.testing.assert_allclose(unchanged[f"tuned_{s}"], unchanged[f"GRU_{s}"], atol=2e-6)

    def test_zero_margin_rule(self):
        choices = pd.read_csv(OUT / "selection_zero.csv")
        pd.testing.assert_frame_equal(choices, summarize(self.curves, 0))
        for t, reference in self.frames.items():
            frame = aligned(t, reference, stem="oof_zero")
            winners = choices.loc[choices.target.eq(t) & choices.selected]
            self.assertTrue(frame.fold.map(winners.set_index("fold").candidate).eq(frame.selected).all())
            base = aligned(t, reference)
            same = frame.selected.eq(base.selected)
            np.testing.assert_array_equal(frame.loc[same, "tuned"], base.loc[same, "tuned"])

    def test_matched_gains_and_calibration(self):
        scores = pd.read_csv(OUT / "metrics.csv")
        gains = pd.read_csv(OUT / "gains.csv")
        calibration = pd.read_csv(OUT / "calibration.csv")
        for t, reference in self.frames.items():
            points = scores[scores.target.eq(t)].set_index("model")
            rows = gains[gains.target.eq(t)]
            self.assertTrue({"LR_M1", "GRU", TREE[t]}.issubset(rows.reference))
            self.assertEqual(set(rows.metric), set(SCORES))
            for r in rows.itertuples():
                delta = points.at[r.candidate, r.metric] - points.at[r.reference, r.metric]
                self.assertAlmostEqual(r.gain, delta if r.metric == "auc" else -delta)
                self.assertLessEqual(r.low, r.high)
            counts = calibration.loc[calibration.target.eq(t)].groupby("model").n.sum()
            self.assertTrue(counts.eq(len(reference)).all())
