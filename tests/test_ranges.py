"""Tests for the opponent range estimator, using only development examples."""

import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.ranges import (
    CLASS_NAMES,
    INDEX,
    OUT,
    RangeModel,
    action_keys,
    blocked,
    buckets,
    starting_class,
    move,
    context,
)
from src.range_cv import mass_coverage, evaluate_holding
from src.range_report import read_scores, summarize
from src.replay import parse_cards

LINE = ["p3 f", "p4 cbr 225", "p5 f", "p6 f", "p1 cc", "p2 cc", "d db 3d6h9d", "p1 cbr 170"]


class RangeTests(unittest.TestCase):
    def test_unordered_and_class_counts(self):
        self.assertEqual(len(INDEX), 1326)
        self.assertEqual(len(CLASS_NAMES), 169)
        self.assertEqual(starting_class(("Qc", "Ah")), "AQo")
        self.assertEqual(starting_class(("Qc", "Ac")), "AQs")
        self.assertEqual(starting_class(("Qc", "Qd")), "QQ")
        for board, n in [("", 1225), ("3d6h9d", 1081), ("3d6h9d5s", 1035), ("3d6h9d5sAc", 990)]:
            self.assertEqual((~blocked(parse_cards("2hKc" + board))).sum(), n)

    def test_flush_draw_and_board_ties(self):
        _, fine = buckets(parse_cards("3d6h9d"))
        self.assertEqual(fine[INDEX[frozenset(["Ad", "Kd"])]] % 2, 1)
        self.assertEqual(fine[INDEX[frozenset(["As", "Kd"])]] % 2, 0)
        royal = parse_cards("AcKcQcJcTc")
        coarse, _ = buckets(royal)
        self.assertEqual(set(coarse[~blocked(royal)]), {5})

    def test_training_isolation_and_context(self):
        keys = action_keys("blind", "p4-0", 0, 0)
        model = RangeModel.fit([(1, keys, 0), (2, keys, 3)], [2])
        self.assertEqual(model.counts["blind"].sum(), 1)
        self.assertEqual(model.counts["blind"][0], 0)
        self.assertEqual(
            context((), "p4", 100, 100, 150, np.nan, False),
            context((), "p4", 100, 100, 150, None, False),
        )
        self.assertEqual([move("bet", n) for n in [0.25, 0.5, 0.51, 1, 1.1]], [4, 4, 5, 5, 6])

    def test_brier_and_fractional_boundary(self):
        weights = np.array([0.6, 0.2, 0.2, 0.8])
        actual, brier, coverage = evaluate_holding(weights, np.array([True, True, True, False]), 1, 3)
        self.assertAlmostEqual(actual, 0.2)
        self.assertAlmostEqual(brier, 0.6**2 + 0.8**2 + 0.2**2)
        np.testing.assert_allclose(coverage, [0, 0.75])
        p = np.array([0.2, 0.2, 0.1, 0.5])
        np.testing.assert_allclose(p @ np.array([mass_coverage(p, i) for i in range(4)]), [0.5, 0.9])

    def test_public_range_updates_only_target(self):
        model = RangeModel.load(OUT / "fold_1.json.gz")
        full = model.predict("p2", "2hKc", LINE)
        base = model.predict("p2", "2hKc", LINE, preflop_only=True)
        self.assertEqual(set(full), {"p1", "p4"})
        pd.testing.assert_frame_equal(full["p4"], base["p4"])
        self.assertGreater(full["p4"].probability.std(), 0)
        self.assertFalse(np.allclose(full["p1"].probability, base["p1"].probability))
        for dist in full.values():
            self.assertEqual(dist.holding.nunique(), 1081)
            self.assertTrue(dist.probability.gt(0).all())
            self.assertAlmostEqual(dist.probability.sum(), 1.0)
            self.assertFalse(dist.holding.str.contains("2h|Kc|3d|6h|9d").any())
        with self.assertRaises(ValueError):
            model.predict("p2", "2hKc", ["d dh p1 AhKh"] + LINE)

    def test_uniform_and_reload(self):
        model = RangeModel.load()
        dist = model.predict("p3", "AsKs", [])
        self.assertEqual(len(dist), 5)
        for d in dist.values():
            np.testing.assert_allclose(d.probability, 1 / 1225)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "range.gz"
            model.save(path)
            other = RangeModel.load(path)
            for s, d in model.predict("p2", "2hKc", LINE).items():
                pd.testing.assert_frame_equal(d, other.predict("p2", "2hKc", LINE)[s])

    def test_saved_predictions_and_group_weights(self):
        d = read_scores()
        self.assertEqual(len(d), 178513)
        for f in range(1, 6):
            self.assertEqual(
                set(RangeModel.load(OUT / f"fold_{f}.json.gz").folds), set(range(1, 6)) - {f}
            )
        scores, gains = summarize(d, draws=100)
        m = d[d.n_active.ge(3) & d.street.ne("preflop")]
        exp = -np.log(m.full).groupby([m.hand_id, m.action_no]).mean().mean()
        actual = scores.query("group=='Multiway postflop' and model=='full'").log_loss.item()
        self.assertAlmostEqual(actual, exp)
        worked = d.query('hand_id=="100_3" and action_no==15').set_index("opponent")
        predicted = RangeModel.load(OUT / "fold_1.json.gz").predict("p2", "2hKc", LINE)
        for seat, cards in [("p1", "8d8s"), ("p4", "KhQh")]:
            p = predicted[seat].set_index("holding").at[cards, "probability"]
            self.assertAlmostEqual(p, worked.at[seat, "full"], places=12)
