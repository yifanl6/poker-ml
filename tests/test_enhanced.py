import unittest
from pathlib import Path

import pandas as pd

from src.behavior import read_hand, summarize_hand
from src.enhanced import (
    merge_bettor, raw_history, relative_bets, smooth_history, split_recordings, training_priors,
)

DATA = Path(__file__).resolve().parents[1] / "data/raw/pluribus"


def five_hands():
    rows = [row for i in range(5)
            for row in summarize_hand(read_hand(DATA / f"100/{i}.phh", DATA))]
    players = pd.DataFrame(rows)
    players["hand_id"] = players.source_folder + "_" + players.hand.astype(str)
    return players


class EnhancedTests(unittest.TestCase):
    def test_raw_reference(self):
        records = five_hands()
        cols = ["player", "vpip", "pfr", "postflop_actions", "aggressive", "profit_bb"]
        self.assertEqual(records.iloc[:6][cols].values.tolist(), [
            ["MrBlue", 1, 0, 3, 1, 3.1], ["MrBlonde", 0, 0, 0, 0, -1],
            ["MrWhite", 0, 0, 0, 0, 0], ["MrPink", 1, 1, 3, 0, -2.1],
            ["MrBrown", 0, 0, 0, 0, 0], ["Pluribus", 0, 0, 0, 0, 0],
        ])
        h = raw_history(records.sample(frac=1, random_state=42))
        blue = h[h.player == "MrBlue"].reset_index(drop=True)
        expected = pd.DataFrame({
            "hand_id": [f"100_{i}" for i in range(5)],
            "seat": ["p1", "p6", "p5", "p4", "p3"], "hands_seen": range(5),
            "last_profit_bb": [None, 3.1, 0, 0, -3.95],
            "vpip_prior": [None, 1, .5, 1/3, .5], "pfr_prior": [None, 0, 0, 0, .25],
            "net_bb_20": [None, 3.1, 3.1, 3.1, -.85],
            "agg_rate_prior": [None, 1/3, 1/3, 1/3, .2],
        })
        pd.testing.assert_frame_equal(blue[expected.columns], expected, check_dtype=False)

    def test_held_out_rows_do_not_fit_priors(self):
        records = five_hands()
        groups = ["100", "100b", "101", "102", "103", "104", "105"]
        splits = split_recordings(groups)
        self.assertEqual(splits, split_recordings(reversed(groups)))
        self.assertEqual(set(splits.values()), {"train", "validation", "test"})
        pool = pd.concat([records.assign(source_folder=g) for g in groups], ignore_index=True)
        priors = training_priors(pool, splits)
        family = pool.source_folder.str.removesuffix("b")
        pool.loc[family.map(splits) != "train", ["vpip", "bet_sum", "profit_bb"]] = 999
        pd.testing.assert_frame_equal(priors, training_priors(pool, splits))
        train_group = next(g for g, part in splits.items() if part == "train")
        pool.loc[family.eq(train_group), "bet_sum"] = 999
        after = training_priors(pool, splits)
        own = priors.family.eq(train_group)
        pd.testing.assert_frame_equal(priors[own], after[own])
        self.assertFalse(priors[~own].equals(after[~own]))

    def test_smoothing_uses_correct_denominators(self):
        h = raw_history(five_hands())
        priors = pd.DataFrame([dict(family="100", split="test", vpip_mean=.25, pfr_mean=.15,
                                    aggression_mean=.25, size_mean=.5, loss_frequency=.03)])
        out = smooth_history(h, priors)
        blue = out[out.player == "MrBlue"]
        first, second = blue.iloc[0], blue.iloc[1]
        self.assertTrue(pd.isna(first.avg_bet_prior))
        self.assertEqual(first.avg_bet_prior_smoothed, .5)
        self.assertEqual(first.last_loss_probability, .03)
        self.assertEqual(second.last_loss_probability, 0)
        self.assertAlmostEqual(second.vpip_prior_smoothed, (1 + 20 * .25) / 21)
        self.assertAlmostEqual(second.agg_rate_20_smoothed, (1 + 20 * .25) / 23)
        self.assertAlmostEqual(second.avg_bet_prior_smoothed, (230 / 520 + 5 * .5) / 6)
        self.assertAlmostEqual(second.mean_bet_20_smoothed, second.avg_bet_prior_smoothed)

    def test_relative_bet_and_interaction(self):
        inputs = pd.DataFrame({"last_wager_fraction": [1., 1.], "avg_bet_prior": [.5, None],
                               "avg_bet_prior_smoothed": [.6, .65], "large_loss_last": [1, None],
                               "last_loss_probability": [1, .03]})
        result = relative_bets(inputs)
        self.assertEqual(result.loc[0, "bet_multiple"], 2)
        self.assertEqual(result.loc[0, "bet_deviation"], .5)
        self.assertEqual(result.loc[0, "loss_x_bet"], 1)
        self.assertTrue(pd.isna(result.loc[1, "bet_multiple"]))
        self.assertAlmostEqual(result.loc[1, "bet_multiple_smoothed"], 1 / .65)
        self.assertEqual(result.loc[1, "expected_loss_x_bet"], .03)

    def test_merge_checks_bettor_and_path(self):
        h = raw_history(five_hands())
        model = pd.DataFrame([dict(hand_id="100_0", action_no=21, bettor="p1",
                                   street_aggressor="p1", source_path="100/0.phh",
                                   opponent_player="MrBlue")])
        self.assertEqual(merge_bettor(model, h).hands_seen.iloc[0], 0)
        with self.assertRaises(ValueError):
            merge_bettor(model.assign(opponent_player="MrPink"), h)
        with self.assertRaises(ValueError):
            merge_bettor(model.assign(source_path="101/0.phh"), h)
        with self.assertRaises(pd.errors.MergeError):
            merge_bettor(model, pd.concat([h, h]))
