import unittest
from pathlib import Path

import pandas as pd

from src.behavior import (
    FEATURES, METRICS, attach_behavior, player_history, read_hand, summarize_hand,
)

DATA = Path(__file__).resolve().parents[1] / "data/raw/pluribus"


def sample_records():
    return pd.DataFrame([
        {"source_folder": "100", "source_path": f"100/{i}.phh", "hand": str(i),
         "player": "Alice", "seat": f"p{i % 6 + 1}", "profit_bb": i - 10,
         "vpip": i % 2, "pfr": int(i % 4 == 1), "aggressive": i % 3,
         "postflop_actions": 3, "bet_count": i % 3, "bet_sum": i % 3 * 0.5}
        for i in range(55)
    ])


class BehaviorTests(unittest.TestCase):
    def test_blinds_and_recorded_profit(self):
        hand = read_hand(DATA / "100/0.phh", DATA)
        rows = summarize_hand(hand)
        self.assertEqual([r["vpip"] for r in rows], [1, 0, 0, 1, 0, 0])
        self.assertEqual([r["pfr"] for r in rows], [0, 0, 0, 1, 0, 0])
        self.assertEqual(rows[0]["postflop_actions"], 3)
        self.assertEqual(rows[0]["aggressive"], 1)
        self.assertAlmostEqual(rows[0]["bet_sum"], 230 / 520)
        self.assertEqual(rows[3]["profit_bb"], -2.1)
        self.assertAlmostEqual(sum(r["profit_bb"] for r in rows), 0)

    def test_check_is_free_and_raise_is_not_an_opening_bet(self):
        hand = read_hand(DATA / "100/0.phh", DATA)
        hand["actions"] = hand["actions"][:6] + [
            "p3 f", "p4 f", "p5 f", "p6 f", "p1 cc", "p2 cc", "d db 7d5h9d",
            "p1 cc", "p2 cbr 100", "p1 cbr 300", "p2 f",
        ]
        sb, bb = summarize_hand(hand)[:2]
        self.assertEqual((sb["vpip"], bb["vpip"]), (1, 0))
        self.assertEqual((sb["aggressive"], sb["bet_count"]), (1, 0))
        self.assertEqual((bb["aggressive"], bb["bet_sum"]), (1, 0.5))

    def test_windows_with_shuffled_rows_and_rotating_seats(self):
        records = sample_records()
        history = player_history(records.sample(frac=1, random_state=10))
        self.assertEqual(history.hands_seen.tolist(), list(range(55)))
        self.assertTrue(history.loc[0, "vpip_prior":].isna().all())
        self.assertTrue(pd.isna(history.loc[1, "profit_std_20"]))
        self.assertTrue(pd.isna(history.loc[1, "avg_bet_prior"]))
        self.assertEqual(history.loc[1, "large_loss_last"], 1)
        self.assertEqual(history.loc[21, "large_win_last"], 1)
        last = history.iloc[-1]
        self.assertEqual(last.last_profit_bb, 43)
        self.assertEqual(last.vpip_20, 0.5)
        self.assertEqual(last.pfr_20, 0.25)
        self.assertAlmostEqual(last.agg_rate_20, records.aggressive.iloc[34:54].sum() / 60)
        self.assertEqual(last.mean_bet_20, 0.5)
        self.assertAlmostEqual(last.profit_std_20, records.profit_bb.iloc[34:54].std())
        for n in (10, 20, 50):
            self.assertEqual(last[f"net_bb_{n}"], sum(range(44 - n, 44)))
        self.assertEqual(last.profit_momentum, 20)

    def test_recording_and_player_boundaries(self):
        records = sample_records()
        other_folder = records.assign(source_folder="100b", profit_bb=123)
        other_player = records.assign(player="Bob", profit_bb=999)
        history = player_history(pd.concat([records, other_folder, other_player]))
        self.assertEqual(history.hands_seen.eq(0).sum(), 3)
        self.assertTrue(history.loc[history.hands_seen.eq(0), "net_bb_50"].isna().all())
        self.assertEqual(history.loc[history.hands_seen.eq(1), "last_profit_bb"].tolist(),
                         [-10, 999, 123])
        with self.assertRaises(ValueError):
            player_history(pd.concat([records, records]))

    def test_current_and_future_results_cannot_change_history(self):
        records = sample_records()
        before = player_history(records)
        records.loc[21:, METRICS] = 0
        after = player_history(records)
        pd.testing.assert_frame_equal(before.iloc[:22], after.iloc[:22])
        self.assertNotEqual(before.loc[22, "last_profit_bb"], after.loc[22, "last_profit_bb"])

    def test_same_bettor_twice_gets_same_prior(self):
        history = player_history(sample_records())
        targets = pd.DataFrame({
            "source_folder": ["100"] * 2, "source_path": ["100/2.phh"] * 2,
            "opponent_player": ["Alice"] * 2, "opponent": ["p3"] * 2,
            "last_wager_fraction": [0.75, 1.0], "action_no": [11, 14],
        })
        output = attach_behavior(targets, history)
        self.assertEqual(output.bet_deviation.tolist(), [0.25, 0.5])
        self.assertEqual(output[FEATURES].drop(columns="bet_deviation").drop_duplicates().shape[0], 1)
        self.assertTrue(set(METRICS).isdisjoint(output.columns))
        with self.assertRaises(ValueError):
            attach_behavior(targets.assign(opponent="p4"), history)
