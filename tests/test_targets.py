import unittest
from pathlib import Path

import pandas as pd

from src.replay import read_hand
from src.targets import (attach_hero_cards, prediction_opportunities, private_card_lookup,
                         score_decisions, score_observation, target_labels, validate_targets)

DATA = Path(__file__).resolve().parents[1] / "data/raw/pluribus"


class TargetTests(unittest.TestCase):
    def setUp(self):
        df = pd.DataFrame([read_hand(DATA / "100/0.phh", DATA)])
        self.lookup = private_card_lookup(df)
        selected = pd.DataFrame(prediction_opportunities(df))
        self.rows = attach_hero_cards(selected, self.lookup)

    def test_hero_perspective_and_ties(self):
        for board, expected in [("7d5h9d", 1), ("7d5h9d7c", 1), ("7d5h9d7cQh", 0)]:
            labels = target_labels("Ah4h", board, "TcQc")
            self.assertEqual(labels, {"target_ahead": expected, "target_tie": 0})
        self.assertEqual(target_labels("2c3d", "AsKsQsJsTs", "AhAd"),
                         {"target_ahead": 0, "target_tie": 1})

    def test_only_response_to_bet_and_index_alignment(self):
        self.assertEqual(self.rows.action_no.tolist(), [21])
        row = self.rows.iloc[0]
        self.assertEqual((row.actor, row.opponent, row.hero_cards), ("p4", "p1", ("Ah", "4h")))
        self.rows.index = [42]
        scored = score_decisions(self.rows, self.lookup, progress=False)
        self.assertEqual(scored.at[42, "p_ahead"], 404 / 990)
        self.assertEqual(validate_targets(scored, self.lookup), 990)
        self.assertNotIn("label", scored)
        self.assertNotIn("opponent_cards", scored)
        scored.at[42, "target_tie"] = 1
        with self.assertRaises(AssertionError):
            validate_targets(scored, self.lookup)

    def test_hidden_cards_only_change_target(self):
        row = self.rows.iloc[0]
        original = score_observation(row, self.lookup)
        self.lookup[row.source_path, row.opponent] = ("Kc", "3s")
        changed = score_observation(row, self.lookup)
        self.assertEqual(original["target_ahead"], 0)
        self.assertEqual(changed, dict(original, target_ahead=1))

    def test_cross_folder_key_and_duplicate_protection(self):
        hands = pd.DataFrame([read_hand(DATA / p, DATA) for p in ("100/0.phh", "101/0.phh")])
        self.assertEqual(len(private_card_lookup(hands)), 12)
        with self.assertRaises(ValueError):
            private_card_lookup(pd.concat([hands, hands]))
        with self.assertRaises(ValueError):
            attach_hero_cards(self.rows.assign(hole_cards=[("As", "Ks")]), self.lookup)


if __name__ == "__main__":
    unittest.main()
