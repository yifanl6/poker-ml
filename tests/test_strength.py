import unittest
from pathlib import Path

import eval7

from src.strength import (
    actual_result, card_strings, hand_score, hand_strength, opponent_hands,
    read_hand, showdown_equity, training_rows,
)

DATA = Path(__file__).resolve().parents[1] / "data/raw/pluribus"
HERO = ("Tc", "Qc")
RIVER = ("7d", "5h", "9d", "7c", "Qh")


class StrengthTests(unittest.TestCase):
    def test_combinations(self):
        for size, count in [(0, 1225), (3, 1081), (4, 1035), (5, 990)]:
            board = RIVER[:size]
            hands = list(opponent_hands(HERO, board))
            self.assertEqual(len(hands), count)
            self.assertEqual(len({frozenset(h) for h in hands}), count)
            self.assertTrue(all(set(h).isdisjoint(HERO + board) for h in hands))

    def test_input_formats_and_errors(self):
        self.assertEqual(card_strings([eval7.Card("Tc"), eval7.Card("Qc")]), HERO)
        self.assertEqual(hand_score(HERO, RIVER), hand_score("TcQc", "7d5h9d7cQh"))
        for board in ("", "Tc8d2c", "7s7s8d", "7d9c"):
            with self.assertRaises(ValueError):
                hand_strength(HERO, board)
        with self.assertRaises(ValueError):
            actual_result(HERO, RIVER, "Tc8c")
        with self.assertRaises(ValueError):
            actual_result(HERO, RIVER, "7d8c")

    def test_river_counts_and_ties(self):
        stats = hand_strength(HERO, RIVER)
        self.assertEqual((stats["wins"], stats["ties"], stats["losses"]), (832, 6, 152))
        self.assertEqual(stats["p_ahead"], 832 / 990)
        self.assertEqual(stats["strength"], 835 / 990)
        self.assertEqual(showdown_equity(HERO, RIVER), stats["strength"])
        self.assertEqual(actual_result(HERO, RIVER, "Ah4h"), "ahead")
        self.assertEqual(actual_result(HERO, RIVER, "QdTs"), "tie")
        royal = "AsKsQsJsTs"
        self.assertEqual(hand_strength(HERO, royal)["p_ahead"], 0)
        self.assertEqual(showdown_equity(HERO, royal), 0.5)

    def test_equity_uses_future_cards(self):
        # All four aces with the best kicker can never be beaten here.
        self.assertEqual(showdown_equity("AcKc", "AhAdAs2c"), 1)
        exact = showdown_equity(HERO, RIVER[:3])
        self.assertNotAlmostEqual(exact, hand_strength(HERO, RIVER[:3])["strength"])
        estimate = showdown_equity(HERO, RIVER[:3], trials=20_000, seed=12)
        self.assertAlmostEqual(exact, estimate, delta=0.02)
        self.assertEqual(showdown_equity(HERO, trials=500), showdown_equity(HERO, trials=500))
        with self.assertRaises(ValueError):
            showdown_equity(HERO)

    def test_no_hidden_or_future_cards_in_features(self):
        hand = read_hand(DATA / "100/0.phh", DATA)
        rows = list(training_rows(hand))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["action_no"], 14)
        self.assertEqual(rows[0]["target_result"], "behind")
        self.assertEqual(rows[0]["board"], RIVER[:3])
        self.assertNotIn("label", rows[0])
        self.assertNotIn("Ah", str(rows[0]))
        self.assertNotIn("Qh", str(rows[0]))
        # Change the opponent from ace high to jack high on the flop.
        altered = dict(hand, actions=[a.replace("Ah4h", "Jh2h") for a in hand["actions"]])
        changed = next(training_rows(altered))
        self.assertEqual(dict(rows[0], target_result="ahead", target_ahead=1), changed)

    def test_multiway_and_folds(self):
        hand = read_hand(DATA / "100/38.phh", DATA)
        rows = list(training_rows(hand))
        first = [r for r in rows if r["action_no"] == 14]
        self.assertEqual({r["opponent"] for r in first}, {"p4", "p5"})
        self.assertEqual(first[0]["p_ahead"], first[1]["p_ahead"])
        self.assertTrue(all(r["opponent"] != "p4" for r in rows if r["action_no"] > 18))
        for row in rows:
            self.assertNotEqual(row["opponent"], row["actor"])
            self.assertIn(row["opponent"], row["active"])


if __name__ == "__main__":
    unittest.main()
