"""Public cutoffs, action bounds and development coverage for notebook 19."""

import unittest
from copy import deepcopy


from src.multiway import OUT, RAW, KEY, read_hand, extract_hand, public_decision, load
from src.multiway_audit import audit

THREE = ["p3 f", "p4 cbr 225", "p5 f", "p6 f", "p1 cc", "p2 cc", "d db 3d6h9d"]


class BettingTests(unittest.TestCase):
    def test_three_way_bet_and_intervening_fold(self):
        d, rivals = public_decision("p2", "2hKc", THREE + ["p1 cbr 170"])
        self.assertEqual((d["n_active"], d["pot"], d["to_call"]), (3, 845, 170))
        self.assertEqual((d["min_to"], d["max_to"]), (340, 9775))
        self.assertEqual(d["legal_actions"], "fold call raise")
        self.assertEqual(d["pending"], "p2 p4")
        self.assertEqual([r["still_to_act"] for r in rivals], [False, True])
        self.assertEqual([r["street_aggressor"] for r in rivals], [True, False])
        after, remaining = public_decision("p4", "KhQh", THREE + ["p1 cbr 170", "p2 f"])
        self.assertEqual(after["situation"], "facing bet")
        self.assertEqual(after["n_active"], 2)
        self.assertEqual([r["opponent"] for r in remaining], ["p1"])

    def test_preflop_and_big_blind_option(self):
        first, rivals = public_decision("p3", "AhKh", [])
        self.assertEqual((first["pot"], first["min_to"], len(rivals)), (150, 200, 5))
        bb, _ = public_decision("p2", "AhKh", ["p3 cc", "p4 f", "p5 f", "p6 f", "p1 f"])
        self.assertEqual(bb["legal_actions"], "check raise")
        self.assertEqual(bb["to_call"], 0)
        self.assertEqual(bb["min_to"], 200)

    def test_raise_reopens_action(self):
        row, _ = public_decision("p1", "8d8s", THREE + ["p1 cbr 170", "p2 cbr 550", "p4 cc"])
        self.assertEqual(row["situation"], "facing raise")
        self.assertEqual(row["min_to"], 930)
        self.assertEqual(row["to_call"], 380)
        self.assertEqual(row["committed"], 170)

    def test_all_in_stays_live_without_raise(self):
        row, others = public_decision("p2", "2hKc", THREE + ["p1 cbr 9775"])
        self.assertEqual(row["legal_actions"], "fold call")
        self.assertIsNone(row["max_to"])
        self.assertTrue(others[0]["all_in"])
        self.assertFalse(others[0]["still_to_act"])
        self.assertEqual(len(others), 2)

    def test_short_all_in(self):
        offer, _ = public_decision("p2", "2hKc", THREE + ["p1 cbr 6000"])
        self.assertTrue(offer["all_in_only"])
        self.assertEqual((offer["min_to"], offer["max_to"]), (9775, 9775))
        response, _ = public_decision("p4", "KhQh", THREE + ["p1 cbr 6000", "p2 cbr 9775"])
        self.assertEqual(response["legal_actions"], "fold call")
        self.assertEqual(response["last_full_increment"], 6000)

    def test_invalid_cutoffs(self):
        for hero, cards, actions in [
            ("p2", "AhKh", THREE),
            ("p1", "3dKh", THREE),
            ("p1", "AhKh", THREE + ["p2 cc"]),
            ("p1", "AhKh", THREE + ["d dh p3 5s7h"]),
            ("p2", "AhKh", THREE + ["p1 cbr 55"]),
            ("p1", "AhKh", THREE + ["d db 8s"]),
        ]:
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                public_decision(hero, cards, actions)


class HistoryTests(unittest.TestCase):
    def test_hidden_deals_and_future_cards(self):
        original = read_hand(RAW / "100/3.phh", RAW)
        changed = deepcopy(original)
        changed["actions"][0] = "d dh p1 4s9s"
        changed["actions"][2] = "d dh p3 8d8s"
        changed["actions"][16] = "d db Ts"
        first = extract_hand(original, "100", 1)
        second = extract_hand(changed, "100", 1)
        for table in ["decisions", "opponents"]:

            def pick(x):
                return [r for r in x[table] if r["action_no"] == 15]

            self.assertEqual(pick(first), pick(second))
        at = next(r for r in first["decisions"] if r["action_no"] == 15)
        self.assertEqual(at["board"], "3d6h9d")
        self.assertEqual(at["public_history"].split("|"), THREE + ["p1 cbr 170"])

    def test_multiway_board_tie_and_preflop_null(self):
        hand = read_hand(RAW / "100/3.phh", RAW)
        hand["actions"] = hand["actions"][:12] + [
            "d db AcKcQc",
            "p1 cc",
            "p2 cc",
            "p4 cc",
            "d db Jc",
            "p1 cc",
            "p2 cc",
            "p4 cc",
            "d db Tc",
            "p1 cc",
            "p2 cc",
            "p4 cc",
        ]
        hand["actions"][1] = "d dh p2 2hKd"
        hand["finishing_stacks"] = [10000] * 6
        rows = extract_hand(hand, "100", 1)["outcomes"]
        self.assertIsNone(rows[0]["target_ahead"])
        self.assertTrue(all(r["target_ahead"] == 0 and r["tied_for_best"] == 1 for r in rows[-3:]))

    @unittest.skipUnless((OUT / "decisions.csv.gz").exists(), "Build notebook 19 outputs first")
    def test_saved_coverage_and_prior_tasks(self):
        tables = load()
        self.assertEqual(audit(tables).matched.tolist(), [15475, 5278])
        d = tables["decisions"]
        self.assertEqual(len(d), 74575)
        m = d[d.n_active.gt(2) & d.street.ne("preflop")]
        self.assertEqual((len(m), m.hand_id.nunique()), (2777, 465))
        self.assertEqual(tables["opponents"].merge(m[KEY], on=KEY).shape[0], 5787)
        self.assertFalse(
            set(d.family) & set(["93", "72", "106", "76", "108", "99", "50", "60", "103", "114"])
        )
        self.assertFalse(d.public_history.str.contains("d dh").any())
