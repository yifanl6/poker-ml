import unittest
from pathlib import Path

from src.replay import SEATS, decisions, parse_action, read_hand, replay, settle

DATA = Path(__file__).resolve().parents[1] / "data/raw/pluribus"


def load(relative_path):
    return read_hand(DATA / relative_path, DATA)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.hand = load("100/0.phh")
        self.frames = replay(self.hand)

    def test_dealing_and_blinds(self):
        start = self.frames[0].state
        self.assertEqual(start.pot, 150)
        self.assertEqual(start.stacks[:2], (9950, 9900))
        self.assertEqual(start.holes, ((),) * 6)
        self.assertEqual(self.frames[1].state.holes[0], ("Tc", "Qc"))
        self.assertEqual(self.frames[6].state.active, SEATS)
        self.assertNotIn("p3", self.frames[7].state.active)

    def test_raise_and_discounted_call(self):
        raised = self.frames[8].state
        self.assertEqual(raised.pot, 360)
        self.assertEqual(raised.last_raiser, "p4")
        self.assertAlmostEqual(raised.last_wager.pot_fraction, 110 / 250)
        self.assertEqual(raised.to_call("p1"), 160)
        called = self.frames[11].state
        self.assertEqual(called.pot, 520)
        self.assertEqual(called.stacks[0], 9790)
        self.assertEqual(called.contributions, (210, 100, 0, 210, 0, 0))

    def test_streets_and_settlement(self):
        flop = self.frames[13].state
        self.assertEqual(flop.board, ("7d", "5h", "9d"))
        self.assertEqual(flop.contributions, (0,) * 6)
        self.assertEqual(flop.pot, 520)
        self.assertIsNone(flop.street_aggressor)
        self.assertEqual(flop.last_raiser, "p4")
        self.assertEqual(self.frames[14].kind, "check")
        end = self.frames[-1].state
        self.assertEqual(end.active, ("p1",))
        self.assertEqual(end.pot, 750)
        self.assertEqual(end.last_wager.pot_fraction, 230 / 520)
        self.assertEqual(settle(self.hand, end).stacks[0], 10310)
        self.assertEqual(settle(self.hand, end).pot, 0)

    def test_decision_uses_only_prior_information(self):
        rows = list(decisions(self.hand, self.frames))
        row = rows[1]
        self.assertEqual((row["action_no"], row["actor"], row["label"]), (8, "p4", "raise"))
        self.assertEqual(row["pot"], 150)
        self.assertEqual(row["hole_cards"], ("Ah", "4h"))
        self.assertEqual(row["board"], ())
        self.assertIsNone(row["last_raiser"])
        self.assertNotIn("holes", row)
        self.assertNotIn("finishing_stacks", row)
        alternate = dict(self.hand, actions=self.hand["actions"][:7] + ["p4 f"])
        other = list(decisions(alternate, replay(alternate)))[-1]
        self.assertEqual(dict(row, label="fold"), other)

    def test_all_in_show_before_runout(self):
        hand = load("78/57.phh")
        frames = replay(hand)
        end = frames[-1].state
        self.assertEqual(end.shown, ("p2", "p6"))
        self.assertEqual(end.board, ("7h", "Ts", "8c", "6s", "Qh"))
        self.assertEqual(end.pot, 20050)
        self.assertEqual(end.stacks[1], 0)
        self.assertEqual(end.stacks[5], 0)
        self.assertEqual(list(decisions(hand, frames))[-1]["label"], "call")

    def test_muck_and_unknown_actions(self):
        end = replay(load("61/137.phh"))[-1]
        self.assertEqual(end.kind, "muck")
        self.assertEqual(end.state.active, ("p2",))
        with self.assertRaises(ValueError):
            parse_action("p3 unknown")

    def test_whole_dataset(self):
        paths = sorted(DATA.rglob("*.phh"))
        self.assertEqual(len(paths), 10_000)
        count = 0
        for path in paths:
            hand = read_hand(path, DATA)
            frames = replay(hand)
            self.assertEqual(len(frames), len(hand["actions"]) + 1)
            for frame in frames:
                state = frame.state
                self.assertEqual(sum(state.stacks) + state.pot, 60_000)
                self.assertGreaterEqual(min(state.stacks), 0)
            settle(hand, frames[-1].state)
            count += sum(1 for _ in decisions(hand, frames))
        self.assertEqual(count, 91_356)


if __name__ == "__main__":
    unittest.main()
