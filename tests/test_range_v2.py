"""Use synthetic Play hands and the versioned development artifact only."""

from copy import deepcopy
from random import Random
from unittest import TestCase

import numpy as np
from scipy.special import softmax

from src.play import Hand
from src.range_v2 import HEADS, Spot, card_features, design, practice_model
from src.ranges import CLASS_ID, INDEX
from src.simulation import ReviewRequest, simulate_review


def example(button=5, scale=1):
    hero = (button + 4) % 6
    h = Hand([1000 * scale] * 6, 5 * scale, 10 * scale, hero, "AcQd", button=button, rng=Random(22))
    frames = [h.view()]
    h.act("raise", 30 * scale)
    frames.append(h.view())
    h.act("call")
    frames.append(h.view())
    for _ in range(4):
        h.act("fold")
        frames.append(h.view())
    h.advance()
    frames.append(h.view())
    h.act("bet", 40 * scale)
    frames.append(h.view())
    h.act("call")
    frames.append(h.view())
    return {"frames": frames, "events": list(h.events)}


class RangeV2Tests(TestCase):
    def test_card_features(self):
        features = card_features(("3d", "6d", "2c"))
        self.assertEqual(features[INDEX[frozenset(["Ad", "Kd"])], 2], 1)
        self.assertEqual(features[INDEX[frozenset(["4c", "5h"])], 3], 0)  # Made straight
        self.assertEqual(features[INDEX[frozenset(["4c", "Jh"])], 3], 1)
        wheel = card_features(("2d", "3h", "4s"))
        self.assertEqual(wheel[INDEX[frozenset(["Ac", "9h"])], 3], 1)
        river = card_features(("2d", "3h", "4s", "Kh", "9d"))
        self.assertFalse(river[:, 2:4].any())

    def test_optimized_likelihood_matches_full_design(self):
        model = practice_model()
        for board, high, call in [
            ((), 10, 10),
            ((), 10, 0),
            ((), 25, 25),
            (("2d", "3d", "8s"), 0, 0),
            (("2d", "3d", "8s", "6c"), 50, 50),
        ]:
            spot = Spot(board, 1, high, call, 120, 0, 3, False, False, True, 10)
            x = card_features(board)
            w, b = model.heads[spot.head]
            full = design(np.tile(spot.public(), (len(x), 1)), x)
            expected = softmax(full @ w.T + b, axis=1)
            for j, name in enumerate(HEADS[spot.head]):
                p = model.likelihood(spot, name)
                np.testing.assert_allclose(
                    p, expected[:, j] if board else expected[CLASS_ID, j], atol=1e-13
                )

    def test_rotating_button_and_chip_units(self):
        m = practice_model()
        ref = m.predict_play(example(), 1)
        self.assertFalse(np.allclose(ref["p3"].probability, 1 / 1225))
        np.testing.assert_allclose(ref["p1"].probability, 1 / 1225)
        for i in range(6):
            hand = example(i, 10)
            seat = "p" + str((i + 3) % 6 + 1)
            np.testing.assert_allclose(ref["p3"].probability, m.predict_play(hand, 1)[seat].probability)

    def test_prefix_only_blocks_cards_and_preserves_range_controls(self):
        hand = example()
        m = practice_model()
        dist = m.predict_play(hand, 8)
        self.assertEqual(set(dist), {"p3"})
        self.assertEqual(len(dist["p3"]), 1081)
        self.assertAlmostEqual(dist["p3"].probability.sum(), 1.0)
        for card in hand["frames"][8]["board"] + ["Ac", "Qd"]:
            self.assertFalse(dist["p3"].holding.str.contains(card).any())
        # The move under review and later reveals have no role in range updates.
        changed = deepcopy(hand)
        changed["events"][10] = {"seat": "p4", "action": "fold", "amount": None}
        changed["frames"][-1] = {"result": {"shown": {"p3": "AsAh"}}}
        np.testing.assert_array_equal(
            dist["p3"].probability, m.predict_play(changed, 8)["p3"].probability
        )

        def run(**kw):
            return simulate_review({"hands": [hand]}, ReviewRequest(hand_number=1, cursor=8, **kw))

        uniform = run()
        trained = run(range_mode="trained")
        self.assertEqual(uniform["opponent_ranges"]["p3"]["source"], "uniform")
        self.assertEqual(trained["opponent_ranges"]["p3"]["source"], "ranges_v2")
        self.assertNotEqual(trained["equity"], uniform["equity"])
        pair = dist["p3"].holding.iloc[0]
        manual = run(range_mode="trained", ranges={"p3": {pair: 1}})
        self.assertEqual(manual["opponent_ranges"]["p3"]["source"], "manual")
        self.assertEqual(manual["opponent_ranges"]["p3"]["combinations"], 1)

    def test_bot_policy_does_not_treat_random_size_as_hand_strength(self):
        hand = example()
        model = practice_model("bots")
        estimates = model.predict_play(hand, 8)
        changed = deepcopy(hand)
        changed["events"][9]["amount"] = 30
        np.testing.assert_array_equal(
            estimates["p3"].probability, model.predict_play(changed, 8)["p3"].probability
        )
        settings = ReviewRequest(hand_number=1, cursor=8, range_mode="bots")
        result = simulate_review({"hands": [hand]}, settings)
        self.assertEqual(result["range_mode"], "bots")
        summary = result["opponent_ranges"]["p3"]
        self.assertEqual(summary["source"], "ranges_play_v1")
        self.assertEqual(summary["combinations"], 1081)
        self.assertEqual(len(summary["top_classes"]), 5)
        self.assertFalse(np.allclose(estimates["p3"].probability, 1 / 1081))
