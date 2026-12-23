import unittest
import numpy as np

from src.multiway import public_response, MOVES, KEY
from src.sizing import candidates, inputs, support, SizingModel
from src.sizing_cv import fold_model, read, decisions

FLOP = ["p3 f", "p4 cbr 225", "p5 f", "p6 f", "p1 cc", "p2 cc", "d db 3d6h9d"]
BET = FLOP + ["p1 cbr 170"]


class SizingTests(unittest.TestCase):
    def test_rounding_caps_and_raises(self):
        self.assertEqual(list(candidates(public_response(FLOP)[0]))[:3], [100, 169, 338])
        choices = candidates(public_response(BET)[0])
        self.assertAlmostEqual(choices[678], 508 / 1015)
        self.assertEqual(min(choices), 340)
        self.assertEqual(max(choices), 9775)
        self.assertEqual(list(candidates(public_response(FLOP + ["p1 cbr 6000"])[0])), [9775])
        self.assertEqual(candidates(public_response(FLOP + ["p1 cbr 9775"])[0]), {})
        with self.assertRaises(ValueError):
            candidates(public_response([])[0])

    def test_control_invariant(self):
        for prefix, seat, amounts in [(FLOP, "p1", [170, 550, 6000]), (BET, "p2", [340, 600, 6000])]:
            variants = [inputs(public_response(prefix + [f"{seat} cbr {n}"])[0]) for n in amounts]
            self.assertEqual(variants[0][0], variants[1][0])
            self.assertEqual(variants[1][0], variants[2][0])
            self.assertNotEqual(variants[0][1], variants[1][1])

    def test_support(self):
        s = [(0.4, i, i % 10) for i in range(30)] + [(0.6, 0, 0)]
        self.assertEqual(support(s, 0.5), dict(hands=30, families=10, support="covered"))
        self.assertEqual(support(s, 0.58)["support"], "sparse")
        self.assertEqual(support(s, 0.61)["support"], "outside")
        self.assertEqual(support([], 1.0)["support"], "outside")

    def test_replay(self):
        d = read().merge(decisions()[KEY + ["public_history"]], on=KEY, validate="one_to_one")
        self.assertEqual(len(d), 6739)
        self.assertEqual(set(SizingModel.load().folds), set(d.fold))
        for f, part in d.groupby("fold"):
            model = fold_model(f)
            self.assertFalse(set(part.family) & {fam for v in model.samples.values() for _, _, fam in v})
            for r in part.itertuples():
                q = model.predict(r.public_history.split("|"))
                self.assertEqual(q["actor"], r.actor)
                self.assertEqual(q["support"], r.support)
                for name in ["control", "sized"]:
                    np.testing.assert_allclose(
                        [q[name][a] for a in MOVES],
                        [getattr(r, name + "_" + a) for a in MOVES],
                        atol=1e-12,
                    )
