"""Replay, visibility, packaged inference and fold reproducibility."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from src.inference import Predictor, BUNDLE, BET, TARGET, observe, before_action
from src.replay import read_hand

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/pluribus"
PUBLIC = ["p3 f", "p4 cbr 210", "p5 f", "p6 f", "p1 cc", "p2 f", "d db 7d5h9d",
          "p1 cc", "p4 cc", "d db 7c", "p1 cc", "p4 cc", "d db Qh"]


class PrefixTests(unittest.TestCase):
    def test_cutoff(self):
        prior = observe("p4","Ah4h",PUBLIC)
        facing = observe("p4",("Ah","4h"),PUBLIC+["p1 cbr 230"])
        self.assertEqual((prior.target, facing.target), (BET,TARGET))
        self.assertEqual((prior.snapshot["pot"],facing.snapshot["pot"]),(520,750))
        self.assertNotIn("last_wager_fraction",prior.snapshot)
        self.assertAlmostEqual(facing.snapshot["last_wager_fraction"],230/520)
        self.assertEqual(prior.snapshot["logit_strength"],facing.snapshot["logit_strength"])
        np.testing.assert_equal(prior.events,facing.events[:-1])

    def test_acts_second_after_check(self):
        obs = observe("p1","TcQc",PUBLIC+["p1 cc"])
        self.assertEqual(obs.target,BET)
        self.assertEqual(obs.snapshot["bettor"],"p4")
        self.assertEqual(obs.snapshot["checked_to"],1)
        self.assertEqual(obs.snapshot["prior_aggressor"],1)

    def test_bad_or_unsupported_states(self):
        for hero, cards, moves in [
            ("p4","Ah4h",PUBLIC[:6]), ("p4","Ah4h",PUBLIC[:4]+["d db 7d5h9d"]),
            ("p1","TcQc",PUBLIC), ("p4","Qh4h",PUBLIC), ("p4","AhAh",PUBLIC),
            ("p4","Ah4h",PUBLIC+["p1 cc","p4 cc"]), ("p4","Ah4h",PUBLIC+["p4 cc"]),
            ("p4","Ah4h",PUBLIC+["p1 cbr 230","p4 cc"]),
            ("p1","TcQc",PUBLIC+["p1 cbr 230","p4 cbr 650"]),
            ("p4","Ah4h",["d dh p1 TcQc"]+PUBLIC), ("p4","Ah4h",PUBLIC+["p1 sm"])]:
            with self.subTest(hero=hero,moves=moves), self.assertRaises(ValueError):
                observe(hero,cards,moves)

    def test_no_future_action_required(self):
        hand = read_hand(RAW/"100/0.phh", RAW)
        short = dict(hand, actions=hand["actions"][:19])
        self.assertEqual(before_action(short,20,"p4").target,BET)
        for number in [0,21]:
            with self.assertRaises(ValueError):
                before_action(short,number,"p4")


class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.engine = Predictor()
        cls.hand = read_hand(RAW/"100/0.phh", RAW)

    def test_hidden_and_future_actions_irrelevant(self):
        for number in (20,21):
            changed = list(self.hand["actions"][:number-1]) + ["invalid next action"]
            changed[0] = "d dh p1 ????"
            hand = dict(self.hand, actions=changed, finishing_stacks=None)
            p = self.engine.before_action(self.hand,number,"p4")
            self.assertEqual(p, self.engine.before_action(hand,number,"p4"))
            self.assertEqual(p, self.engine.forecast("p4","Ah4h",changed[6:number-1]))
            self.assertTrue(0 < p.probability < 1)

    def test_no_data_needed_at_runtime(self):
        with patch("pandas.read_csv",side_effect=AssertionError), patch("numpy.load", side_effect=AssertionError):
            second = Predictor()
            self.assertEqual(second.forecast("p4","Ah4h",PUBLIC),
                             self.engine.forecast("p4","Ah4h",PUBLIC))

    def test_batch_padding_and_state(self):
        obs = [observe("p4","Ah4h",PUBLIC[:7]),observe("p4","Ah4h",PUBLIC)]
        saved = obs[0].events.copy()
        scores = self.engine.seed_probabilities(BET,[o.snapshot for o in obs],[o.events for o in obs])
        self.assertEqual(scores.shape,(2,3))
        np.testing.assert_allclose(scores.mean(1),[self.engine.predict(o).probability for o in obs],atol=2e-6)
        np.testing.assert_equal(obs[0].events,saved)

    def test_bundle_rejects_changed_schema_or_weights(self):
        with TemporaryDirectory() as folder, ZipFile(BUNDLE) as original:
            for schema in (True,False):
                path = Path(folder)/"test.zip"
                with ZipFile(path,"w") as arc:
                    for name in original.namelist():
                        data = original.read(name)
                        if schema and name=="manifest.json":
                            meta = json.loads(data)
                            meta["channels"].reverse()
                            data = json.dumps(meta)
                        elif not schema and name.endswith(".pt"):
                            data += b"changed"
                        arc.writestr(name,data)
                with self.assertRaises(ValueError):
                    Predictor(path)

    def test_refit_example(self):
        for number, expected in [(20,.37768793), (21,.19339519)]:
            result = self.engine.before_action(self.hand, number, "p4")
            self.assertAlmostEqual(result.probability, expected, delta=2e-6)
        self.assertIsNone(self.engine.metadata["excluded_fold"])
        self.assertEqual(self.engine.metadata["calibration"],"identity")
        self.assertEqual(set(self.engine.models),{BET,TARGET})
        for models in self.engine.models.values():
            self.assertEqual(len(models),3)
            self.assertTrue(all(not m.training for m in models))
