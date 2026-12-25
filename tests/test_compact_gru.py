"""Check the lightweight runtime against the independently frozen research code."""
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from src.compact_gru import CompactPredictor
from src.inference import BUNDLE, Predictor, TABLE, observe
from src.replay import replay_hand
from src.sequences import BET, TARGET, prefix


class CompactTests(TestCase):
    def test_public_encoding_and_all_six_models(self):
        actions = ["p3 f", "p4 cbr 210", "p5 f", "p6 f", "p1 cc", "p2 f", "d db 7d5h9d",
                   "p1 cc", "p4 cc", "d db 7c", "p1 cc", "p4 cc", "d db Qh"]
        compact, original = CompactPredictor(), Predictor()
        for target in (BET, TARGET):
            snapshots, events = [], []
            for length in (7, 10, 13):
                history = actions[:length] + (["p1 cbr 230"] if target == TARGET else [])
                obs = observe("p4", "Ah4h", history)
                frames = replay_hand(dict(TABLE, actions=history))
                np.testing.assert_array_equal(obs.events, prefix(frames, len(frames), "p4", "p1"))
                self.assertEqual(obs.target, target)
                snapshots.append(obs.snapshot)
                events.append(obs.events)
            args = target, snapshots, events
            np.testing.assert_allclose(compact.seed_probabilities(*args),
                                       original.seed_probabilities(*args), atol=2e-6, rtol=0)

    def test_stale_export_fails_closed(self):
        with TemporaryDirectory() as directory:
            bundle = Path(directory) / BUNDLE.name
            copyfile(BUNDLE, bundle)
            np.savez(bundle.with_suffix(".npz"), source_sha256="different")
            with self.assertRaisesRegex(ValueError, "Stale GRU"):
                CompactPredictor(bundle)
