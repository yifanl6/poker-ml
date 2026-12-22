"""Causality, group isolation, padding invariance and OOF checks for notebooks 10–12."""
import unittest
import numpy as np
import pandas as pd
import torch

from src.dataset import Decisions, loader, prepare
from src.neural_cv import split, FOLDS
from src.replay import read_hand, replay_hand
from src.sequences import (BET, TARGET, DATA, OUT, FEATURES, CHANNELS, CONT, load, prefix)
from src.training import SEEDS, MODELS, Config, initialize, experiment


class SequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = DATA / "raw/pluribus"
        cls.hand = read_hand(root / "100/0.phh", root)
        cls.frames = replay_hand(cls.hand)

    def test_cutoff_and_private_cards(self):
        before = prefix(self.frames, 20, "p4", "p1")
        after = prefix(self.frames, 21, "p4", "p1")
        np.testing.assert_array_equal(before, after[:-1])
        self.assertEqual(after[-1, CHANNELS.index("bet")], 1)
        self.assertEqual(after[-1, CHANNELS.index("opponent")], 1)
        self.assertAlmostEqual(after[-1, CHANNELS.index("wager_fraction")], 230/520)
        changed = self.hand["actions"][:19] + ["p1 cc", "p4 cc"]
        changed[0] = "d dh p1 2c3c"
        future = replay_hand(dict(self.hand, actions=changed))
        np.testing.assert_array_equal(before, prefix(future, 20, "p4", "p1"))

    def test_extracted_pairs(self):
        a, seq_a = load(BET)
        b, seq_b = load(TARGET)
        index = {(row.hand_id, row.action_no + 1): row.Index
                 for row in a.loc[a.target_bet.eq(1)].itertuples()}
        self.assertEqual(len(index), len(b))
        for r in b.itertuples():
            j = index[r.hand_id, r.action_no]
            self.assertTrue(np.array_equal(seq_b[r.Index][:-1], seq_a[j]))
            self.assertEqual(seq_b[r.Index][-1, CHANNELS.index("bet")], 1)
        for cols in FEATURES.values():
            self.assertTrue(set(cols).isdisjoint([TARGET, BET, "family", "fold", "large_loss_last"]))

    def test_family_boundary_and_scaling(self):
        frame, sequences = load(TARGET)
        for fold in FOLDS:
            (train, valid), (refit, test) = split(frame, fold)
            self.assertEqual(set(train) | set(valid), set(refit))
            self.assertFalse(set(frame.family.iloc[train]) & set(frame.family.iloc[valid]))
            self.assertFalse(set(frame.family.iloc[refit]) & set(frame.family.iloc[test]))
        fit, _ = prepare(frame, sequences, TARGET, train, valid)
        frame.loc[valid, "pot"] = 1000000
        for i in valid:
            sequences[i][:, -len(CONT):] = 1000
        other, _ = prepare(frame, sequences, TARGET, train, valid)
        torch.testing.assert_close(fit.x, other.x)
        torch.testing.assert_close(fit.events, other.events)
        real = torch.arange(fit.events.shape[1])[None, :] < fit.lengths[:, None]
        np.testing.assert_allclose(fit.events[real][:, -len(CONT):].mean(0), 0, atol=1e-5)
        self.assertEqual(fit.events[~real].count_nonzero().item(), 0)


class NetworkTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(5)
        self.d = Decisions(torch.randn(9, 3), [torch.randn(i+2, 5) for i in range(9)],
                           torch.arange(9) % 2)

    def test_random_order_preserves_real_tokens(self):
        a = self.d.shuffled(42)
        torch.testing.assert_close(a.events, self.d.shuffled(42).events)
        self.assertFalse(torch.equal(a.events, self.d.events))
        for i, n in enumerate(a.lengths):
            self.assertEqual(sorted(a.events[i, :n].tolist()), sorted(self.d.events[i, :n].tolist()))
            self.assertEqual(a.events[i, n:].count_nonzero().item(), 0)

    def test_gru_padding_and_mlp_independence(self):
        x, events, lengths, y = next(iter(loader(self.d, 9, 42)))
        for name in MODELS:
            model = initialize(self.d, name, 42, Config()).eval()
            pred = model(x, events, lengths)
            self.assertEqual(pred.shape, y.shape)
            changed = events.clone()
            changed[torch.arange(events.shape[1])[None, :] >= lengths[:, None]] = 888
            if name == "MLP":
                changed *= 0
            torch.testing.assert_close(pred, model(x, changed, lengths))
            torch.testing.assert_close(pred[:1], model(x[:1], events[:1, :2], lengths[:1]))

    def test_reproducible_refit(self):
        options = dict(inner=(self.d, self.d), outer=(self.d, self.d), name="GRU",
                       seed=42, cfg=Config(epochs=3, patience=1, batch_size=4))
        p, best, trace = experiment(**options)
        p2, best2, trace2 = experiment(**options)
        np.testing.assert_array_equal(p, p2)
        self.assertEqual((best, trace), (best2, trace2))
        self.assertEqual(best, min(trace, key=lambda r:r["validation_loss"])["epoch"])


class SavedResultsTests(unittest.TestCase):
    def test_selected_epochs(self):
        curves = pd.read_csv(OUT / "curves.csv")
        groups = curves.groupby(["target", "fold", "model", "seed"])
        self.assertEqual(groups.ngroups, len(FEATURES)*len(FOLDS)*len(MODELS)*len(SEEDS))
        for (_, fold, _, _), part in groups:
            self.assertTrue(part.inner_fold.ne(fold).all())
            best = part.loc[part.validation_loss.idxmin(), "epoch"]
            self.assertTrue(part.best.eq(best).all())
            self.assertTrue(part.epoch.max() == 50 or part.epoch.max() == best + 7)

    def test_pooled_scores_and_gains(self):
        from src.sequence_analysis import read_oof
        from sklearn.metrics import log_loss
        scores = pd.read_csv(OUT / "metrics.csv")
        gains = pd.read_csv(OUT / "paired_gains.csv")
        errors = pd.read_csv(OUT / "errors.csv")
        for target in FEATURES:
            rows = read_oof(target)
            table = scores.loc[scores.target.eq(target)].set_index("model")
            for model in table.index:
                self.assertAlmostEqual(log_loss(rows[target], rows[model]), table.at[model, "log_loss"])
            for r in gains.loc[gains.target.eq(target)].itertuples():
                delta = table.at[r.candidate, r.metric] - table.at[r.reference, r.metric]
                self.assertAlmostEqual(r.gain, delta if r.metric == "auc" else -delta)
            sizes = errors.loc[errors.target.eq(target)].groupby(["dimension","model"]).n.sum()
            self.assertTrue(sizes.eq(len(rows)).all())
