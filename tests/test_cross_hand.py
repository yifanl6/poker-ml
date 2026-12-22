"""Temporal, masking, matching and scoring checks for notebook 14."""
import unittest
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score

from src.hand_history import (OUT, COLUMNS, SCALE, BEHAVIOR, WINDOW, dataset,
                              metadata, history_index, windows, scale_history)
from src.cross_hand import ARMS, PairedHands, build
from src.cross_hand_analysis import load_results, reference_rows, paired_gap, loss_control
from src.neural_cv import split
from src.sequences import BET, TARGET
from src.dataset import Decisions, loader
from src.training import DEFAULT, SEEDS, initialize, fit, logits, Config


class HistoryTests(unittest.TestCase):
    def test_rotating_player_and_loss(self):
        rows, _, h = dataset(BET)
        i = rows.index[rows.hand_id.eq("100_39") & rows.action_no.eq(15)][0]
        previous = h.previous(i)
        self.assertEqual(previous.hand.tolist(), list(range(19, 39)))
        self.assertTrue(previous.player.eq("MrBlue").all())
        self.assertEqual(previous.seat.nunique(), 6)
        self.assertEqual(previous.iloc[-1].seat, "p5")
        self.assertEqual(rows.iloc[i].bettor, "p4")
        self.assertAlmostEqual(previous.iloc[-1].profit_bb, -34.31)
        self.assertEqual(previous.iloc[-1].loss_10, 1)
        self.assertEqual(previous.iloc[-1].win_10, 0)

    def test_all_boundaries(self):
        for target in (BET, TARGET):
            rows, _, h = dataset(target)
            np.testing.assert_array_equal(h.lengths, np.minimum(rows.hands_seen, WINDOW))
            self.assertEqual(len(h.players), 48876)
            current = h.players.iloc[h.current]
            self.assertEqual(current.source_folder.nunique(), 78)
            np.testing.assert_array_equal(current.seat, rows.bettor)
            md = metadata(rows, h)
            np.testing.assert_array_equal(md.history_length.eq(0), md.last_profit_bb.isna())
            for col in ("source_folder","player"):
                v = h.players[col].to_numpy()
                np.testing.assert_array_equal(v[h.indices[h.indices >= 0]], np.repeat(v[h.current], h.lengths))
            ok = h.indices >= 0
            ids, positions = np.where(ok)
            numbers = h.players.hand.to_numpy()
            np.testing.assert_array_equal(numbers[h.indices[ok]],
                                          numbers[h.current[ids]] - h.lengths[ids] + positions)

    def test_future_and_held_out_data(self):
        rows, _, h = dataset(BET)
        i = rows.index[rows.hand_id.eq("100_39") & rows.action_no.eq(15)][0]
        fold = rows.iloc[i].fold
        train, held = split(rows, fold)[1]
        changed = h.players.copy()
        future = changed.family.eq(rows.iloc[i].family) & changed.hand.ge(39)
        changed.loc[future, ["profit_bb", "bet_sum", "aggressive"]] = 999
        isolated = history_index(rows.iloc[[i]], changed)
        pd.testing.assert_frame_equal(h.previous(i), isolated.previous(0))
        values = scale_history(h, train)
        from dataclasses import replace
        other = scale_history(replace(h, players=changed), train)
        np.testing.assert_array_equal(values[h.indices[train][h.indices[train]>=0]],
                                      other[h.indices[train][h.indices[train]>=0]])
        np.testing.assert_array_equal(values[h.indices[i]], other[h.indices[i]])
        used = np.unique(h.indices[train])
        np.testing.assert_allclose(values[used[used >= 0]][:,SCALE].mean(0, dtype=float), 0, atol=1e-6)

    def test_shuffle_and_mask(self):
        rows, _, h = dataset(BET)
        ids = np.arange(400)
        values = h.players[COLUMNS].to_numpy(dtype=np.float32)
        full, k = windows(h, values, ids, "ordered", 42)
        shuffled, k2 = windows(h, values, ids, "shuffled", 42)
        masked, _ = windows(h, values, ids, "behavior", 42)
        np.testing.assert_array_equal(shuffled, windows(h, values, ids, "shuffled", 42)[0])
        np.testing.assert_array_equal(k, k2)
        self.assertFalse(np.array_equal(full, shuffled))
        np.testing.assert_array_equal(masked[:,:,:len(BEHAVIOR)], full[:,:,:len(BEHAVIOR)])
        self.assertEqual(np.count_nonzero(masked[:,:,len(BEHAVIOR):]), 0)
        repeated = {}
        for i, size in enumerate(k):
            self.assertCountEqual(list(map(tuple, full[i,:size])), list(map(tuple, shuffled[i,:size])))
            self.assertEqual(np.count_nonzero(shuffled[i,size:]), 0)
            np.testing.assert_array_equal(shuffled[i], repeated.setdefault(h.current[ids[i]], shuffled[i]))

    def test_matching_uses_same_opponent_and_folder(self):
        d = pd.DataFrame({"source_folder":["a","a","a","b","b"],"family":["1"]*3+["2"]*2,
                          "player":["x","x","y","x","y"],
                          "outcome":["large loss","other","other","large loss","other"],
                          BET:[1,0,1,0,1], "GRU":[.7,.2,.5,.1,.9]})
        result = paired_gap(d, BET, "large loss", 100)
        self.assertEqual(result["eligible"], 2)
        self.assertEqual(result["matched"], 1)
        self.assertAlmostEqual(result["raw"], 1)
        self.assertAlmostEqual(result["residual"], .5)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(23)
        current = Decisions(torch.randn(6,4), [torch.randn(3,7) for _ in range(6)], torch.arange(6)%2)
        self.data = PairedHands(current, torch.randn(6,20,len(COLUMNS)).numpy(), [0,0,1,8,13,20])

    def test_no_history_and_padding(self):
        model = build(self.data, "ordered", 42, DEFAULT).eval()
        base = initialize(self.data.current, "GRU", 42, DEFAULT).eval()
        x, events, lengths, y = next(iter(loader(self.data, 6, 42)))
        pred = model(x, events, lengths)
        torch.testing.assert_close(pred[:2], base(x, events[0], lengths[0])[:2])
        altered = events[1].clone()
        altered[torch.arange(20)[None,:] >= lengths[1][:,None]] = 123
        torch.testing.assert_close(pred, model(x,(events[0],altered),lengths))
        pred.sum().backward()
        self.assertGreater(model.past.weight_ih_l0.grad.abs().sum().item(), 0)
        self.assertGreater(model.current.gru.weight_ih_l0.grad.abs().sum().item(), 0)

    def test_seeded_fit(self):
        def predict():
            model = fit(self.data,"ordered",123,epochs=2,cfg=Config(batch_size=3),factory=build)
            return logits(model, self.data)
        torch.testing.assert_close(predict(), predict())


class ResultTests(unittest.TestCase):
    def test_validation(self):
        traces = pd.read_csv(OUT / "curves.csv")
        groups = traces.groupby(["target","fold","arm","seed"])
        self.assertEqual(groups.ngroups, 90)
        for (t, fold, arm, seed), part in groups:
            self.assertIn(arm, ARMS)
            self.assertIn(seed, SEEDS)
            self.assertTrue(part.inner_fold.eq(fold%5 + 1).all())
            frame = dataset(t)[0]
            self.assertTrue(part.held_n.eq(frame.fold.eq(fold).sum()).all())
            self.assertTrue(part.valid_n.eq(frame.fold.eq(fold%5+1).sum()).all())
            self.assertTrue((part.refit_n == part.fit_n + part.valid_n).all())
            self.assertTrue((part.refit_n + part.held_n == len(frame)).all())
            best = part.loc[part.validation_loss.idxmin(),"epoch"]
            self.assertTrue(part.best.eq(best).all())
            self.assertEqual(part.epoch.max(),min(DEFAULT.epochs, best + DEFAULT.patience))

    def test_metrics_and_intervals(self):
        scores = pd.read_csv(OUT / "metrics.csv")
        gains = pd.read_csv(OUT / "gains.csv")
        errors = pd.read_csv(OUT / "errors.csv")
        for t in (BET,TARGET):
            frame = load_results(t)
            self.assertEqual(frame.family.nunique(), 57)
            self.assertEqual(len(frame), len(reference_rows(t)))
            table = scores.loc[scores.target.eq(t)].set_index("model")
            for model in ["GRU", *ARMS]:
                for metric, fn in [("log_loss",log_loss),("brier",brier_score_loss),("auc",roc_auc_score)]:
                    self.assertAlmostEqual(table.at[model,metric], fn(frame[t], frame[model]))
            for r in gains.loc[gains.target.eq(t)].itertuples():
                delta = table.at[r.candidate,r.metric] - table.at[r.reference,r.metric]
                self.assertAlmostEqual(r.gain, delta if r.metric == "auc" else -delta)
            self.assertTrue(errors.loc[errors.target.eq(t)].groupby(["model","dimension"]).n.sum().eq(len(frame)).all())

    def test_outcome_results(self):
        results = pd.read_csv(OUT / "outcome_gaps.csv")
        human = results.loc[results.population.eq("Human") & results.unit.eq("first")]
        self.assertEqual(len(human),4)
        for metric in ["raw","residual"]:
            self.assertTrue(human[metric+"_adj_low"].le(human[metric+"_low"]).all())
            self.assertTrue(human[metric+"_adj_high"].ge(human[metric+"_high"]).all())
        np.testing.assert_allclose(human.raw-human.predicted_gap, human.residual)
        self.assertEqual(set(human.loc[human.outcome.eq("large loss"), "matched"]), {128,75})
