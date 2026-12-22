"""Unit and saved-output checks for the two current-hand GRUs."""
import unittest

import numpy as np
import pandas as pd
import torch

from src.dataset import Decisions
from src.gru_explanations import (attribute, matched_roles, permutations, predict, reference,
                                  remove, valid_mask)
from src.interpretation_report import OUT, BET, TARGET, explain_decision, read, summarize
from src.networks import GRU
from src.sequences import CHANNELS, KEY


class InputTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.models = [GRU(2, len(CHANNELS)).eval() for _ in range(2)]
        self.data = Decisions([[1.,0.],[0.,2.],[1.,1.]],
                              [torch.randn(n,len(CHANNELS)) for n in [3,1,2]], [1,0,1])

    def test_compaction_and_empty_state(self):
        d = self.data
        drop = torch.tensor([[False,True,False],[True,False,False],[True,False,False]])
        e, n = remove(d.events, d.lengths, drop)
        self.assertEqual(n.tolist(), [2,0,1])
        torch.testing.assert_close(e[0,:2], d.events[0,[0,2]])
        self.assertFalse(e[~valid_mask(e,n)].any())
        p = predict(self.models, d.x, e, n)
        expected = [m.head(torch.cat([m.context(d.x[1:2]),torch.zeros(1,16)],1)).sigmoid()
                    for m in self.models]
        self.assertAlmostEqual(p[1].item(),torch.stack(expected).mean().item(),places=6)
        e[~valid_mask(e,n)] = 99
        torch.testing.assert_close(p, predict(self.models,d.x,e,n))

    def test_integrated_gradients(self):
        d = self.data
        x0, e0 = reference(d,d)
        mask = valid_mask(d.events,d.lengths)
        torch.testing.assert_close(e0[0,0], d.events[mask].mean(0))
        self.assertFalse(e0[~mask].any())
        p = predict(self.models,d.x,d.events,d.lengths)
        tx, te, base, _, err = attribute(self.models,d,x0,e0,p)
        self.assertFalse(te[~mask].any())
        torch.testing.assert_close(base+tx.sum(1)+te.sum((1,2)),p,rtol=0,atol=.001)
        self.assertLessEqual(err.abs().max(),.001)

    def test_shuffle_respects_lengths(self):
        lengths = torch.tensor([2,3,2,3,1,1])
        for tab, seq in permutations(lengths,5,123):
            for order in (tab,seq):
                np.testing.assert_array_equal(np.sort(order), np.arange(6))
            torch.testing.assert_close(lengths,lengths[seq])

    def test_role_matching(self):
        events = torch.zeros(4,1,len(CHANNELS))
        for row,(action,role,street) in enumerate([("call","hero","turn"),("call","other","turn"),
                                                 ("bet","opponent","turn"),("bet","hero","flop")]):
            for name in (action,role,street):
                events[row,0,CHANNELS.index(name)] = 1
        d = Decisions(torch.zeros(4,2),events,[1,0,1,0])
        p = predict(self.models,d.x,d.events,d.lengths)
        exact = matched_roles(self.models,d,p,1)
        loose = matched_roles(self.models,d,p,1,exact=False)
        self.assertEqual(exact.role_alternative.tolist(), [True,True,False,False])
        self.assertEqual(loose.role_alternative.tolist(), [True,True,True,False])
        self.assertEqual(exact.changed_fraction.iloc[-1],0)


@unittest.skipUnless((OUT/"checks.csv").exists(), "Run notebook 15 for saved-output checks")
class OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {t:read(t) for t in [BET,TARGET]}

    def test_predictions_and_event_coverage(self):
        checks = pd.read_csv(OUT/"verification.csv")
        self.assertEqual(len(checks.drop_duplicates(["target","fold","seed"])),30)
        self.assertLess(checks.max_error.max(), 2e-6)
        summary = summarize(self.data)["checks"]
        self.assertEqual(summary.decisions.tolist(), [15475,5278])
        self.assertEqual(summary.events.tolist(), [158814,61321])
        self.assertEqual(summary.families.tolist(), [57,57])
        for rows,events in self.data.values():
            self.assertTrue(rows.omit_all.between(0,1).all())
            self.assertTrue(events.without.between(0,1).all())
            self.assertTrue(rows.groupby("family").fold.nunique().eq(1).all())
            seq = events.groupby(KEY).ig.sum()
            cols = ["ig_"+x for x in ["role","action","event_street","prior_pot","sizing","players_left"]]
            np.testing.assert_allclose(rows.set_index(KEY).loc[seq.index,cols].sum(axis=1),seq,atol=2e-6)

    def test_worked_example(self):
        row, _, before = explain_decision(self.data[BET],"100_0",20)
        after, _, hist = explain_decision(self.data[TARGET],"100_0",21)
        self.assertEqual(before.kind.iloc[-1],"board")
        self.assertEqual(hist.kind.iloc[-1],"bet")
        self.assertAlmostEqual(hist.wager_fraction.iloc[-1],230/520,places=6)
        self.assertAlmostEqual(row.probability,.356324,places=5)
        self.assertAlmostEqual(after.probability,.228433,places=5)
