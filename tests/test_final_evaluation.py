"""Notebook 17 uses development artifacts and synthetic input exclusively."""
import unittest

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss

from src.dataset import prepare
from src.evaluation_models import check_new_families, encode, predict
from src.evaluation_plan import BET, TARGET, TASKS, OUT, verify_plan
from src.final_evaluation import evaluate, validate_development, verified_refits
from src.probability_audit import load_forecasts
from src.sequences import load


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.plan = verify_plan()
        cls.frames = load_forecasts()

    def test_new_family_guard(self):
        plan = {"training_families":["12"], "previously_examined":["15"]}
        for folder, family in [("12",12),("12b","12"),("15","15"),("15b","15"),("17","18")]:
            with self.assertRaises(ValueError):
                check_new_families(pd.DataFrame({"source_path":[folder+"/1.phh"],"family":[family]}),plan)
        check_new_families(pd.DataFrame({"source_path":["17b/1.phh"],"family":["17"]}),plan)

    def test_fail_closed_on_bad_ids_or_forecasts(self):
        for column, value in [("family","unknown"), ("GRU",np.nan), ("fold",0)]:
            damaged = self.frames[BET].copy()
            damaged.loc[0,column] = value
            with self.assertRaises(ValueError):
                validate_development({**self.frames,BET:damaged}, self.plan)
        shifted = self.frames[TARGET].copy()
        shifted.loc[0,"action_no"] += 100
        with self.assertRaises(AssertionError):
            validate_development({**self.frames,TARGET:shifted}, self.plan)

    def test_stability_and_paired_metrics(self):
        tables = evaluate(self.frames,self.plan)
        scores = tables["scores"].set_index(["target","model"])
        for r in tables["gains"].itertuples():
            gain = scores.loc[(r.target,r.control),r.metric] - scores.loc[(r.target,"GRU"),r.metric]
            self.assertAlmostEqual(r.gain, -gain if r.metric == "auc" else gain)
        part = tables["stability"].query("dimension == 'family'")
        for (target,ref), subset in part.groupby(["target","control"]):
            self.assertEqual(len(subset),57)
            x = subset.iloc[0]
            d = self.frames[target]
            d = d[d.family.ne(x.group)]
            self.assertAlmostEqual(x.without, log_loss(d[target],d[ref])-log_loss(d[target],d.GRU))

    def test_preprocessing_agrees_with_training_pipeline(self):
        for t in TASKS:
            rows, seq = load(t)
            train = np.flatnonzero(rows.fold.ne(1))
            hold = np.flatnonzero(rows.fold.eq(1))
            _, expected = prepare(rows,seq,t,train,hold)
            from src.logistic import preprocessor
            from src.sequences import FEATURES, CONT
            from sklearn.preprocessing import StandardScaler
            tab = preprocessor(FEATURES[t]).fit(rows.iloc[train][FEATURES[t]])
            scaler = StandardScaler().fit(np.concatenate([seq[i][:,-len(CONT):] for i in train]))
            transformed = encode(rows.iloc[hold].drop(columns=t),[seq[i] for i in hold],t,tab,scaler)
            for field in ["x","events","lengths"]:
                torch.testing.assert_close(getattr(transformed,field),getattr(expected,field))
            self.assertFalse(transformed.y.any())

    @unittest.skipUnless((OUT/"refit/manifest.json").exists(),"Run the six development refits")
    def test_saved_refits_and_unlabelled_inputs(self):
        metadata = verified_refits(self.plan)
        self.assertEqual(len(metadata),6)
        for t in TASKS:
            features = self.plan["tasks"][t]["features"]
            x = pd.DataFrame([dict(street="flop", actor="p4", bettor="p2", logit_strength=.1,
                                   pot=800, p_tie=.01, last_wager_fraction=.5, checked_to=0,
                                   prior_aggressor=0, paired_board=0, max_suit_count=2)])[features]
            x = x.assign(source_path="synthetic/0.phh", family="synthetic", length=1, p_ahead=.525)
            events = np.zeros((1,len(self.plan["channels"])), dtype=np.float32)
            for key in ("board","dealer","flop"):
                events[0,self.plan["channels"].index(key)] = 1
            forecasts = predict(t,x,[events])
            self.assertNotIn(t,forecasts)
            self.assertTrue(forecasts.GRU.between(0,1).all())
            self.assertAlmostEqual(forecasts.GRU.iloc[0],forecasts.filter(regex="^GRU_").mean(axis=1).iloc[0])
