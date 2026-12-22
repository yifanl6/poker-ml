"""Held-out attribution and paired comparisons for the depth experiment."""

import numpy as np
import pandas as pd
from scipy.special import expit

from src.cv_analysis import improvements, metrics
from src.grouped_cv import KEY, TARGET, save_tables
from src.logistic import CATEGORIES
from src.opponent_actions import BET

SPECS = ("M1", "M2", "M3", "M4")
ALGORITHMS = ("LR", "XGB1", "XGB2", "XGB3", "XGB4")
METHODS = [f"{a}_{s}" for a in ALGORITHMS for s in SPECS]


def column_groups(names):
    """Keep dummies for one seat/street together and move missingness with its feature."""
    groups = {}
    for j, name in enumerate(names):
        raw = name.removeprefix("missingindicator_")
        key = next((c for c in CATEGORIES if raw.startswith(c + "_")), raw)
        groups.setdefault(key, []).append(j)
    return groups


def row_loss(y, p):
    q = np.clip(p.astype(float), 1e-15, 1-1e-15)
    return -np.where(y, np.log(q), np.log1p(-q))


def explain(model, outer, pred, part, target, fold, spec, depth, repeats=5):
    # XGBoost's exact TreeSHAP contributions are on the raw margin (log odds).
    phi = model.predict(outer.valid, pred_contribs=True, approx_contribs=False)
    np.testing.assert_allclose(expit(phi.sum(axis=1)), pred, atol=2e-5)
    values = part[KEY].assign(target=target, fold=fold, base_margin=phi[:, -1])
    loss = row_loss(outer.y, pred).mean()
    rng = np.random.default_rng(42 + fold)
    permutations = [rng.permutation(len(pred)) for _ in range(repeats)]
    rows = []
    x = outer.x.copy()
    for name, cols in column_groups(outer.names).items():
        values[name] = phi[:, cols].sum(axis=1)
        deltas = []
        for order in permutations:
            x[:, cols] = outer.x[order][:, cols]
            deltas.append(row_loss(outer.y, model.inplace_predict(x)).mean() - loss)
        x[:, cols] = outer.x[:, cols]
        rows.append(dict(target=target, fold=fold, spec=spec, depth=depth, n=len(pred),
                         feature=name, permutation_loss=np.mean(deltas),
                         mean_abs_shap=values[name].abs().mean()))
    return rows, values


def comparisons():
    pairs = []
    for spec in SPECS:
        pairs.extend((f"LR_{spec}", f"XGB{d}_{spec}") for d in range(1,5))
        pairs.extend((f"XGB{d}_{spec}", f"XGB{d+1}_{spec}") for d in range(1,4))
        pairs.append((f"XGB1_{spec}", f"XGB3_{spec}"))
    for alg in ALGORITHMS:
        pairs.extend((f"{alg}_{a}", f"{alg}_{b}") for a,b in zip(SPECS, SPECS[1:]))
        pairs.append((f"{alg}_M1", f"{alg}_M4"))
    return pairs


def errors(oof, target):
    groups = {"street": oof.street,
              "history": pd.cut(oof.hands_seen, [-1,0,19,49,np.inf],
                                labels=["0","1-19","20-49","50+"])}
    if target == BET:
        groups["situation"] = oof.checked_to.map({0:"first to act", 1:"checked to"})
    else:
        groups["situation"] = pd.cut(oof.last_wager_fraction, [-1,.5,1,np.inf],
                                     labels=["up to half pot","over half to pot","over pot"])
    return pd.concat([metrics(part, METHODS, target).assign(dimension=dim, level=str(level))
                      for dim, grouper in groups.items()
                      for level, part in oof.groupby(grouper, observed=True)], ignore_index=True)


def analyze(tables, output):
    results = {}
    for key, func in [("metrics", lambda d,t: metrics(d, METHODS, t)),
                      ("paired_gains", lambda d,t: improvements(d, comparisons=comparisons(), target=t)),
                      ("errors", errors)]:
        results[key] = pd.concat([func(tables["oof_"+t],t).assign(target=t)
                                  for t in [TARGET, BET]], ignore_index=True)
    imp = tables["importance_folds"].copy()
    names = ["permutation_loss","mean_abs_shap"]
    imp[names] = imp[names].mul(imp.n, axis=0)
    summary = imp.groupby(["target","spec","feature"], as_index=False)[["n",*names]].sum()
    summary[names] = summary[names].div(summary.n, axis=0)
    results["importance"] = summary
    save_tables(results, output)
    print(results["metrics"][["target","model","log_loss","brier","auc"]].to_string(index=False))
    return results
