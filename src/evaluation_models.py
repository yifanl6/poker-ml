"""Fit the locked v1 models on every development family, without scoring on training rows."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing as mp

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
import xgboost as xgb
from threadpoolctl import threadpool_limits

from src.boosting import PARAMS
from src.dataset import Decisions
from src.evaluation_plan import OUT, PLAN, TASKS, digest, verify_plan
from src.logistic import fit_model, preprocessor
from src.calibration import platt_parameters
from src.sequences import CONT, FEATURES, TARGET, load
from src.training import DEFAULT, SEEDS, fit, initialize, logits

WEIGHTS = OUT / "refit"


def encode(rows, sequences, target, tab, scaler, training=False):
    """Transform real events only. Evaluation labels are never passed to the network."""
    if len(rows) != len(sequences) or not np.array_equal(rows.length, list(map(len, sequences))):
        raise ValueError("Misaligned event sequences")
    x = tab.transform(rows[FEATURES[target]])
    if hasattr(x, "toarray"):
        x = x.toarray()
    e = np.concatenate(sequences)
    e[:, -len(CONT):] = scaler.transform(e[:, -len(CONT):])
    seqs = np.split(e, rows.length.cumsum().values[:-1])
    y = rows[target].to_numpy(copy=True) if training else np.zeros(len(rows))
    return Decisions(x, seqs, y)


def prepare_training(target, plan):
    rows, seqs = load(target)
    if set(rows.family) != set(plan["training_families"]):
        raise ValueError("Only the locked development cohort may be used for fitting")
    if list(SEEDS) != plan["seed_order"] or any(asdict(DEFAULT)[k] != v for k,v in plan["training"].items()):
        raise ValueError("GRU configuration changed")
    tab = preprocessor(FEATURES[target]).fit(rows[FEATURES[target]])
    scaler = StandardScaler().fit(np.concatenate([s[:, -len(CONT):] for s in seqs]))
    return rows, tab, scaler, encode(rows, seqs, target, tab, scaler, training=True)


def train_task(target):
    torch.set_num_threads(1)
    plan = verify_plan()
    rows, _, _, data = prepare_training(target, plan)
    records = []
    for seed, epochs in zip(SEEDS, plan["tasks"][target]["epochs"], strict=True):
        model = fit(data, "GRU", seed, epochs=epochs)
        path = WEIGHTS / f"{target}_{seed}.pt"
        torch.save(model.state_dict(), path)
        restored = initialize(data, "GRU", seed, DEFAULT)
        restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        torch.testing.assert_close(logits(model, data), logits(restored, data), atol=0, rtol=0)
        records.append(dict(target=target, seed=seed, epochs=epochs, n=len(rows),
                            families=rows.family.nunique(), file=path.name, sha256=digest(path)))
        print(target, seed, epochs, "epochs verified", flush=True)
    return records


def refit(workers=2):
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    if workers == 1:
        groups = list(map(train_task, TASKS))
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            groups = list(pool.map(train_task, TASKS))
    metadata = dict(plan=digest(PLAN), models=sum(groups, []))
    (WEIGHTS/"manifest.json").write_text(json.dumps(metadata, indent=2)+"\n")


def check_new_families(rows, plan):
    """A new name alone cannot establish provenance. Reject every known family."""
    blocked = set(plan["training_families"]) | set(plan["previously_examined"])
    folder = rows.source_path.str.split("/").str[0]
    family = rows.family.astype(str)
    if (rows.empty or rows.family.isna().any() or rows.source_path.isna().any()
            or not family.eq(folder.str.removesuffix("b")).all() or family.isin(blocked).any()):
        raise ValueError("Use only new families with consistent recording paths")


def predict(target, rows, sequences):
    """Apply fixed GRUs and development-only controls to a separate cohort."""
    torch.set_num_threads(1)
    plan = verify_plan()
    spec = plan["tasks"][target]
    check_new_families(rows, plan)
    train, tab, scaler, fitted = prepare_training(target, plan)
    held = encode(rows, sequences, target, tab, scaler)
    meta = json.loads((WEIGHTS/"manifest.json").read_text())
    if meta["plan"] != digest(PLAN):
        raise ValueError("Weights belong to a different plan")
    forecasts = {}
    for seed in SEEDS:
        record, = [r for r in meta["models"] if r["target"] == target and r["seed"] == seed]
        path = WEIGHTS / record["file"]
        if digest(path) != record["sha256"]:
            raise ValueError("Weight file changed")
        model = initialize(fitted, "GRU", seed, DEFAULT)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        forecasts[f"GRU_{seed}"] = logits(model, held).sigmoid().numpy()
    forecasts["GRU"] = np.mean(list(forecasts.values()), axis=0, dtype=float)
    with threadpool_limits(limits=1):
        features = FEATURES[target]
        logistic = fit_model(train, features, plan["logistic_C"], target=target)
        forecasts["LR_M1"] = logistic.predict_proba(rows[features])[:,1]
        depth = spec["depth"]
        tree = xgb.train(dict(PARAMS, max_depth=depth),
                         xgb.DMatrix(fitted.x.numpy(), label=fitted.y.numpy(), nthread=2),
                         num_boost_round=spec["rounds"])
        forecasts[f"XGB{depth}_M1"] = tree.predict(xgb.DMatrix(held.x.numpy(), nthread=2))
        if target == TARGET:
            from scipy.special import expit
            coef = platt_parameters(train.logit_strength.to_numpy(), train[target].to_numpy())
            forecasts["baseline"] = rows.p_ahead
            forecasts["recalibrated"] = expit(coef["intercept"] + coef["slope"]*rows.logit_strength)
    return rows.assign(**forecasts)


if __name__ == "__main__":
    refit()
