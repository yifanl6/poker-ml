"""Run with python -m src.neural_cv. Each outer fold uses a different inner holdout."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch

from src.dataset import prepare
from src.sequences import OUT, TARGET, BET, FEATURES, load, verify
from src.training import MODELS, SEEDS, experiment

FOLDS = (1, 2, 3, 4, 5)
BASELINES = ["LR_M1", "XGB3_M1", "XGB4_M1"]


def split(frame, fold):
    if set(frame.fold) != set(FOLDS) or not frame.groupby("family").fold.nunique().eq(1).all():
        raise ValueError("Invalid recording assignments")
    ids = frame.fold.to_numpy()
    inner_fold = fold % len(FOLDS) + 1
    train = np.flatnonzero((ids != fold) & (ids != inner_fold))
    valid = np.flatnonzero(ids == inner_fold)
    return (train, valid), (np.flatnonzero(ids != fold), np.flatnonzero(ids == fold))


def run_fold(job):
    torch.set_num_threads(1)
    target, fold = job
    frame, seq = load(target)
    inside, outside = split(frame, fold)
    inner = prepare(frame, seq, target, *inside)
    outer = prepare(frame, seq, target, *outside)
    predictions = frame.iloc[outside[1]][["hand_id", "action_no", "fold"]].copy()
    traces = []
    for seed in SEEDS:
        for name in MODELS:
            p, best, history = experiment(inner, outer, name, seed)
            predictions[f"{name}_{seed}"] = p
            traces.append(pd.DataFrame(history).assign(target=target, fold=fold, model=name,
                          seed=seed, best=best, inner_fold=fold % 5 + 1,
                          train_n=len(inside[0]), validation_n=len(inside[1]),
                          refit_n=len(outside[0]), hold_n=len(outside[1])))
            print(target, fold, seed, name, best, flush=True)
    predictions.to_csv(OUT / f"pred_{target}_{fold}.csv", index=False)
    pd.concat(traces).to_csv(OUT / f"trace_{target}_{fold}.csv", index=False)


def collect():
    curves = []
    for target in FEATURES:
        frame, _ = load(target)
        ref = verify(frame, target)
        pred = pd.concat([pd.read_csv(OUT / f"pred_{target}_{f}.csv") for f in FOLDS])
        keys = ["hand_id", "action_no", "fold"]
        combined = frame.join(ref[BASELINES]).merge(pred, on=keys, how="left", validate="one_to_one")
        for name in MODELS:
            cols = [f"{name}_{seed}" for seed in SEEDS]
            if not (combined[cols].ge(0) & combined[cols].le(1)).all().all():
                raise ValueError("Incomplete out-of-fold predictions")
            combined[name] = combined[cols].mean(axis=1)
        combined.to_csv(OUT / f"oof_{target}.csv", index=False)
        curves.extend(pd.read_csv(OUT / f"trace_{target}_{f}.csv") for f in FOLDS)
    pd.concat(curves).to_csv(OUT / "curves.csv", index=False)


def run(workers=5):
    jobs = [(target, f) for target in (BET, TARGET) for f in FOLDS]
    if workers == 1:
        for job in jobs:
            run_fold(job)
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            list(pool.map(run_fold, jobs))
    collect()


if __name__ == "__main__":
    run()
