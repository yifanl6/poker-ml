"""Notebook 14. Fit a second GRU on completed player-hands with grouped validation."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import multiprocessing as mp

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from src.dataset import prepare
from src.hand_history import OUT, COLUMNS, dataset, metadata, scale_history, windows
from src.neural_cv import FOLDS, split
from src.sequences import BET, TARGET, KEY, OUT as NEURAL
from src.training import SEEDS, DEFAULT, fit, logits, initialize

ARMS = ("ordered", "shuffled", "behavior")


class PairedHands(Dataset):
    """Keep both event streams in sync under minibatch sampling."""
    def __init__(self, current, history, lengths):
        self.current = current
        self.history = torch.from_numpy(history)
        self.lengths = torch.as_tensor(lengths, dtype=torch.long)
        if len(self.history) != len(current) or len(self.lengths) != len(current):
            raise ValueError("Mismatched decision count")
        self.y = current.y

    def __getitem__(self, index):
        x, events, n, y = self.current[index]
        return x, (events, self.history[index]), (n, self.lengths[index]), y

    def __len__(self):
        return len(self.current)


class CrossHandGRU(nn.Module):
    def __init__(self, current, width=8):
        super().__init__()
        self.current = current
        self.past = nn.GRU(len(COLUMNS), width, batch_first=True)
        self.project = nn.Linear(width, current.head[0][0].out_features, bias=False)

    def forward(self, x, events, lengths):
        now, past = events
        n, k = lengths
        rows = torch.arange(len(x), device=x.device)
        live, _ = self.current.gru(now)
        prior, _ = self.past(past)
        last = prior[rows, k.clamp_min(1)-1] * (k > 0).unsqueeze(1)
        joined = torch.cat([self.current.context(x), live[rows, n-1]], dim=1)
        # Equivalent to concatenating the history before the existing hidden layer.
        layer, output = self.current.head
        z = layer[0](joined) + self.project(last)
        return output(layer[2](layer[1](z))).squeeze(-1)


def build(data, name, seed, cfg):
    current = initialize(data.current, "GRU", seed, cfg)
    # Preserve the current-hand initialization and dropout random stream.
    with torch.random.fork_rng(devices=[]):
        return CrossHandGRU(current)


@lru_cache(maxsize=1)
def fold_data(target, fold):
    rows, events, h = dataset(target)
    result = []
    for train, hold in split(rows, fold):
        current = prepare(rows, events, target, train, hold)
        values = scale_history(h, train)
        result.append((current, values, train, hold))
    return result


def paired(target, fold, arm, seed):
    _, _, h = dataset(target)
    for current, values, train, hold in fold_data(target, fold):
        yield tuple(PairedHands(d, *windows(h, values, indices, arm, seed))
                    for d, indices in zip(current, (train, hold)))


def run_job(job):
    torch.set_num_threads(1)
    target, fold, arm = job
    rows, _, _ = dataset(target)
    hold = rows.loc[rows.fold.eq(fold), KEY].copy()
    traces = []
    for seed in SEEDS:
        inner, outer = paired(target, fold, arm, seed)
        best, trace = fit(inner[0], arm, seed, validation=inner[1], factory=build)
        model = fit(outer[0], arm, seed, epochs=best, factory=build)
        hold[f"{arm}_{seed}"] = logits(model, outer[1]).sigmoid().numpy()
        traces.append(pd.DataFrame(trace).assign(target=target, fold=fold, arm=arm,
                      seed=seed, best=best, inner_fold=fold % 5 + 1, fit_n=len(inner[0]),
                      valid_n=len(inner[1]), refit_n=len(outer[0]), held_n=len(outer[1])))
        print(target, fold, arm, seed, best, flush=True)
    hold["fold"] = fold
    hold.to_csv(OUT / f"pred_{target}_{fold}_{arm}.csv", index=False)
    pd.concat(traces).to_csv(OUT / f"trace_{target}_{fold}_{arm}.csv", index=False)


def collect():
    traces = []
    for target in (BET, TARGET):
        rows, _, h = dataset(target)
        data = metadata(rows, h)
        data[target] = rows[target]
        original = pd.read_csv(NEURAL / f"oof_{target}.csv", dtype={"family": str})
        keys = KEY + ["fold", "family", "bettor", "street", target]
        cols = ["GRU", *[f"GRU_{s}" for s in SEEDS]]
        data = data.merge(original[keys+cols], on=keys, how="outer", validate="one_to_one")
        for arm in ARMS:
            pred = pd.concat([pd.read_csv(OUT / f"pred_{target}_{f}_{arm}.csv") for f in FOLDS])
            data = data.merge(pred, on=KEY+["fold"], how="outer", validate="one_to_one")
            names = [f"{arm}_{s}" for s in SEEDS]
            cols.extend(names)
            data[arm] = data[names].mean(axis=1)
            traces.extend(pd.read_csv(OUT / f"trace_{target}_{f}_{arm}.csv") for f in FOLDS)
        if (len(data) != len(rows) or data.duplicated(KEY).any()
                or not (data[cols].ge(0) & data[cols].le(1)).all().all()):
            raise ValueError("Incomplete or misaligned out-of-fold predictions")
        data.to_csv(OUT / f"oof_{target}.csv", index=False)
    pd.concat(traces, ignore_index=True).to_csv(OUT / "curves.csv", index=False)


def run(workers=6, resume=False):
    OUT.mkdir(exist_ok=True, parents=True)
    jobs = [(t, f, a) for t in (BET, TARGET) for f in FOLDS for a in ARMS]
    if resume:
        jobs = [(t,f,a) for t,f,a in jobs if not all(
            (OUT / f"{kind}_{t}_{f}_{a}.csv").exists() for kind in ("trace","pred"))]
    if workers == 1:
        for job in jobs:
            run_job(job)
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            list(pool.map(run_job, jobs))
    collect()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    run(resume=parser.parse_args().resume)
