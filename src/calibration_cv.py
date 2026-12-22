"""Generate inner predictions without ever training on the outer scoring fold."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import pandas as pd
import torch

from src.calibration import OUT, PAIRS, TASKS, pair_path, split_pair
from src.dataset import prepare
from src.sequences import DATA, KEY, load
from src.training import SEEDS, experiment


def run_pair(job):
    torch.set_num_threads(1)
    target, a, b = job
    rows, sequences = load(target)
    manifest = pd.read_csv(DATA / "interim/behavior_priors.csv", dtype={"family":str})
    dev = manifest.loc[manifest.split.isin(["train", "validation"]), "family"]
    if len(dev) != 57 or set(rows.family) != set(dev):
        raise ValueError("Expected the original development recordings")
    train, stop, refit, held = split_pair(rows, a, b)
    inner = prepare(rows, sequences, target, train, stop)
    outer = prepare(rows, sequences, target, refit, held)
    # The two directions use the same training data. Store predictions once.
    out = rows.iloc[held][KEY + ["family", "fold", target]].copy()
    out["outer"] = a + b - out.fold
    out["stop"] = rows.fold.iloc[stop[0]]
    for seed in SEEDS:
        p, best, trace = experiment(inner, outer, "GRU", seed)
        out[f"seed_{seed}"] = p
        out[f"epoch_{seed}"] = best
        print(target, a, b, seed, best, len(trace), flush=True)
    out["probability"] = out[[f"seed_{s}" for s in SEEDS]].mean(axis=1)
    path = pair_path(target, a, b)
    tmp = path.with_suffix(".tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(path)


def run(workers=5, refresh=False):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(t, a, b) for a, b in PAIRS for t in TASKS
            if refresh or not pair_path(t, a, b).exists()]
    if workers == 1:
        for job in jobs:
            run_pair(job)
    elif jobs:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            list(pool.map(run_pair, jobs))


if __name__ == "__main__":
    run()
