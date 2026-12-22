"""Notebook 13b. Nested selection of GRU settings using the notebook 11 folds."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache, partial
import multiprocessing as mp

import numpy as np
import pandas as pd
import torch

from src.dataset import prepare
from src.neural_cv import FOLDS, split
from src.sequences import BET, TARGET, KEY, OUT as NEURAL, load
from src.training import DEFAULT, SEEDS, fit, logits

OUT = NEURAL.parent / "gru_optimization"
MIN_GAIN = 0.001
LONG = replace(DEFAULT, epochs=100, patience=10)
CONFIGS = {
    "original": DEFAULT,
    "extended": LONG,
    "hidden8": replace(LONG, hidden=8),
    "hidden32": replace(LONG, hidden=32),
    "dropout10": replace(LONG, dropout=.1),
    "dropout40": replace(LONG, dropout=.4),
    "lr_half": replace(LONG, lr=.0005),
}
SEARCH = {BET: tuple(CONFIGS), TARGET: ("original", "extended", "hidden8")}


@lru_cache(maxsize=2)
def development(target):
    frame, seq = load(target)
    manifest = pd.read_csv(NEURAL.parents[1] / "interim/behavior_priors.csv", dtype={"family": str})
    allowed = set(manifest.loc[manifest.split.isin(["train", "validation"]), "family"])
    if len(allowed) != 57 or set(frame.family) != allowed:
        raise ValueError("Unexpected development recordings")
    return frame, seq


@lru_cache(maxsize=1)
def inner_data(target, fold):
    frame, seq = development(target)
    inside, _ = split(frame, fold)
    return prepare(frame, seq, target, *inside)


def trial(job):
    """Fit one setting for all seeds. The outer evaluation data never enter fit."""
    torch.set_num_threads(1)
    target, fold, name = job
    train, valid = inner_data(target, fold)
    traces = []
    for seed in SEEDS:
        best, trace = fit(train, "GRU", seed, validation=valid, cfg=CONFIGS[name])
        traces.append(pd.DataFrame(trace).assign(target=target, fold=fold, candidate=name,
                      seed=seed, best=best, inner_fold=fold % 5 + 1,
                      train_n=len(train), validation_n=len(valid)))
    rows = pd.concat(traces, ignore_index=True)
    rows.to_csv(OUT / f"trial_{target}_{fold}_{name}.csv", index=False)
    print(target, fold, name, rows.groupby("seed").best.first().tolist(), flush=True)


def original_curves():
    """Reuse the original inner stopping runs. No outer predictions enter selection."""
    curves = pd.read_csv(NEURAL / "curves.csv")
    return curves.loc[curves.model.eq("GRU")].drop(
        columns=["model", "refit_n", "hold_n"]).assign(candidate="original")


def select(losses, min_gain=MIN_GAIN):
    """Choose by seed-mean inner loss. Retain the original on small gains or ties."""
    if losses.index.has_duplicates or not np.isfinite(losses).all():
        raise ValueError("Invalid candidate losses")
    winner = losses.idxmin()
    return winner if losses["original"] - losses[winner] >= min_gain else "original"


def summarize(curves, min_gain=MIN_GAIN):
    rows = []
    for target, names in SEARCH.items():
        for fold in FOLDS:
            part = curves.loc[curves.target.eq(target) & curves.fold.eq(fold)]
            best = part.loc[part.epoch.eq(part.best)]
            losses = best.pivot(index="candidate", columns="seed", values="validation_loss")
            if (set(losses.index) != set(names) or set(losses.columns) != set(SEEDS)
                    or not part.inner_fold.eq(fold % 5 + 1).all()):
                raise ValueError("Missing or misassigned inner trial")
            losses = losses.loc[list(names), list(SEEDS)]
            if losses.isna().any().any():
                raise ValueError("Missing seed")
            means = losses.mean(axis=1)
            winner = select(means, min_gain)
            table = losses.rename(columns=lambda s: f"loss_{s}").reset_index()
            table["mean_loss"] = means.to_numpy()
            table["gain"] = means["original"] - table.mean_loss
            table["selected"] = table.candidate.eq(winner)
            rows.append(table.assign(target=target, fold=fold))
    return pd.concat(rows, ignore_index=True).rename_axis(columns=None)


def refit(job, prefix="refit"):
    torch.set_num_threads(1)
    target, fold, name, epochs = job
    frame, seq = development(target)
    _, outside = split(frame, fold)
    train, held = prepare(frame, seq, target, *outside)
    output = frame.iloc[outside[1]][[*KEY, "fold", "family", target]].copy()
    output["selected"] = name
    for seed in SEEDS:
        net = fit(train, "GRU", seed, epochs=int(epochs[seed]), cfg=CONFIGS[name])
        output[f"tuned_{seed}"] = logits(net, held).sigmoid().numpy()
    output.to_csv(OUT / f"{prefix}_{target}_{fold}.csv", index=False)
    print(prefix, target, fold, name, flush=True)


def trials():
    return [(t, f, name) for t, names in SEARCH.items() for f in FOLDS
            for name in names if name != "original"]


def choose_jobs(sensitivity=False):
    curves = pd.concat([original_curves(), *(
        pd.read_csv(OUT / f"trial_{t}_{f}_{name}.csv") for t, f, name in trials()
    )], ignore_index=True)
    summary = summarize(curves, 0 if sensitivity else MIN_GAIN)
    if sensitivity:
        summary.to_csv(OUT / "selection_zero.csv", index=False)
    else:
        summary.to_csv(OUT / "selection.csv", index=False)
        curves.to_csv(OUT / "curves.csv", index=False)
    jobs = []
    for row in summary.loc[summary.selected].itertuples():
        t, f, name = row.target, row.fold, row.candidate
        chosen = curves.loc[curves.target.eq(t) & curves.fold.eq(f) & curves.candidate.eq(name)]
        jobs.append((t, f, name, chosen.groupby("seed").best.first().to_dict()))
    return jobs


def collect(prefix="refit"):
    for target in SEARCH:
        d = pd.concat([pd.read_csv(OUT / f"{prefix}_{target}_{f}.csv", dtype={"family": str})
                       for f in FOLDS], ignore_index=True)
        original = pd.read_csv(NEURAL / f"oof_{target}.csv", dtype={"family": str})
        keys = [*KEY, "fold", "family", target]
        reference = ["street", "LR_M1", "XGB3_M1", "XGB4_M1", "GRU", *[f"GRU_{s}" for s in SEEDS]]
        combined = original[keys + reference].merge(d, on=keys, how="outer", validate="one_to_one")
        forecasts = [f"tuned_{s}" for s in SEEDS]
        if combined.isna().any().any() or not combined[forecasts].apply(lambda p:p.between(0,1)).all().all():
            raise ValueError("Invalid or incomplete predictions")
        combined["tuned"] = combined[forecasts].mean(axis=1)
        unchanged = combined.loc[combined.selected.eq("original")]
        for seed in SEEDS:
            np.testing.assert_allclose(unchanged[f"GRU_{seed}"], unchanged[f"tuned_{seed}"], atol=2e-6)
        stem = "oof" if prefix == "refit" else "oof_zero"
        combined.to_csv(OUT / f"{stem}_{target}.csv", index=False)


def sensitivity_jobs():
    """Explore a zero selection margin. Reuse identical refits across both rules."""
    primary = pd.read_csv(OUT / "selection.csv")
    selected = primary.loc[primary.selected].set_index(["target", "fold"]).candidate
    extra = []
    for job in choose_jobs(sensitivity=True):
        target, fold, name, _ = job
        if selected.loc[target, fold] == name:
            source = OUT / f"refit_{target}_{fold}.csv"
            (OUT / f"zero_{target}_{fold}.csv").write_bytes(source.read_bytes())
        else:
            extra.append(job)
    return extra


def run(workers=6, sensitivity_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    def execute(dispatch):
        if not sensitivity_only:
            pd.DataFrame([dict(candidate=k, **asdict(v)) for k, v in CONFIGS.items()]).to_csv(
                OUT / "settings.csv", index=False)
            list(dispatch(trial, trials()))
            list(dispatch(refit, choose_jobs()))
            collect()
        list(dispatch(partial(refit, prefix="zero"), sensitivity_jobs()))
        collect(prefix="zero")

    if workers == 1:
        execute(map)
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            execute(pool.map)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity-only", action="store_true",
                        help="Use completed primary runs and fit only additional zero-margin choices")
    run(sensitivity_only=parser.parse_args().sensitivity_only)
