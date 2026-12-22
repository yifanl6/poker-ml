"""Recover and verify the 30 current-hand GRUs used for notebook 15."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import pandas as pd
import torch

from src.dataset import prepare
from src.neural_cv import FOLDS, split
from src.sequences import BET, TARGET, DATA, KEY, OUT as NEURAL, load
from src.training import SEEDS, DEFAULT, fit, initialize, logits

OUT = NEURAL.parent / "interpretability"
JOBS = [(t, f) for t in (BET, TARGET) for f in FOLDS]


def recover(target, fold, refit=False):
    """Rebuild training-only preprocessing. Never choose epochs from outer scores."""
    torch.set_num_threads(1)
    rows, sequences = load(target)
    manifest = pd.read_csv(DATA / "interim/behavior_priors.csv", dtype={"family":str})
    allowed = manifest.loc[manifest.split.isin(["train","validation"]), "family"]
    if set(rows.family) != set(allowed) or len(allowed) != 57:
        raise ValueError("Unexpected development families")
    ref = pd.read_csv(NEURAL / f"oof_{target}.csv", dtype={"family":str})
    keys = [*KEY, "family", "fold", "source_path", "actor", "bettor", "street", target]
    pd.testing.assert_frame_equal(rows[keys], ref[keys], check_dtype=False)
    _, (fit_ids, ids) = split(rows, fold)
    train, hold = prepare(rows, sequences, target, fit_ids, ids)
    traces = pd.read_csv(NEURAL / "curves.csv")
    inner = traces.loc[traces.target.eq(target) & traces.fold.eq(fold) & traces.model.eq("GRU")]
    models, checks = [], []
    for seed in SEEDS:
        curve = inner.loc[inner.seed.eq(seed)]
        best = int(curve.loc[curve.validation_loss.idxmin(), "epoch"])
        if not curve.best.eq(best).all() or not curve.inner_fold.eq(fold % 5 + 1).all():
            raise ValueError("Unexpected inner stopping rule")
        path = OUT / f"{target}_{fold}_{seed}.pt"
        if refit or not path.exists():
            model = fit(train, "GRU", seed, epochs=best)
        else:
            model = initialize(train, "GRU", seed, DEFAULT)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        p = logits(model, hold).sigmoid().numpy()
        reference = ref.iloc[ids][f"GRU_{seed}"].to_numpy()
        np.testing.assert_allclose(p, reference, atol=2e-6, rtol=0)
        if refit or not path.exists():
            torch.save(model.state_dict(), path)
        checks.append(dict(target=target, fold=fold, seed=seed, epochs=best, n=len(ids),
                           max_error=np.abs(p-reference).max()))
        models.append(model.eval().requires_grad_(False))
    return rows, train, hold, fit_ids, ids, models, pd.DataFrame(checks)


def recover_job(job):
    checks = recover(*job)[-1]
    print(*job, "verified", len(checks), "seeds", flush=True)
    return checks


def run(workers=6):
    OUT.mkdir(parents=True, exist_ok=True)
    if workers == 1:
        checks = list(map(recover_job, JOBS))
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            checks = list(pool.map(recover_job, JOBS))
    pd.concat(checks).to_csv(OUT / "verification.csv", index=False)


if __name__ == "__main__":
    run()
