"""Generate reproducible conditional equity estimates for development decisions."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import pandas as pd

from src.equity import simulate
from src.multiway import KEY, OUT as MULTIWAY, development_folds
from src.ranges import OUT as RANGES, RangeModel, HOLDINGS

OUT = MULTIWAY.parent / "equity"
FOLDS = (1, 2, 3, 4, 5)
TRIALS = {"heads_up": 4096, "multiway": 8192}
SEED = 42


def decisions():
    cols = KEY + [
        "family",
        "fold",
        "actor",
        "street",
        "hero_cards",
        "board",
        "public_history",
        "active",
        "n_active",
    ]
    d = pd.read_csv(
        MULTIWAY / "decisions.csv.gz", usecols=cols, dtype={"family": str}, keep_default_na=False
    )
    folds = development_folds()
    if (
        set(d.family) != set(folds)
        or not d.family.map(folds).eq(d.fold).all()
        or d.duplicated(KEY).any()
    ):
        raise ValueError("Unexpected cohort, folds or keys")
    d = d.loc[d.street.ne("preflop")].sort_values(KEY, ignore_index=True)
    d["seed"] = np.random.default_rng(SEED).permutation(len(d))
    if not d.seed.is_unique:
        raise ValueError("Overlapping seeds")
    return d


def fold_model(fold):
    model = RangeModel.load(RANGES / f"fold_{fold}.json.gz")
    if set(model.folds) != set(FOLDS) - {fold}:
        raise ValueError("Scoring family entered range fitting")
    return model


def estimate(row, model):
    actions = row.public_history.split("|")
    ranges = model.predict(row.actor, row.hero_cards, actions)
    if set(ranges) != set(row.active.split()) - {row.actor}:
        raise ValueError("Range coverage mismatch")
    trials = TRIALS["multiway" if row.n_active > 2 else "heads_up"]
    return simulate(row.hero_cards, row.board, ranges, trials=trials, seed=int(row.seed))


def score_fold(fold):
    model = fold_model(fold)
    rows = decisions()
    rows = rows[rows.fold.eq(fold)].reset_index(drop=True)
    estimates = []
    for i, r in enumerate(rows.itertuples(index=False), 1):
        estimates.append(estimate(r, model))
        if i % 1000 == 0:
            print(f"Fold {fold} completed {i} of {len(rows)}", flush=True)
    cols = KEY + ["family", "fold", "street", "actor", "n_active", "seed"]
    frame = pd.concat([rows[cols], pd.DataFrame(estimates)], axis=1)
    frame.to_csv(OUT / f"fold_{fold}.csv.gz", index=False)
    return len(frame)


def validate(d):
    cols = KEY + ["family", "fold", "street", "actor", "n_active", "seed"]
    pd.testing.assert_frame_equal(
        d[cols].sort_values(KEY, ignore_index=True), decisions()[cols], check_dtype=False
    )
    probabilities = d[["win", "tie", "loss", "equity", "acceptance", "wider", "narrower"]]
    if not (probabilities.ge(0) & probabilities.le(1)).all().all():
        raise ValueError("Invalid estimates")
    np.testing.assert_allclose(d.win + d.tie + d.loss, 1.0, atol=1e-12)
    if not (
        (d.equity >= d.win + d.tie / d.n_active - 1e-12) & (d.equity <= d.win + 0.5 * d.tie + 1e-12)
    ).all():
        raise ValueError("Impossible tie shares")
    if not np.array_equal(d.trials, np.where(d.n_active.gt(2), TRIALS["multiway"], TRIALS["heads_up"])):
        raise ValueError("Unexpected simulation budget")
    if d.isna().any().any() or not d.mc_se.between(0, 0.5 / np.sqrt(d.trials - 1) + 1e-12).all():
        raise ValueError("Invalid simulation uncertainty")
    for model in ["wider", "narrower"]:
        if not d[model + "_ess"].between(1 - 1e-9, d.trials + 1e-9).all():
            raise ValueError("Invalid effective sample count")


def uniform_control(rebuild=False):
    """Blind to the action line. Include only the known cards and number of live seats."""
    path = OUT / "uniform.csv.gz"
    if rebuild or not path.exists():
        frame = pd.DataFrame({"holding": HOLDINGS, "probability": 1.0})
        rows = decisions()
        part = rows.loc[rows.n_active.gt(2)]
        records = []
        for r in part.itertuples(index=False):
            ranges = {seat: frame for seat in r.active.split() if seat != r.actor}
            # Disjoint seed block with the same accepted trial count as the main forecast.
            seed = int(r.seed) + len(rows)
            est = simulate(r.hero_cards, r.board, ranges, trials=TRIALS["multiway"], seed=seed)
            records.append((r.hand_id, r.action_no, est["equity"], est["mc_se"], seed))
        OUT.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(records, columns=KEY + ["uniform", "uniform_se", "uniform_seed"]).to_csv(
            path, index=False
        )
    return pd.read_csv(path)


def run(workers=5):
    OUT.mkdir(exist_ok=True, parents=True)
    if workers == 1:
        for f in FOLDS:
            score_fold(f)
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            list(pool.map(score_fold, FOLDS))
    d = pd.concat(
        [pd.read_csv(OUT / f"fold_{f}.csv.gz", dtype={"family": str}) for f in FOLDS], ignore_index=True
    )
    validate(d)
    d.sort_values(KEY).to_csv(OUT / "oof.csv.gz", index=False)
    return d


if __name__ == "__main__":
    run()
