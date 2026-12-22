"""Nested recording-group CV. Run with python -m src.grouped_cv."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from src.enhanced import merge_bettor, raw_history, relative_bets, smooth_history, training_priors
from src.logistic import GRID, MODELS, TARGET, coefficients, design, fit_model, tune

DATA = Path(__file__).resolve().parents[1] / "data"
OUTPUT = DATA / "processed/grouped_cv"
KEY = ["hand_id", "action_no"]
COLUMNS = [*KEY, "family", "source_folder", "source_path", "street", "actor",
           "bettor", "hands_seen", "bets_seen", TARGET]


def load_development(data=DATA):
    """Recover only the original identifiers, strict baseline and visible game state."""
    fields = ["source_path", "source_folder", "split", "family", *KEY, "actor", "bettor",
              "opponent_player", "street_aggressor", "street", "pot", "last_wager_fraction",
              "p_ahead", "p_tie", TARGET]
    frame = pd.read_csv(data / "processed/enhanced_decisions.csv", usecols=fields,
                        dtype={"source_folder": str, "family": str})
    manifest = pd.read_csv(data / "interim/behavior_priors.csv", usecols=["family", "split"],
                           dtype={"family": str}).set_index("family")
    if (not manifest.index.is_unique or set(frame.split) != {"train", "validation", "test"} or
            not frame.family.map(manifest.split).eq(frame.split).all() or
            not frame.source_folder.str.removesuffix("b").eq(frame.family).all() or
            frame.groupby("hand_id").split.nunique().max() != 1 or frame.duplicated(KEY).any()):
        raise ValueError("Inconsistent saved partition or decision keys")
    dev = frame.loc[frame.split.isin(["train", "validation"])].copy()
    players = pd.read_csv(data / "interim/player_hands.csv", dtype={"source_folder": str})
    players = players.loc[players.source_folder.str.removesuffix("b").isin(dev.family.unique())]
    # Raw histories use earlier hands in the same folder only. No population priors here.
    history = raw_history(players)
    joined = merge_bettor(dev.drop(columns=["family", "split"]), history)
    if not joined.family.eq(dev.family.reset_index(drop=True)).all():
        raise ValueError("History assignment changed recording family")
    return joined, players


def grouped_folds(frame, players, n_splits):
    """Estimate population priors anew for each split, including inner splits."""
    family = players.source_folder.str.removesuffix("b")
    selected = players.loc[family.isin(frame.family.unique())]
    splitter = GroupKFold(n_splits=n_splits)
    for number, (fit, hold) in enumerate(splitter.split(frame, groups=frame.family), 1):
        train_ids = set(frame.iloc[fit].family)
        valid_ids = set(frame.iloc[hold].family)
        if train_ids & valid_ids:
            raise ValueError("Recording overlap")
        assignments = {g: "train" if g in train_ids else "validation"
                       for g in sorted(train_ids | valid_ids)}
        priors = training_priors(selected, assignments)
        # smooth_history excludes each training family's own data from its population prior.
        features = relative_bets(smooth_history(frame, priors))
        yield number, features.iloc[fit], features.iloc[hold]


def select_penalty(train, players, grid=GRID):
    """Choose a shared C by mean inner validation loss over the four models."""
    losses = []
    for fold, fit, hold in grouped_folds(train, players, 3):
        scores = tune(fit, hold, grid).reset_index()
        losses.append(scores.assign(inner_fold=fold, n=len(hold)))
    grid_results = pd.concat(losses, ignore_index=True)
    weighted = (grid_results.mean_loss * grid_results.n).groupby(grid_results.C).sum()
    choice = (weighted / grid_results.n.groupby(grid_results.C).sum()).idxmin()
    return float(choice), grid_results


def baseline_logit(frame):
    """Use a finite log-odds predictor even if enumeration returns zero or one."""
    p = np.clip(frame.p_ahead.to_numpy(), 1e-6, 1 - 1e-6)
    return logit(p).reshape(-1, 1)


def recalibrate(train, hold):
    """Fit intercept and slope on training outcomes, using no betting predictors."""
    model = LogisticRegression(C=np.inf, solver="lbfgs", tol=1e-9, max_iter=1000)
    model.fit(baseline_logit(train), train[TARGET])
    return model.predict_proba(baseline_logit(hold))[:, 1], model.intercept_[0], model.coef_[0, 0]


def validate_oof(dev, oof):
    names = ["baseline", "recalibrated", *MODELS]
    expected = dev[COLUMNS].sort_values(KEY).reset_index(drop=True)
    actual = oof[COLUMNS].sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, actual)
    if (oof.duplicated(KEY).any() or oof.groupby("family").fold.nunique().max() != 1 or
            oof.groupby("hand_id").fold.nunique().max() != 1 or
            not (oof[names].ge(0) & oof[names].le(1)).all().all()):
        raise ValueError("Invalid OOF probabilities, keys or groups")


def cross_validate(dev, players, grid=GRID):
    predictions, weights, searches, audit = [], [], [], []
    with threadpool_limits(limits=1):
        for fold, train, hold in grouped_folds(dev, players, 5):
            # Supply only raw history to the inner folds, never outer-fold estimates.
            raw_train = dev.loc[dev.family.isin(train.family.unique())]
            C, search = select_penalty(raw_train, players, grid)
            searches.append(search.assign(fold=fold, chosen_C=C))
            result = hold[COLUMNS].copy()
            result["fold"] = fold
            result["baseline"] = hold.p_ahead
            result["recalibrated"], intercept, slope = recalibrate(train, hold)
            models = {}
            for name, features in MODELS.items():
                models[name] = fit_model(train, features, C)
                result[name] = models[name].predict_proba(design(hold, features))[:, 1]
            weights.append(coefficients(models).assign(fold=fold, C=C))
            predictions.append(result)
            audit.append(dict(fold=fold, train_n=len(train), valid_n=len(hold),
                              train_groups=train.family.nunique(), valid_groups=hold.family.nunique(),
                              C=C, calibration_intercept=intercept, calibration_slope=slope))
            print(f"Fold {fold} complete, {len(hold)} held out, C={C:g}", flush=True)
    oof = pd.concat(predictions).sort_values(KEY).reset_index(drop=True)
    validate_oof(dev, oof)
    return {"oof": oof, "folds": pd.DataFrame(audit), "coefficients": pd.concat(weights),
            "inner_search": pd.concat(searches)}


def save_tables(tables, output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)


if __name__ == "__main__":
    tables = cross_validate(*load_development())
    save_tables(tables)
    from src.cv_analysis import report
    report(tables["oof"], tables["coefficients"], OUTPUT)
