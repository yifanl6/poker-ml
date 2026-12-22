"""Two probability targets, four matched specifications and frozen recording folds."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from src.enhanced import relative_bets, smooth_history, training_priors
from src.grouped_cv import KEY, OUTPUT, TARGET, baseline_logit, load_development, save_tables
from src.logistic import D, F, H, design, fit_model, preprocessor
from src.logit_m1 import LOGIT_B, frozen_folds
from src.opponent_actions import ACTION_B, BET, DEST, action_frame

OUT = OUTPUT.parent / "xgboost"
DEPTHS = (3, 1, 2, 4)
ROUNDS = 600
PATIENCE = 30
PARAMS = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
              eta=.05, min_child_weight=10, subsample=.85, colsample_bytree=.85,
              reg_lambda=5, seed=42, nthread=2)
PREBET_D = ["size_change", "loss_x_checked", "agg_x_checked", "vpip_change_smoothed",
            "aggression_change_smoothed", "profit_momentum"]


def specs(target):
    base, extra = (LOGIT_B, D) if target == TARGET else (ACTION_B, PREBET_D)
    return {"M1": base, "M2": base + H, "M3": base + H + F, "M4": base + H + F + extra}


def datasets():
    dev, players = load_development()
    response, penalties = frozen_folds(dev)
    response["logit_strength"] = baseline_logit(response).ravel()
    action = action_frame(players, response.groupby("family").fold.first())
    previous = pd.read_csv(DEST / "probabilities.csv", dtype={"family": str})
    for frame, number, target in [(response, "response_no", TARGET), (action, "opportunity_no", BET)]:
        cols = ["hand_id", number, "family", "fold", target]
        expected = previous.dropna(subset=[number])[cols].rename(columns={number:"action_no"})
        actual = frame[expected.columns]
        pd.testing.assert_frame_equal(expected.sort_values(KEY, ignore_index=True),
                                      actual.sort_values(KEY, ignore_index=True), check_dtype=False)
        if frame.duplicated(KEY).any() or frame.groupby("family").fold.nunique().max() != 1:
            raise ValueError("Invalid prediction keys or family split")
    return {TARGET: response, BET: action}, players, penalties


def fold_features(frame, players, validation_ids, target):
    """Only families in frame may contribute priors. Exclude held-out and own family."""
    ids = set(frame.family)
    if not validation_ids < ids or not validation_ids:
        raise ValueError("Missing fitting or validation family")
    split = {g: "validation" if g in validation_ids else "train" for g in sorted(ids)}
    pool = players.loc[players.source_folder.str.removesuffix("b").isin(ids)]
    result = smooth_history(frame, training_priors(pool, split))
    if target == TARGET:
        result = relative_bets(result)
    else:
        result["size_change"] = result.mean_bet_20_smoothed - result.avg_bet_prior_smoothed
        result["loss_x_checked"] = result.last_loss_probability * result.checked_to
        result["agg_x_checked"] = result.agg_rate_prior_smoothed * result.checked_to
    return result.loc[result.split.eq("train")], result.loc[result.split.eq("validation")]


def inner_partitions(outer_train, players, target):
    splitter = GroupKFold(n_splits=3)
    for _, valid in splitter.split(outer_train, groups=outer_train.family):
        held = set(outer_train.iloc[valid].family)
        yield fold_features(outer_train, players, held, target)


@dataclass
class Matrices:
    train: xgb.DMatrix
    valid: xgb.DMatrix
    x: np.ndarray
    y: np.ndarray
    names: list


def encode(train, valid, target, columns):
    prep = preprocessor(columns)
    a = prep.fit_transform(design(train, columns))
    b = prep.transform(design(valid, columns))
    if hasattr(a, "toarray"):
        a, b = a.toarray(), b.toarray()
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    y = valid[target].to_numpy()
    return Matrices(xgb.DMatrix(a, label=train[target], nthread=2),
                    xgb.DMatrix(b, label=y, nthread=2), b, y,
                    list(prep.get_feature_names_out()))


def early_stop(inner, depth):
    """Use the median of three one-based best rounds for the outer refit."""
    curves, best = [], []
    for i, data in enumerate(inner, 1):
        history = {}
        model = xgb.train(dict(PARAMS, max_depth=depth), data.train, num_boost_round=ROUNDS,
                          evals=[(data.train, "train"), (data.valid, "validation")],
                          early_stopping_rounds=PATIENCE, evals_result=history, verbose_eval=False)
        count = model.best_iteration + 1
        best.append(count)
        curves.append(pd.DataFrame(dict(inner=i, best=count,
                                        iteration=np.arange(1, len(history["train"]["logloss"]) + 1),
                                        train_loss=history["train"]["logloss"],
                                        validation_loss=history["validation"]["logloss"])))
    return int(np.median(best)), pd.concat(curves, ignore_index=True)


def prepare(target, frame, players, penalties):
    prepared = []
    for fold, C in penalties.items():
        ids = set(frame.loc[frame.fold.eq(fold), "family"])
        train, valid = fold_features(frame, players, ids, target)
        inner = list(inner_partitions(frame.loc[frame.fold.ne(fold)], players, target))
        keys = [*KEY, "source_path", "family", "fold", "street", "hands_seen", "actor", "bettor",
                target, "checked_to" if target == BET else "last_wager_fraction"]
        part = valid[keys].copy()
        matrices = {}
        for spec, cols in specs(target).items():
            lr = fit_model(train, cols, C, target=target)
            part["LR_" + spec] = lr.predict_proba(design(valid, cols))[:, 1]
            matrices[spec] = (encode(train, valid, target, cols),
                              [encode(a, b, target, cols) for a, b in inner])
        prepared.append((fold, part, matrices))
    return prepared


def run():
    from src.boost_analysis import explain, analyze
    frames, players, penalties = datasets()
    curves, effects, shap_rows, rounds = [], [], [], []
    with threadpool_limits(limits=1):
        cache = {t: prepare(t, frame, players, penalties) for t, frame in frames.items()}
        for depth in DEPTHS:
            for target, folds in cache.items():
                for fold, part, matrices in folds:
                    for spec, (outer, inner) in matrices.items():
                        info = dict(target=target, fold=fold, spec=spec, depth=depth)
                        count, trace = early_stop(inner, depth)
                        curves.append(trace.assign(**info))
                        rounds.append(dict(**info, rounds=count, train_n=outer.train.num_row(),
                                           validation_n=len(part)))
                        model = xgb.train(dict(PARAMS, max_depth=depth), outer.train,
                                          num_boost_round=count)
                        pred = model.predict(outer.valid)
                        part[f"XGB{depth}_{spec}"] = pred
                        if depth == 3:
                            imp, values = explain(model, outer, pred, part, **info)
                            effects.extend(imp)
                            if spec == "M4":
                                shap_rows.append(values)
                print(f"Depth {depth} finished for {target}", flush=True)
        tables = {"curves": pd.concat(curves, ignore_index=True), "rounds": pd.DataFrame(rounds),
                  "importance_folds": pd.DataFrame(effects)}
        for target, folds in cache.items():
            oof = pd.concat([part for _, part, _ in folds]).sort_values(KEY).reset_index(drop=True)
            if len(oof) != len(frames[target]) or oof.duplicated(KEY).any() or oof.isna().any().any():
                raise ValueError("Incomplete outer predictions")
            tables["oof_" + target] = oof
            tables["shap_" + target] = pd.concat([x for x in shap_rows if x.target.iloc[0] == target])
        save_tables(tables, OUT)
        return analyze(tables, OUT)


if __name__ == "__main__":
    run()
