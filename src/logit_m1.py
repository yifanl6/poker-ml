"""Controlled logit-strength comparison on notebook 08's unchanged outer folds."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.cv_analysis import improvements, metrics
from src.grouped_cv import OUTPUT, KEY, TARGET, load_development, baseline_logit, save_tables, validate_oof
from src.logistic import B, fit_model, design

RESULTS = OUTPUT.parent / "logit_m1"
LOGIT_B = ["logit_strength", *B[1:]]


def frozen_folds(dev):
    saved = pd.read_csv(OUTPUT / "oof.csv", dtype={"family": str, "source_folder": str})
    validate_oof(dev, saved)
    penalties = pd.read_csv(OUTPUT / "folds.csv").set_index("fold").C
    frame = dev.merge(saved[KEY + ["fold", "recalibrated", "M1"]], on=KEY, validate="one_to_one")
    if len(frame) != len(dev) or frame.groupby("family").fold.nunique().max() != 1:
        raise ValueError("Could not reproduce development folds")
    return frame, penalties


def compare_logit(dev, save=True):
    frame, penalties = frozen_folds(dev)
    frame["logit_strength"] = baseline_logit(frame).ravel()
    terms = []
    with threadpool_limits(limits=1):
        for fold, C in penalties.items():
            held = frame.fold.eq(fold)
            train, valid = frame.loc[~held], frame.loc[held]
            # Verify that changing nothing reproduces the frozen M1 predictions.
            original = fit_model(train, B, C)
            np.testing.assert_allclose(original.predict_proba(design(valid, B))[:, 1],
                                       valid.M1, atol=1e-6)
            model = fit_model(train, LOGIT_B, C)
            frame.loc[held, "logit_M1"] = model.predict_proba(design(valid, LOGIT_B))[:, 1]
            for name, weight in zip(["intercept", *model[0].get_feature_names_out()],
                                    np.r_[model[-1].intercept_, model[-1].coef_[0]], strict=True):
                terms.append((fold, C, name, weight))
    methods = ["recalibrated", "M1", "logit_M1"]
    oof = frame[[*KEY, "family", "source_path", "street", "actor", "bettor", "fold",
                 TARGET, "p_ahead", *methods]].copy()
    tables = {
        "oof": oof, "metrics": metrics(oof, methods),
        "coefficients": pd.DataFrame(terms, columns=["fold", "C", "term", "coefficient"]),
        "paired_gains": improvements(oof, comparisons=[("M1","logit_M1"),
                                                       ("recalibrated","logit_M1")]),
    }
    if save:
        save_tables(tables, RESULTS)
    return tables


if __name__ == "__main__":
    results = compare_logit(load_development()[0])
    print(results["metrics"].to_string(index=False))
    print(results["paired_gains"].to_string(index=False))
