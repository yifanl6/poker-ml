"""Four independently fitted logistic regressions for strict hand advantage."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "target_ahead"
CATEGORIES = ["street", "actor", "bettor"]
B = ["p_ahead", "p_tie", "pot", "last_wager_fraction", *CATEGORIES]
H = ["vpip_prior_smoothed", "pfr_prior_smoothed", "agg_rate_prior_smoothed",
     "avg_bet_prior_smoothed", "hands_seen"]
F = ["last_profit_bb", "net_bb_10", "net_bb_20", "net_bb_50", "profit_std_20",
     "large_win_last", "large_loss_last"]
D = ["bet_multiple_smoothed", "expected_loss_x_bet", "bet_x_aggression",
     "bet_deviation_smoothed", "vpip_change_smoothed", "aggression_change_smoothed",
     "profit_momentum"]
MODELS = {"M1": B, "M2": B + H, "M3": B + H + F, "M4": B + H + F + D}
GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def design(data, features):
    """Construct only pre-decision predictors, including one explicit interaction."""
    if "bet_x_aggression" in features:
        data = data.assign(bet_x_aggression=data.last_wager_fraction * data.agg_rate_prior_smoothed)
    return data[features]


def partitions(data):
    if set(data.split) != {"train", "validation", "test"}:
        raise ValueError("Expected the splits from notebook 06")
    for key in ("family", "hand_id"):
        if data[key].isna().any() or data.groupby(key).split.nunique().max() != 1:
            raise ValueError(f"Split overlap or missing {key}")
    if data.duplicated(["hand_id", "action_no"]).any():
        raise ValueError("Duplicate decision")
    return tuple(data.loc[data.split.eq(s)] for s in ("train", "validation", "test"))


def preprocessor(features):
    """Shared preprocessing for matched logistic and tree experiments."""
    numeric = [name for name in features if name not in CATEGORIES]
    continuous = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                               StandardScaler())
    return ColumnTransformer([
        ("numeric", continuous, numeric),
        ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
    ], verbose_feature_names_out=False)


def fit_model(train, features, C, *, target=TARGET):
    """Create a fresh processor and L2 estimator on every call."""
    model = make_pipeline(preprocessor(features), LogisticRegression(C=C, l1_ratio=0.0, solver="lbfgs",
                                                  tol=1e-9, max_iter=2000))
    model.fit(design(train, features), train[target])
    if model[-1].n_iter_.max() >= model[-1].max_iter:
        raise RuntimeError("Logistic regression reached the iteration limit")
    return model


def tune(train, validation, grid=GRID):
    """Give each feature set equal weight when choosing the shared C."""
    rows = []
    for C in grid:
        row = {"C": C}
        for name, features in MODELS.items():
            model = fit_model(train, features, C)
            p = model.predict_proba(design(validation, features))[:, 1]
            row[name] = log_loss(validation[TARGET], p)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("C")
    table["mean_loss"] = table.mean(axis=1)
    return table


def evaluate(models, data):
    predictions = data[["hand_id", "action_no", "family", "split", TARGET]].copy()
    predictions["random_opponent"] = data.p_ahead
    for name, model in models.items():
        predictions[name] = model.predict_proba(design(data, MODELS[name]))[:, 1]
    rows = []
    for split, group in predictions.groupby("split"):
        y = group[TARGET]
        for name in ["random_opponent", *models]:
            p = group[name]
            rows.append(dict(split=split, model=name, n=len(y), log_loss=log_loss(y, p),
                             brier=brier_score_loss(y, p), auc=roc_auc_score(y, p)))
    return pd.DataFrame(rows), predictions


def coefficients(models):
    rows = []
    for name, model in models.items():
        terms = ["intercept", *model[0].get_feature_names_out()]
        values = np.r_[model[-1].intercept_, model[-1].coef_[0]]
        rows.extend((name, term, value) for term, value in zip(terms, values, strict=True))
    return pd.DataFrame(rows, columns=["model", "term", "coefficient"])


def paired_deltas(test_predictions, draws=5000):
    """Paired cluster bootstrap, resampling entire test recording families."""
    if set(test_predictions.split) != {"test"}:
        raise ValueError("Supply only test predictions")
    groups = test_predictions.family
    sizes = groups.value_counts(sort=False)
    rng = np.random.default_rng(42)
    indices = rng.integers(len(sizes), size=(draws, len(sizes)))
    counts = sizes.to_numpy()[indices].sum(axis=1)
    y = test_predictions[TARGET]
    losses = {}
    rows = []
    for name in MODELS:
        p = test_predictions[name].clip(1e-15, 1 - 1e-15)
        loss = -(y * np.log(p) + (1-y) * np.log1p(-p))
        losses[name] = loss.groupby(groups).sum().reindex(sizes.index).to_numpy()
    for new, old in [("M2", "M1"), ("M3", "M2"), ("M4", "M3"), ("M4", "M1")]:
        diff = losses[new] - losses[old]
        low, high = np.quantile(diff[indices].sum(axis=1) / counts, [.025, .975])
        rows.append((new + " - " + old, diff.sum()/len(y), low, high))
    return pd.DataFrame(rows, columns=["comparison", "delta_log_loss", "low", "high"])


def save_results(output, models, tuning, metrics, predictions, deltas):
    output.mkdir(parents=True, exist_ok=True)
    for name, table in {"validation_grid": tuning.reset_index(), "metrics": metrics,
                        "probabilities": predictions, "coefficients": coefficients(models),
                        "paired_deltas": deltas}.items():
        table.to_csv(output / f"{name}.csv", index=False)
    joblib.dump(models, output / "pipelines.joblib")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root / "data/processed/enhanced_decisions.csv")
    train, validation, test = partitions(data)
    tuning = tune(train, validation)
    C = tuning.mean_loss.idxmin()
    models = {name: fit_model(train, features, C) for name, features in MODELS.items()}
    metrics, predictions = evaluate(models, data)
    deltas = paired_deltas(predictions.loc[test.index])
    save_results(root / "data/processed/logistic", models, tuning, metrics, predictions, deltas)
    print(tuning, metrics, deltas, sep="\n")
