"""Grouped probability calibration for the original three-seed GRU forecasts."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.sequences import BET, TARGET, KEY, OUT as NEURAL

OUT = NEURAL.parent / "calibration"
FOLDS = (1, 2, 3, 4, 5)
PAIRS = tuple(combinations(FOLDS, 2))
TASKS = (BET, TARGET)
METHODS = ("GRU", "temperature", "platt", "isotonic")
EPS = 1e-6


def split_pair(rows, a, b):
    """Exclude both folds from all fitting. Rotate stopping equally among the other three."""
    if (a, b) not in PAIRS or set(rows.fold) != set(FOLDS) or not rows.groupby(
            "family").fold.nunique().eq(1).all():
        raise ValueError("Invalid fold pair or family assignment")
    # Midpoint modulo five. With distinct endpoints it cannot equal either endpoint.
    stop = ((a + b - 2) * 3) % 5 + 1
    held = rows.fold.isin([a, b])
    return (np.flatnonzero(~held & rows.fold.ne(stop)), np.flatnonzero(rows.fold.eq(stop)),
            np.flatnonzero(~held), np.flatnonzero(held))


def pair_path(target, a, b):
    return OUT / f"inner_{target}_{a}_{b}.csv"


def read_inner(rows, target):
    """Check both directions of each pair and the complete outer-training key set."""
    parts = []
    for a, b in PAIRS:
        part = pd.read_csv(pair_path(target, a, b), dtype={"family": str})
        _, stop, _, held = split_pair(rows, a, b)
        cols = KEY + ["family", "fold", target]
        pd.testing.assert_frame_equal(part[cols].sort_values(KEY, ignore_index=True),
                                      rows.iloc[held][cols].sort_values(KEY, ignore_index=True))
        if not (part.outer.eq(a+b-part.fold).all() and part.stop.eq(rows.fold.iloc[stop[0]]).all()):
            raise ValueError("Incorrect calibration or stopping fold")
        seeds = part[["seed_42", "seed_123", "seed_456"]]
        if not (seeds.ge(0) & seeds.le(1)).all().all():
            raise ValueError("Invalid seed predictions")
        np.testing.assert_allclose(part.probability, seeds.mean(axis=1), rtol=0, atol=2e-7)
        parts.append(part)
    inner = pd.concat(parts, ignore_index=True)
    if (inner.duplicated(["outer", *KEY]).any() or len(inner) != 4*len(rows)
            or inner.fold.eq(inner.outer).any()):
        raise ValueError("Incomplete or overlapping calibration observations")
    return inner


def probabilities(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Expected a vector of probabilities")
    return p


def platt_parameters(z, y):
    model = LogisticRegression(C=np.inf, solver="lbfgs", tol=1e-10, max_iter=1000)
    model.fit(z[:, None], y)
    return {"intercept": float(model.intercept_[0]), "slope": float(model.coef_[0, 0])}


def fit_maps(p, y):
    """Fit the three maps on the training families' cross-fitted probabilities."""
    p, y = probabilities(p), np.asarray(y)
    if p.shape != y.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError("Need aligned outcomes from both classes")
    z = logit(np.clip(p, EPS, 1-EPS))

    def loss(log_temperature):
        scores = z / np.exp(log_temperature)
        return np.mean(np.logaddexp(0, scores) - y*scores)

    optimum = minimize_scalar(loss, bounds=(-5, 5), method="bounded")
    if not optimum.success:
        raise RuntimeError(optimum.message)
    iso = IsotonicRegression(out_of_bounds="clip").fit(p, y)
    return {"temperature": {"T": float(np.exp(optimum.x))},
            "platt": platt_parameters(z, y),
            "isotonic": {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}}


def transform(p, maps):
    """Preserve original probabilities and guard calibrated outputs against log(0)."""
    p = probabilities(p)
    z = logit(np.clip(p, EPS, 1-EPS))
    platt, iso = maps["platt"], maps["isotonic"]
    changed = {"temperature": expit(z / maps["temperature"]["T"]),
               "platt": expit(platt["intercept"] + platt["slope"] * z),
               "isotonic": np.interp(p, iso["x"], iso["y"])}
    return {"GRU": p, **{k: np.clip(v, EPS, 1-EPS) for k, v in changed.items()}}


def calibrate(rows, inner, target):
    """Never pass scoring outcomes into the calibrator."""
    parts, maps, audit = [], {}, []
    for fold in FOLDS:
        fit = inner.loc[inner.outer.eq(fold)]
        hold = rows.loc[rows.fold.eq(fold)].copy()
        if (set(fit.family) & set(hold.family) or len(fit)+len(hold) != len(rows)
                or fit.duplicated(KEY).any() or not fit.fold.ne(fold).all()):
            raise ValueError("Invalid calibration partition")
        params = fit_maps(fit.probability, fit[target])
        maps[str(fold)] = params
        for name, p in transform(hold.GRU, params).items():
            hold[name] = p
        parts.append(hold)
        audit.append(dict(fold=fold, fit_n=len(fit), fit_families=fit.family.nunique(),
                          score_n=len(hold), score_families=hold.family.nunique(),
                          **params["temperature"], **params["platt"],
                          knots=len(params["isotonic"]["x"]),
                          endpoints=hold.isotonic.isin([EPS, 1-EPS]).sum()))
    result = pd.concat(parts).sort_values(KEY, ignore_index=True)
    pd.testing.assert_frame_equal(result[rows.columns], rows.sort_values(KEY, ignore_index=True))
    return result, maps, pd.DataFrame(audit)
