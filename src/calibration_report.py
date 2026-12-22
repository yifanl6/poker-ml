"""Score outer-fold forecasts, preserving the original recording-family clusters."""
import json
import numpy as np
import pandas as pd
from scipy.special import logit

from src.calibration import (BET, TARGET, METHODS, TASKS, OUT, EPS, read_inner,
                             calibrate, platt_parameters)
from src.cv_analysis import metrics, improvements
from src.probability_audit import load_forecasts, reliability

LABELS = {BET: "Opponent bets", TARGET: "Hero ahead after a bet"}
NAMES = {"GRU": "Original GRU", "platt": "Platt", "temperature": "Temperature",
         "isotonic": "Isotonic", "LR_M1": "Logistic M1", "recalibrated": "Recalibrated strength"}


def slices(rows, target):
    """Use only information available at each target's cutoff."""
    result = {
        "Street": pd.Categorical(rows.street, ["flop", "turn", "river"], ordered=True),
        "Opponent position": np.where(rows.bettor > rows.actor, "In position", "Out of position"),
        "Opponent seat": rows.bettor,
        "Pot in BB": pd.cut(rows.pot / 100, [0, 5, 10, 20, 50, np.inf],
                           labels=["≤5", "5–10", "10–20", "20–50", ">50"]),
    }
    if target == TARGET:
        result["Opening size"] = pd.cut(rows.last_wager_fraction, [0, .5, 1, np.inf],
                                       labels=["≤½ pot", "½–1 pot", ">1 pot"])
    elif target == BET:
        result["Opportunity"] = rows.checked_to.map({0: "Acts first", 1: "Checked to"})
    else:
        raise ValueError(target)
    if any(pd.isna(v).any() for v in result.values()):
        raise ValueError("Missing slice value")
    return result


def bias_intervals(part, target, draws):
    """Resample represented families together across all four forecasts."""
    group, families = pd.factorize(part.family, sort=True)
    k = len(families)
    weights = np.random.default_rng(42).multinomial(k, np.full(k, 1/k), size=draws)
    errors = part[list(METHODS)].sub(part[target], axis=0).to_numpy()
    totals = np.zeros((k, len(METHODS)))
    np.add.at(totals, group, errors)
    means = (weights @ totals) / (weights @ np.bincount(group))[:, None]
    return np.quantile(means, [.025, .975], axis=0)


def slice_report(rows, target, draws):
    out = []
    for dimension, grouping in slices(rows, target).items():
        for level, part in rows.groupby(grouping, observed=True):
            scores = metrics(part, METHODS, target)
            scores["bias_low"], scores["bias_high"] = bias_intervals(part, target, draws)
            bins = reliability(part, target, models=METHODS)
            scores["ece_10"] = scores.model.map(ece(bins))
            out.append(scores.assign(dimension=dimension, level=str(level)))
    return pd.concat(out, ignore_index=True)


def ece(bins):
    """Count-weighted absolute calibration gap over equal-width probability bins."""
    total = bins.n.groupby(bins.model).sum()
    return (bins.n * bins.gap.abs()).groupby(bins.model).sum() / total


def evaluate(rows, target, draws=5000):
    controls = ["LR_M1"] + (["recalibrated"] if target == TARGET else [])
    methods = [*METHODS, *controls]
    bins = reliability(rows, target, models=methods)
    scores = metrics(rows, methods, target)
    scores["ece_10"] = scores.model.map(ece(bins))
    # Descriptive diagnostics only. These coefficients never produce new forecasts.
    diagnostic = [platt_parameters(logit(rows[name].clip(EPS, 1-EPS).to_numpy()),
                                   rows[target].to_numpy()) for name in methods]
    scores = scores.join(pd.DataFrame(diagnostic))
    folds = pd.concat([metrics(g, METHODS, target).assign(fold=f)
                       for f, g in rows.groupby("fold")], ignore_index=True)
    pairs = [("GRU", name) for name in METHODS[1:]]
    gains = improvements(rows, draws, comparisons=pairs, target=target)
    return {"scores": scores, "reliability": bins, "folds": folds, "gains": gains,
            "slices": slice_report(rows, target, draws)}


def run(draws=5000):
    forecasts = load_forecasts()
    frames, reports, maps = {}, {}, {}
    for target in TASKS:
        rows = forecasts[target]
        inner = read_inner(rows, target)
        frame, params, audit = calibrate(rows, inner, target)
        frames[target], maps[target] = frame, params
        stats = evaluate(frame, target, draws)
        for name, table in {**stats, "maps": audit}.items():
            reports.setdefault(name, []).append(table.assign(target=target))
    tables = {k: pd.concat(parts, ignore_index=True) for k, parts in reports.items()}
    for target, frame in frames.items():
        frame.to_csv(OUT / f"oof_{target}.csv", index=False)
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "calibrators.json").write_text(json.dumps(maps, indent=2, allow_nan=False) + "\n")
    return frames, tables


if __name__ == "__main__":
    run()
