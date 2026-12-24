"""Export aggregate development results for the dashboard. No hand histories or reserved data."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "artifacts" / "research_v1.json"


def read(name):
    with (ROOT / "data" / "processed" / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row.get("cohort", "development_oof") != "development_oof":
            raise ValueError("Unexpected evaluation cohort")
        for k, v in row.items():
            try:
                row[k] = float(v)
            except ValueError:
                pass
    return rows


def experiment_guide():
    """Project only aggregate model scores and inner validation traces into the reader."""
    benchmarks = read("xgboost/metrics")
    neural = read("neural/metrics")
    tuned = read("gru_optimization/metrics")
    selection = read("gru_optimization/selection")
    curves = read("gru_optimization/curves")
    controls = read("grouped_cv/metrics")
    specs = [f"M{i}" for i in range(1, 5)]
    models = [f"{method}_{spec}" for method in ("LR", "XGB1", "XGB2", "XGB3", "XGB4") for spec in specs]
    guide = {}
    for target, n in (("target_bet", 15475), ("target_ahead", 5278)):
        scores = {}

        def include(rows, names):
            for name in names:
                (row,) = (r for r in rows if r["model"] == name and r.get("target", target) == target)
                if row["families"] != 57 or row["n"] != n:
                    raise ValueError(f"Wrong development cohort for {name}")
                scores[name] = {k: row[k] for k in ("log_loss", "brier", "auc", "predicted")}

        include(benchmarks, models)
        include(neural, ["MLP", "shuffled", "GRU"])
        include(tuned, ["tuned"])
        if target == "target_ahead":
            include(controls, ["baseline", "recalibrated", "M1"])

        def interval(file, reference, candidate):
            (row,) = (
                r
                for r in read(file + "/gains")
                if r["target"] == target
                and r["reference"] == reference
                and r["candidate"] == candidate
                and r["metric"] == "log_loss"
            )
            return {k: row[k] for k in ("gain", "low", "high")}

        folds = []
        for fold in range(1, 6):
            trials = [r for r in selection if r["target"] == target and r["fold"] == fold]
            (selected,) = (r["candidate"] for r in trials if r["selected"] == "True")
            # One illustrative training run. The selection itself averages all three seeds.
            trace = sorted(
                (
                    r
                    for r in curves
                    if r["target"] == target
                    and r["fold"] == fold
                    and r["candidate"] == selected
                    and r["seed"] == 42
                ),
                key=lambda r: r["epoch"],
            )
            if not trace or [r["epoch"] for r in trace] != list(range(1, len(trace) + 1)):
                raise ValueError("Incomplete learning curve")
            folds.append(
                dict(
                    fold=fold,
                    selected=selected,
                    best=int(trace[0]["best"]),
                    losses={r["candidate"]: r["mean_loss"] for r in trials},
                    train=[round(r["train_loss"], 7) for r in trace],
                    validation=[round(r["validation_loss"], 7) for r in trace],
                )
            )
        guide[target] = dict(
            scores=scores,
            folds=folds,
            order=interval("probability_audit", "shuffled", "GRU"),
            tuning=interval("gru_optimization", "GRU", "tuned"),
            history=interval("cross_hand", "GRU", "ordered"),
        )
    return guide


def export():
    metrics = read("final_evaluation/development_scores")
    if any(r["families"] != 57 for r in metrics):
        raise ValueError("Wrong family count")
    return dict(
        scores=metrics,
        calibration=read("final_evaluation/development_reliability"),
        gains=read("final_evaluation/development_gains"),
        response=read("response/scores"),
        sizing=read("sizing/comparisons"),
        strategy=read("strategy/scores"),
        guide=experiment_guide(),
    )


if __name__ == "__main__":
    ARTIFACT.write_text(json.dumps(export(), allow_nan=False, indent=1) + "\n")
