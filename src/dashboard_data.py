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
    )


if __name__ == "__main__":
    ARTIFACT.write_text(json.dumps(export(), allow_nan=False, indent=1) + "\n")
