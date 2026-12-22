"""Verify the evaluation contract and identify the available recording families."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.sequences import BET, TARGET, CHANNELS, DATA, FEATURES, OUT as NEURAL

ROOT = DATA.parent
PLAN = ROOT / "config/evaluation_v1.json"
OUT = DATA / "processed/final_evaluation"
RAW = DATA / "raw/pluribus"
TASKS = (BET, TARGET)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_plan():
    plan = json.loads(PLAN.read_text())
    for module, expected in plan["source_hashes"].items():
        if digest(ROOT / "src" / f"{module}.py") != expected:
            raise ValueError(f"{module} changed since evaluation v1")
    split = pd.read_csv(DATA / "interim/behavior_priors.csv", dtype={"family":str})
    if (not split.family.is_unique or set(split.split) != {"train","validation","test"} or
            plan["training_families"] != sorted(split.family[split.split.ne("test")]) or
            plan["previously_examined"] != sorted(split.family[split.split.eq("test")])):
        raise ValueError("Recording split differs from evaluation v1")
    if plan["channels"] != list(CHANNELS):
        raise ValueError("Event vocabulary changed")
    curves = pd.read_csv(NEURAL / "curves.csv").query("model == 'GRU'")
    rounds = pd.read_csv(NEURAL.parent / "xgboost/rounds.csv").query("spec == 'M1'")
    penalties = pd.read_csv(NEURAL.parent / "grouped_cv/folds.csv")
    if len(penalties) != 5 or not penalties.C.eq(plan["logistic_C"]).all():
        raise ValueError("Logistic settings changed")
    for target in TASKS:
        spec = plan["tasks"][target]
        for name, expected in spec["inputs"].items():
            if digest(NEURAL / name) != expected:
                raise ValueError(f"{name} changed since evaluation v1")
        t = curves.loc[curves.target.eq(target)]
        epochs = t.groupby(["seed","fold"]).best.first().unstack().loc[plan["seed_order"]]
        trees = rounds[rounds.target.eq(target) & rounds.depth.eq(spec["depth"])]
        if (epochs.shape != (3,5) or epochs.isna().any().any() or
                spec["epochs"] != epochs.median(axis=1).tolist() or len(trees) != 5 or
                trees["rounds"].median() != spec["rounds"] or spec["features"] != FEATURES[target]):
            raise ValueError("Settings disagree with the locked development choices")
    return plan


def inventory(plan, root=RAW):
    """Count paths only. Unknown folders require provenance review before use."""
    rows = []
    for path in sorted(root.glob("*/*.phh")):
        folder = path.parent.name
        family = folder.removesuffix("b")
        status = ("development" if family in plan["training_families"] else
                  "previously examined" if family in plan["previously_examined"] else
                  "unverified")
        rows.append(dict(family=family, folder=folder, source_path=path.relative_to(root).as_posix(),
                         status=status))
    return pd.DataFrame(rows, columns=["family", "folder", "source_path", "status"])
