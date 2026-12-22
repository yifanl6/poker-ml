"""Package the six verified refits and test the same format on held-out fold models."""
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.evaluation_models import WEIGHTS, prepare_training
from src.evaluation_plan import PLAN, RAW, TASKS, digest, verify_plan
from src.final_evaluation import verified_refits
from src.inference import BUNDLE, Predictor, before_action
from src.interpret_gru import OUT as FOLD_WEIGHTS, recover
from src.logistic import CATEGORIES, preprocessor
from src.replay import read_hand
from src.sequences import CHANNELS, CONT, FEATURES, OUT as NEURAL, load
from src.training import SEEDS, initialize, DEFAULT, logits

OUT = NEURAL.parent / "inference"
TOL = 2e-6


def processor_spec(target, tab, scaler):
    numeric = [f for f in FEATURES[target] if f not in CATEGORIES]
    impute, normal = tab.named_transformers_["numeric"].steps
    impute, normal = impute[1], normal[1]
    if len(impute.indicator_.features_):
        raise ValueError("A missingness indicator would require a new encoder version")
    categories = tab.named_transformers_["category"].categories_
    return dict(features=FEATURES[target], numeric=numeric, medians=impute.statistics_.tolist(),
                mean=normal.mean_.tolist(), scale=normal.scale_.tolist(),
                categories=[[k, v.tolist()] for k,v in zip(CATEGORIES, categories, strict=True)],
                encoded=tab.get_feature_names_out().tolist(), event_mean=scaler.mean_.tolist(),
                event_scale=scaler.scale_.tolist())


def package(path, plan, processors, fold=None):
    """Keep training data and Python estimator pickles out of the portable file."""
    versions = {k:version(k) for k in ["torch","eval7","scikit-learn","numpy","pandas","scipy"]}
    net = {k:plan["training"][k] for k in ["hidden","layers","tabular","combined","dropout"]}
    meta = dict(format=1, plan=digest(PLAN), excluded_fold=fold, network=net,
                seeds=SEEDS, channels=CHANNELS, continuous=CONT, calibration="identity",
                versions={"python":platform.python_version(), **versions}, tasks={})
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for t in TASKS:
            spec = processor_spec(t, *processors[t])
            spec["weights"] = {}
            for seed in SEEDS:
                name = f"{t}_{seed}.pt"
                source = WEIGHTS / name if fold is None else FOLD_WEIGHTS / f"{t}_{fold}_{seed}.pt"
                payload = source.read_bytes()
                archive.writestr(name, payload)
                spec["weights"][name] = hashlib.sha256(payload).hexdigest()
            meta["tasks"][t] = spec
        archive.writestr("manifest.json", json.dumps(meta, indent=2, allow_nan=False))


def score_batch(engine, t, rows, seq):
    features = rows[FEATURES[t]].to_dict("records")
    return np.concatenate([engine.seed_probabilities(t, features[i:i+512], seq[i:i+512])
                           for i in range(0,len(rows),512)])


def check_scores(prediction, expected, target, fold):
    np.testing.assert_allclose(prediction, expected, rtol=0, atol=TOL)
    return dict(target=target, scope="refit" if fold is None else "held_out",
                fold=fold, n=len(expected), max_seed_error=np.abs(prediction-expected).max(),
                max_mean_error=np.abs(prediction.mean(1,dtype=float)-expected.mean(1,dtype=float)).max())


def check_refits(path, plan):
    verified_refits(plan)
    processors, reference = {}, {}
    for t in TASKS:
        rows, tab, scaler, data = prepare_training(t, plan)
        processors[t] = tab, scaler
        probs = []
        for seed in SEEDS:
            model = initialize(data, "GRU", seed, DEFAULT)
            model.load_state_dict(torch.load(WEIGHTS/f"{t}_{seed}.pt", map_location="cpu", weights_only=True))
            probs.append(logits(model, data).sigmoid().numpy())
        reference[t] = np.stack(probs, axis=1)
    package(path, plan, processors)
    engine = Predictor(path)
    results = []
    for t in TASKS:
        rows, seq = load(t)
        result = score_batch(engine, t, rows, seq)
        results.append(check_scores(result, reference[t], t, None))
    return results


def check_fold(fold, path, plan):
    processors, held = {}, {}
    for t in TASKS:
        rows, seq = load(t)
        train = rows.fold.ne(fold).to_numpy()
        tab = preprocessor(FEATURES[t]).fit(rows.loc[train, FEATURES[t]])
        scaler = StandardScaler().fit(np.concatenate([seq[i][:,-len(CONT):] for i in np.flatnonzero(train)]))
        processors[t] = tab, scaler
        if any(not (FOLD_WEIGHTS/f"{t}_{fold}_{s}.pt").exists() for s in SEEDS):
            FOLD_WEIGHTS.mkdir(parents=True, exist_ok=True)
            recover(t, fold)
        oof = pd.read_csv(NEURAL/f"oof_{t}.csv")
        held[t] = (rows.loc[~train], [seq[i] for i in np.flatnonzero(~train)], oof.loc[~train])
    package(path, plan, processors, fold)
    engine = Predictor(path)
    results = []
    for t, (rows, seq, oof) in held.items():
        result = score_batch(engine, t, rows, seq)
        expected = oof[[f"GRU_{s}" for s in SEEDS]].to_numpy()
        np.testing.assert_allclose(result.mean(1,dtype=float), oof.GRU, atol=TOL, rtol=0)
        results.append(check_scores(result, expected, t, fold))
    return results


def verify_public_inputs(plan):
    """Reconstruct every development prediction from its actual prefix and hero cards."""
    checks = []
    for target in TASKS:
        rows, seq = load(target)
        if set(rows.family) != set(plan["training_families"]):
            raise ValueError("Wrong cohort")
        for source, group in rows.groupby("source_path"):
            path = Path(source)
            if (len(path.parts) != 2 or path.parent.name.removesuffix("b") not in plan["training_families"]
                    or path.suffix != ".phh" or path.is_absolute()):
                raise ValueError("Unexpected recording path")
            hand = read_hand(RAW/path, RAW)
            for row in group.itertuples():
                obs = before_action(hand, row.action_no, row.actor)
                if obs.target != target or not np.array_equal(obs.events, seq[row.Index]):
                    raise ValueError(f"Incorrect prefix in {source} at {row.action_no}")
                for key, value in obs.snapshot.items():
                    original = getattr(row, key)
                    if value != original and (isinstance(value,str) or abs(value-original) > 1e-10):
                        raise ValueError(f"{source} at {row.action_no} differs on {key}")
        checks.append(dict(target=target, decisions=len(rows), events=int(rows.length.sum()),
                           families=rows.family.nunique(), hands=rows.hand_id.nunique()))
        print("Public inputs verified", checks[-1], flush=True)
    return pd.DataFrame(checks)


def run():
    torch.set_num_threads(1)
    plan = verify_plan()
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=BUNDLE.parent) as temp:
        path = Path(temp)/BUNDLE.name
        results = check_refits(path, plan)
        print("Refits verified", flush=True)
        for fold in range(1,6):
            results.extend(check_fold(fold, Path(temp)/"fold.zip", plan))
            print("Fold verified",fold,flush=True)
        public = verify_public_inputs(plan)
        pd.DataFrame(results).to_csv(OUT/"roundtrip.csv", index=False)
        public.to_csv(OUT/"public_inputs.csv", index=False)
        path.replace(BUNDLE)
    print(BUNDLE, digest(BUNDLE))


if __name__ == "__main__":
    run()
