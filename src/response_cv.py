"""Grouped cross-fitting for public next-action probabilities."""

from collections import Counter, defaultdict
import numpy as np
import pandas as pd

from src.multiway import OUT as MULTIWAY, KEY, MOVES, development_folds
from src.response import BUNDLE, ResponseModel, context, features, fit_head, group

OUT = MULTIWAY.parent / "response"
FOLDS = (1, 2, 3, 4, 5)
PUBLIC = [
    "street",
    "actor",
    "board",
    "pot",
    "stack",
    "committed",
    "to_call",
    "last_wager_fraction",
    "n_active",
    "n_behind",
    "situation",
    "public_history",
    "legal_actions",
    "all_in_only",
]
META = KEY + ["family", "fold", "street", "actor", "n_active", "situation", "legal_actions", "action"]


def data():
    d = pd.read_csv(
        MULTIWAY / "decisions.csv.gz",
        usecols=KEY + ["family", "fold"] + PUBLIC,
        dtype={"family": str},
        keep_default_na=False,
    )
    labels = pd.read_csv(MULTIWAY / "outcomes.csv.gz", usecols=KEY + ["action"])
    d = d.merge(labels, on=KEY, how="outer", validate="one_to_one", indicator=True)
    folds = development_folds()
    if (
        not d._merge.eq("both").all()
        or set(d.family) != set(folds)
        or not d.family.map(folds).eq(d.fold).all()
        or not d.hand_id.str.split("_").str[0].str.removesuffix("b").eq(d.family).all()
        or d.public_history.str.contains("d dh | sm").any()
        or any(a not in legal.split() for a, legal in zip(d.action, d.legal_actions, strict=True))
    ):
        raise ValueError("Invalid development families, cutoff or target")
    return d.drop(columns="_merge")


def train(rows, x, folds):
    indices = defaultdict(list)
    counts = defaultdict(Counter)
    for i, row in enumerate(rows):
        if row["fold"] in folds:
            indices[group(row)].append(i)
            counts[context(row)][row["action"]] += 1
    weights = {}
    for key, idx in indices.items():
        weights[key] = fit_head(
            [x[i] for i in idx], [rows[i]["action"] for i in idx], rows[idx[0]]["legal_actions"]
        )
    return ResponseModel(sorted(folds), weights, dict(counts))


def baseline(model, row):
    """Shrink each context toward the training frequencies for the same legal set."""
    legal = row["legal_actions"].split()
    counts = model.counts.get(context(row), {})
    pooled = Counter()
    for key, values in model.counts.items():
        if key.split("|")[0] == row["legal_actions"]:
            pooled.update(values)
    prior = {a: (pooled[a] + 1) / (sum(pooled.values()) + len(legal)) for a in legal}
    return {
        a: (counts.get(a, 0) + 20 * prior[a]) / (sum(counts.values()) + 20) if a in legal else 0.0
        for a in MOVES
    }


def fold_model(fold):
    m = ResponseModel.load(OUT / f"fold_{fold}.json.gz")
    if set(m.folds) != set(FOLDS) - {fold}:
        raise ValueError("Scoring fold present in fitting data")
    return m


def validate(d):
    pd.testing.assert_frame_equal(
        d[META].sort_values(KEY, ignore_index=True),
        data()[META].sort_values(KEY, ignore_index=True),
        check_dtype=False,
    )
    legal = np.array([[a in s.split() for a in MOVES] for s in d.legal_actions])
    for prefix in ("base_", "p_"):
        p = d[[prefix + a for a in MOVES]].to_numpy()
        if not np.isfinite(p).all() or (p[~legal] != 0).any() or (p[legal] <= 0).any():
            raise ValueError("Invalid probability or illegal response")
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    d = data()
    rows = d.to_dict("records")
    x = [features(r) for r in rows]
    blocks = []
    for f in FOLDS:
        model = train(rows, x, set(FOLDS) - {f})
        model.save(OUT / f"fold_{f}.json.gz")
        model = fold_model(f)
        idx = d.index[d.fold.eq(f)]
        block = d.loc[idx, META].copy()
        for prefix, results in [
            ("base_", [baseline(model, rows[i]) for i in idx]),
            ("p_", [model.probabilities(rows[i], x[i]) for i in idx]),
        ]:
            for a in MOVES:
                block[prefix + a] = [r[a] for r in results]
        blocks.append(block)
        print(f"Fold {f} scored {len(block):,} decisions", flush=True)
    oof = pd.concat(blocks).sort_index()
    validate(oof)
    oof.to_csv(OUT / "oof.csv.gz", index=False)
    train(rows, x, FOLDS).save(BUNDLE)
    return oof


if __name__ == "__main__":
    run()
