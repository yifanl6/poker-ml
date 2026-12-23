"""Paired grouped comparisons controlling for legal options and pre-wager context."""

from collections import defaultdict
import numpy as np
import pandas as pd

from src.multiway import KEY, MOVES
from src.response import fit_head
from src.response_cv import OUT as RESPONSES, META, FOLDS, data
from src.response_report import losses, compare, read_oof
from src.sizing import SizingModel, inputs

OUT = RESPONSES.parent / "sizing"


def decisions():
    d = data()
    return d[d.street.ne("preflop") & d.situation.str.startswith("facing")].reset_index(drop=True)


def fit(rows, encoded, folds):
    ids = defaultdict(list)
    samples = defaultdict(list)
    hands = {}
    for i, r in enumerate(rows):
        if r["fold"] in folds:
            ids[r["legal_actions"]].append(i)
            _, _, key, size = encoded[i]
            hand = hands.setdefault(r["hand_id"], len(hands))
            samples[key].append((size, hand, r["family"]))

    def train(which):
        return {
            key: fit_head([encoded[i][which] for i in idx], [rows[i]["action"] for i in idx], key)
            for key, idx in ids.items()
        }

    return SizingModel(sorted(folds), train(0), train(1), {k: sorted(v) for k, v in samples.items()})


def fold_model(f):
    m = SizingModel.load(OUT / f"fold_{f}.json.gz")
    if set(m.folds) != set(FOLDS) - {f}:
        raise ValueError("Wrong fitting folds")
    return m


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    d = decisions()
    rows = d.to_dict("records")
    encoded = [inputs(r) for r in rows]
    records = []
    for f in FOLDS:
        fit(rows, encoded, set(FOLDS) - {f}).save(OUT / f"fold_{f}.json.gz")
        m = fold_model(f)
        forbidden = set(d.family[d.fold.eq(f)])
        if any(fam in forbidden for values in m.samples.values() for _, _, fam in values):
            raise ValueError("Validation family in neighborhood")
        for i in d.index[d.fold.eq(f)]:
            r = rows[i]
            s = m.score(r, encoded[i])
            out = {name: r[name] for name in META}
            for model in ["control", "sized"]:
                out.update({model + "_" + a: p for a, p in s.pop(model).items()})
            records.append(dict(**out, **s))
    frame = pd.DataFrame(records)
    validate(frame)
    frame.to_csv(OUT / "oof.csv.gz", index=False)
    fit(rows, encoded, FOLDS).save()
    return frame


def validate(d):
    pd.testing.assert_frame_equal(
        d[META].sort_values(KEY, ignore_index=True),
        decisions()[META].sort_values(KEY, ignore_index=True),
        check_dtype=False,
    )
    legal = np.array([[a in s.split() for a in MOVES] for s in d.legal_actions])
    for prefix in ("control_", "sized_"):
        p = d[[prefix + a for a in MOVES]].to_numpy()
        if not np.isfinite(p).all() or (p[~legal] != 0).any() or (p[legal] <= 0).any():
            raise ValueError("Bad response")
        np.testing.assert_allclose(p.sum(1), 1, rtol=0, atol=1e-12)


def read():
    d = pd.read_csv(OUT / "oof.csv.gz", dtype={"family": str})
    validate(d)
    return d


def report(d):
    previous = read_oof()
    d = d.merge(previous, on=META, how="left", validate="one_to_one")
    if d.isna().any().any():
        raise ValueError("Unmatched responses")
    multi = d.n_active.gt(2)
    bet = d.situation.eq("facing bet")
    regular = d.legal_actions.eq("fold call raise")
    groups = {
        "All": d.n_active.ge(2),
        "Heads-up bets": ~multi & bet,
        "Heads-up raises": ~multi & ~bet,
        "Multiway bets": multi & bet,
        "Multiway raises": multi & ~bet,
        "All-in": ~regular,
        "Covered": d.support.eq("covered"),
        "Sparse or outside": d.support.ne("covered"),
    }
    size = losses(d, "sized_")
    out = {}
    for label, prefix in [("Without size", "control_"), ("Notebook 22", "p_")]:
        ref = losses(d, prefix)
        for name, mask in groups.items():
            out[label, name] = compare(d[mask], ref[mask], size[mask])
    scores = pd.concat(out, names=["control_model", "group", "metric"])
    scores.to_csv(OUT / "comparisons.csv")
    return scores


if __name__ == "__main__":
    d = run()
    print(report(d).xs("log_loss", level="metric").round(6).to_string())
    print(pd.crosstab([d.n_active.gt(2), d.situation], d.support))
