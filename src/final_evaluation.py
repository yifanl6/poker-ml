"""Notebook 17. Development OOF evidence only, with no access to reserved hand records."""
import json

import numpy as np
import pandas as pd

from src.boost_analysis import row_loss
from src.cv_analysis import bootstrap_scores, metrics
from src.evaluation_plan import BET, TARGET, TASKS, PLAN, OUT, digest, verify_plan
from src.grouped_cv import KEY
from src.probability_audit import load_forecasts, reliability

LABEL = {BET: "Opponent bets", TARGET: "Hero ahead"}
NAMES = {"LR_M1": "Logistic M1", "XGB4_M1": "XGBoost 4", "XGB3_M1": "XGBoost 3",
         "recalibrated": "Recalibrated strength", "GRU": "GRU"}


def methods(plan, target):
    depth = plan["tasks"][target]["depth"]
    return ["GRU", "LR_M1", f"XGB{depth}_M1"] + (["recalibrated"] if target == TARGET else [])


def validate_development(frames, plan):
    """Check cohort, prediction cutoffs and matching across the two distinct objectives."""
    families = set(plan["training_families"])
    for t in TASKS:
        rows = frames[t]
        if (set(rows.family) != families or rows.family.isna().any()
                or set(rows.fold) != set(range(1, 6)) or rows.fold.isna().any()
                or not rows.groupby("family").fold.nunique().eq(1).all()
                or not rows.source_path.str.split("/").str[0].str.removesuffix("b").eq(rows.family).all()
                or rows.duplicated(KEY).any() or rows.actor.eq(rows.bettor).any()
                or not rows[t].isin([0, 1]).all()):
            raise ValueError("Use exactly the development decisions and original family folds")
        probs = rows[methods(plan, t)]
        if not (probs.ge(0) & probs.le(1)).all().all():
            raise ValueError("Missing or invalid probabilities")
        seeds = rows[[f"GRU_{s}" for s in plan["seed_order"]]]
        if not (seeds.ge(0) & seeds.le(1)).all().all():
            raise ValueError("Incomplete ensemble")
        np.testing.assert_allclose(probs.GRU, seeds.mean(axis=1), rtol=0, atol=2e-7)
    before, after = frames[BET], frames[TARGET]
    keys = [*KEY, "source_path", "family", "fold", "street", "actor", "bettor", "length"]
    opened = before.loc[before[BET].eq(1), keys].copy()
    opened[["action_no","length"]] += 1
    pd.testing.assert_frame_equal(opened.sort_values(KEY, ignore_index=True),
                                  after[keys].sort_values(KEY, ignore_index=True))


def paired_report(rows, target, names, interval):
    """One set of family draws for absolute metrics and paired gains."""
    sims = bootstrap_scores(rows, draws=interval["draws"], seed=interval["seed"],
                            methods=names, target=target)
    tail = (1-interval["level"])/2
    records = []
    for model in names:
        for metric, values in sims[model].items():
            low, high = np.nanquantile(values[1:], [tail, 1-tail])
            records.append(dict(model=model, metric=metric, estimate=values[0], low=low, high=high))
    gains = []
    for control in names[1:]:
        for metric, ref in sims[control].items():
            delta = sims["GRU"][metric] - ref
            if metric != "auc":
                delta = -delta
            low, high = np.nanquantile(delta[1:], [tail, 1-tail])
            gains.append(dict(control=control, metric=metric, gain=delta[0], low=low, high=high))
    return pd.DataFrame(records), pd.DataFrame(gains)


def stability(rows, target, names):
    """Keep fitted forecasts fixed. Reweighting a family differs from retraining."""
    result = []
    for ref in names[1:]:
        difference = row_loss(rows[target], rows[ref]) - row_loss(rows[target], rows.GRU)
        for dimension in ["family","fold"]:
            group = pd.Series(difference, index=rows.index).groupby(rows[dimension])
            tab = group.agg(["size","sum","mean"]).rename(columns={"size":"n","mean":"gain"})
            tab["without"] = (difference.sum() - tab["sum"]) / (len(rows) - tab.n)
            result.append(tab.drop(columns="sum").rename_axis("group").reset_index()
                          .assign(control=ref, dimension=dimension))
    return pd.concat(result, ignore_index=True)


def evaluate(frames, plan):
    validate_development(frames, plan)
    out = {}
    for t in TASKS:
        d = frames[t]
        names = methods(plan, t)
        scores = metrics(d, names, t)
        bins = reliability(d, t, models=names)
        ece = (bins.n*bins.gap.abs()).groupby(bins.model).sum()/len(d)
        scores["ece_10"] = scores.model.map(ece)
        absolute, paired = paired_report(d, t, names, plan["interval"])
        for key, table in [("scores", scores), ("intervals", absolute), ("gains", paired),
                           ("stability", stability(d,t,names)), ("reliability", bins)]:
            out.setdefault(key, []).append(table.assign(target=t, cohort="development_oof"))
    return {k: pd.concat(v, ignore_index=True) for k,v in out.items()}


def verified_refits(plan):
    directory = OUT / "refit"
    meta = json.loads((directory / "manifest.json").read_text())
    if meta["plan"] != digest(PLAN):
        raise ValueError("Refit plan mismatch")
    wanted = {(t, s): e for t in TASKS for s,e in
              zip(plan["seed_order"], plan["tasks"][t]["epochs"], strict=True)}
    rows = pd.DataFrame(meta["models"])
    if (len(rows) != len(wanted) or rows.duplicated(["target","seed"]).any()
            or not rows.families.eq(len(plan["training_families"])).all()):
        raise ValueError("Invalid refit coverage")
    for r in rows.itertuples():
        if (r.epochs != wanted[r.target,r.seed] or r.file != f"{r.target}_{r.seed}.pt"
                or digest(directory / r.file) != r.sha256):
            raise ValueError("Unverified refit")
    return rows


def run():
    plan = verify_plan()
    frames = load_forecasts()
    tables = evaluate(frames, plan)
    OUT.mkdir(exist_ok=True, parents=True)
    for k, table in tables.items():
        table.to_csv(OUT / f"development_{k}.csv", index=False)
    receipt = dict(plan_sha256=digest(PLAN), cohort="development_oof",
                   confirmation="pending independent recording families",
                   reserved_scored=False, counts={t:len(frames[t]) for t in TASKS},
                   files={f"development_{k}.csv":digest(OUT/f"development_{k}.csv") for k in tables})
    (OUT / "development_report.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return tables


if __name__ == "__main__":
    run()
