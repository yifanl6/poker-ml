"""Compare cross-hand forecasts and explore behavior after large results."""
import numpy as np
import pandas as pd

from src.cv_analysis import metrics, improvements
from src.hand_history import OUT, dataset, metadata
from src.probability_audit import reliability
from src.sequences import KEY, TARGET, BET, OUT as NEURAL

MODELS = ["GRU", "behavior", "shuffled", "ordered"]
PAIRS = [("GRU", "ordered"), ("shuffled", "ordered"), ("behavior", "ordered"),
         ("GRU", "behavior"), ("GRU", "shuffled")]
TITLES = {BET: "Opponent bets", TARGET: "Hero ahead after a bet"}
SEEDS = (42, 123, 456)


def reference_rows(target):
    """Preserve all recorded decision keys and match current-hand probabilities."""
    rows, _, history = dataset(target)
    part = metadata(rows, history)
    part["source_folder"] = history.players.source_folder.to_numpy()[history.current]
    part[target] = rows[target]
    base = pd.read_csv(NEURAL / f"oof_{target}.csv", dtype={"family": str})
    keys = [*KEY, "family", "fold", "street", "bettor", target]
    cols = ["GRU", *[f"GRU_{s}" for s in SEEDS]]
    result = part.merge(base[keys + cols], on=keys, how="outer", validate="one_to_one")
    if len(result) != len(rows) or result[cols].isna().any().any():
        raise ValueError("Missing original forecasts")
    return result


def load_results(target):
    base = reference_rows(target)
    saved = pd.read_csv(OUT / f"oof_{target}.csv", dtype={"family": str})
    cols = list(base.columns.drop("source_folder"))
    pd.testing.assert_frame_equal(base[cols].sort_values(KEY, ignore_index=True),
                                  saved[cols].sort_values(KEY, ignore_index=True),
                                  check_dtype=False)
    for model in MODELS:
        seeds = saved[[f"{model}_{s}" for s in SEEDS]]
        if not (seeds.ge(0) & seeds.le(1)).all().all():
            raise ValueError("Missing or invalid seed probabilities")
        np.testing.assert_allclose(seeds.mean(axis=1), saved[model])
    return saved.merge(base[KEY + ["source_folder"]], on=KEY, validate="one_to_one")


def loss_control(rows, target, draws=5000):
    """Earlier matched logistic comparison that adds only the previous large loss."""
    old = pd.read_csv(NEURAL.parent / "dual_probability/probabilities.csv", dtype={"family":str})
    no, suffix = ("opportunity_no", "opp_bets") if target == BET else ("response_no", "ahead")
    old = old.loc[old[no].notna()].rename(columns={no: "action_no",
          f"p_{suffix}_history": "history", f"p_{suffix}_loss": "with_loss"})
    keys = KEY + ["family", "fold", "bettor", target]
    joined = rows[keys].merge(old[keys + ["history","with_loss"]], on=keys,
                              validate="one_to_one", how="outer")
    if len(joined) != len(rows) or joined.isna().any().any():
        raise ValueError("Historical loss control failed to align")
    return improvements(joined, draws, comparisons=[("history","with_loss")], target=target)


def counts(rows, target):
    data = rows.assign(population=np.where(rows.player.eq("Pluribus"), "Pluribus", "Human"))
    columns = ["population", "outcome"]
    return data.groupby(columns, as_index=False).agg(
        decisions=(target,"size"), current_hands=("hand_id","nunique"),
        prior_hands=("prior_hand_id","nunique"), families=("family","nunique"),
        observed=(target,"mean"), predicted=("GRU","mean"))


def paired_gap(data, target, category, draws=5000):
    """Weight exposed rows equally, matching other rows within player and folder."""
    match = ["source_folder", "player"]
    control = data.loc[data.outcome.eq("other")].groupby(match)[[target, "GRU"]].mean()
    exposed = data.loc[data.outcome.eq(category)]
    pairs = exposed.join(control.add_suffix("_other"), on=match, how="inner", validate="many_to_one")
    if pairs.empty:
        raise ValueError("No comparable player-hands")
    raw = pairs[target] - pairs[target+"_other"]
    expected = pairs.GRU - pairs.GRU_other
    paired = pairs.assign(raw=raw, residual=raw-expected)
    families = sorted(data.family.unique())
    groups = paired.groupby("family")
    n = groups.size().reindex(families, fill_value=0).to_numpy()
    rng = np.random.default_rng(42)
    k = len(families)
    weights = rng.multinomial(k, np.full(k, 1/k), draws)
    den = weights @ n
    output = dict(outcome=category, eligible=len(exposed), matched=len(pairs),
                  families=groups.ngroups, observed=pairs[target].mean(),
                  comparison=pairs[target+"_other"].mean(), predicted_gap=expected.mean())
    for name in ["raw", "residual"]:
        sums = groups[name].sum().reindex(families, fill_value=0).to_numpy()
        boot = (weights[den > 0] @ sums) / den[den > 0]
        output[name] = paired[name].mean()
        output[name+"_low"], output[name+"_high"] = np.quantile(boot, [.025,.975])
        # Eight first-opportunity human contrasts across the two targets, outcomes and measures.
        tail = .025 / 8
        output[name+"_adj_low"], output[name+"_adj_high"] = np.quantile(boot, [tail, 1-tail])
    return output


def outcome_gaps(rows, target, draws=20000):
    """The first eligible opportunity per player-hand avoids overweighting long hands."""
    records = []
    for population, data in [("Human", rows.loc[rows.player.ne("Pluribus")]),
                             ("Pluribus", rows.loc[rows.player.eq("Pluribus")])]:
        first = data.sort_values("action_no").drop_duplicates(["hand_id","player"])
        for unit, sub in [("first",first), ("all", data)]:
            for kind in ["large loss", "large win"]:
                record = paired_gap(sub, target, kind, draws)
                if population != "Human" or unit != "first":
                    record = {k:v for k,v in record.items() if "_adj_" not in k}
                records.append(dict(population=population, unit=unit, **record))
    return pd.DataFrame(records)


def diagnostics(rows, target):
    slices = {"street": rows.street, "fold": rows.fold, "outcome": rows.outcome,
              "available hands": pd.cut(rows.history_length, [-1,0,4,19,20],
                                         labels=["0","1–4","5–19","20"]),
              "population": np.where(rows.player.eq("Pluribus"), "Pluribus", "Human")}
    return pd.concat([metrics(part, MODELS, target).assign(dimension=name, level=str(value))
                      for name, group in slices.items()
                      for value, part in rows.groupby(group, observed=True)], ignore_index=True)


def after_loss(rows, target, draws):
    """Exploratory prediction quality for humans' first eligible decisions after a loss."""
    first = (rows.loc[rows.player.ne("Pluribus") & rows.outcome.eq("large loss")]
             .sort_values("action_no").drop_duplicates(["hand_id", "player"]))
    compared = improvements(first, draws, comparisons=PAIRS[:3], target=target)
    return compared.loc[compared.metric.eq("log_loss")].assign(
        n=len(first), families=first.family.nunique())


def evaluate(draws=5000):
    outputs = {}
    for target in TITLES:
        rows = load_results(target)
        scores = metrics(rows, MODELS, target)
        bins = reliability(rows, target, models=MODELS)
        errors = (bins.gap.abs()*bins.n).groupby(bins.model).sum() / len(rows)
        scores["ece_10"] = scores.model.map(errors)
        seeds = []
        for s in SEEDS:
            part = metrics(rows, [f"{m}_{s}" for m in MODELS], target)
            seeds.append(part.assign(model=MODELS, seed=s))
        tables = dict(metrics=scores, calibration=bins, seed_metrics=pd.concat(seeds),
                      gains=improvements(rows, draws, comparisons=PAIRS, target=target),
                      errors=diagnostics(rows, target), counts=counts(rows, target),
                      after_loss=after_loss(rows, target, draws),
                      loss_control=loss_control(rows, target, draws),
                      outcome_gaps=outcome_gaps(rows, target))
        for name, frame in tables.items():
            outputs.setdefault(name, []).append(frame.assign(target=target))
    return {k: pd.concat(parts, ignore_index=True) for k,parts in outputs.items()}


def save(tables):
    from src.cross_hand_plots import comparison_plot, outcome_plot
    for name, data in tables.items():
        data.to_csv(OUT / f"{name}.csv", index=False)
    comparison_plot(tables["gains"]).savefig(OUT / "history_gains.png", dpi=135)
    outcome_plot(tables["outcome_gaps"]).savefig(OUT / "prior_results.png", dpi=135)


if __name__ == "__main__":
    save(evaluate())
