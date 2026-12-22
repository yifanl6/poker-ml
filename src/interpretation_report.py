"""Aggregate saved GRU explanations without importing PyTorch or refitting."""
import numpy as np
import pandas as pd

from src.boost_analysis import row_loss
from src.sequences import KEY, BET, TARGET, KINDS, STREETS, OUT as NEURAL

OUT = NEURAL.parent / "interpretability"
LABELS = {BET: "Opponent bets", TARGET: "Hero ahead after a bet"}
EVENT_GROUPS = ["action", "role", "event_street", "prior_pot", "sizing", "players_left"]
NAMES = {"positions": "Seat pair", "pot": "Current pot", "logit_strength": "Hero strength",
         "p_tie": "Tie probability", "street": "Current street", "checked_to": "Checked to",
         "prior_aggressor": "Prior aggressor", "board_texture": "Board texture",
         "last_wager_fraction": "Current bet size", "action": "Action type", "role": "Actor role",
         "event_street": "Event street", "prior_pot": "Pot before event", "sizing": "Chips and sizing",
         "players_left": "Active player count"}


def read(target):
    def gather(stem):
        return pd.concat([pd.read_csv(OUT / f"{stem}_{target}_{fold}.csv.gz", dtype={"family":str})
                          for fold in range(1,6)], ignore_index=True)
    effects, events = gather("effects"), gather("events")
    reference = pd.read_csv(NEURAL / f"oof_{target}.csv", dtype={"family":str})
    join = [*KEY, "family", "fold", "street", "length", target]
    if effects.duplicated(KEY).any() or len(effects) != len(reference):
        raise ValueError("Incorrect prediction coverage")
    data = effects.merge(reference[join+["GRU"]], on=join, how="outer", validate="one_to_one")
    if data.GRU.isna().any() or data.probability.isna().any():
        raise ValueError("Explanation keys differ from saved forecasts")
    np.testing.assert_allclose(data.probability, data.GRU, atol=2e-6, rtol=0)
    events = events.merge(data[KEY + ["family","fold","street","length",target,"probability"]],
                          on=KEY, how="left", validate="many_to_one")
    if (len(events) != data.length.sum() or events.duplicated(KEY+["position"]).any()
            or not events.position.between(1,events.length).all()
            or not events.remaining.eq(events.length-events.position).all()):
        raise ValueError("Incomplete event coverage")
    events["shift"] = events.probability - events.without
    events["loss_change"] = (row_loss(events[target], events.without) -
                             row_loss(events[target], events.probability))
    return data, events


def paired(family, values, draws=5000):
    """Conditional, paired percentile interval for a mean per affected decision."""
    by_family = pd.DataFrame({"family":np.asarray(family), "delta":np.asarray(values)})
    groups = by_family.groupby("family").delta.agg(["size","sum"])
    k = len(groups)
    weights = np.random.default_rng(42).multinomial(k, np.full(k,1/k), draws)
    means = (weights @ groups["sum"].values) / (weights @ groups["size"].values)
    low, high = np.quantile(means, [.025,.975])
    return low, high


def feature_table(rows):
    stats = []
    for col in rows.filter(regex="^perm_"):
        name = col.removeprefix("perm_")
        low, high = paired(rows.family, rows[col])
        stats.append(dict(feature=name, source="sequence" if name in EVENT_GROUPS else "snapshot",
                          permutation=rows[col].mean(), low=low, high=high,
                          positive_folds=(rows.groupby("fold")[col].mean()>0).sum(),
                          masking=rows["mask_"+name].mean(), mean_abs_ig=rows["ig_"+name].abs().mean()))
    result = pd.DataFrame(stats)
    for name in ["permutation", "masking", "mean_abs_ig"]:
        result[name+"_rank"] = result[name].rank(ascending=False, method="min").astype(int)
    return result.sort_values("permutation", ascending=False)


def omissions(rows, target):
    """Score the original and modified forecast on exactly the same affected rows."""
    records = []
    for street, subset in [("pooled",rows), *rows.groupby("street")]:
        for name in ["all", *STREETS.values(), *KINDS]:
            field = "omit_" + name
            part = subset.loc[subset[field].notna()]
            if part.empty:
                continue
            y, p, q = part[target], part.probability, part[field]
            delta = row_loss(y,q) - row_loss(y,p)
            low, high = paired(part.family, delta)
            records.append(dict(street=street, removed=name, n=len(part),
                                families=part.family.nunique(), loss_change=delta.mean(),
                                low=low, high=high, brier_change=((q-y)**2-(p-y)**2).mean(),
                                mean_abs_shift=(p-q).abs().mean(), baseline_loss=row_loss(y,p).mean()))
    return pd.DataFrame(records)


def single_deletions(events):
    """Occurrence-weighted summaries. Several events can come from one decision."""
    view = events.assign(abs_shift=events["shift"].abs(), abs_ig=events.ig.abs(),
                         recency=pd.cut(events.remaining, [-1,0,2,5,np.inf],
                                       labels=["last", "1–2 later", "3–5 later", "6+ later"]))
    return pd.concat([
        view.groupby(dim, observed=True).agg(n=("ig","size"), mean_ig=("ig","mean"),
            mean_abs_ig=("abs_ig","mean"), mean_shift=("shift","mean"),
            mean_abs_shift=("abs_shift","mean"), loss_change=("loss_change","mean"))
        .rename_axis("level").reset_index().assign(dimension=dim)
        for dim in ["kind","role","recency","event_street"]], ignore_index=True)


def explain_decision(data, hand_id, action_no):
    rows, events = data
    match = rows.loc[rows.hand_id.eq(hand_id) & rows.action_no.eq(action_no)]
    if len(match) != 1:
        raise KeyError("Choose an observed decision for this target")
    row = match.iloc[0]
    tabular = {name: row["ig_"+name] for name in NAMES
               if name not in EVENT_GROUPS and "ig_"+name in row}
    history = events.loc[events.hand_id.eq(hand_id) & events.action_no.eq(action_no)]
    history = history.sort_values("position")[["position","event_street","role","kind",
                                                "wager_fraction","ig","without","shift"]]
    total = row.reference + sum(tabular.values()) + history.ig.sum()
    np.testing.assert_allclose(total, row.probability, atol=.00101)
    return row, pd.Series(tabular, name="ig"), history


def matched_roles_table(rows):
    stats = []
    for match in ["exact", "street"]:
        eligible = rows[rows[match+"_role_alternative"]]
        changes = eligible[match+"_matched_role_loss"]
        low, high = paired(eligible.family, changes) if len(eligible) else (np.nan, np.nan)
        stats.append(dict(match=match, eligible=len(eligible), families=eligible.family.nunique(),
                          changed_fraction=eligible[match+"_changed_fraction"].mean(),
                          loss_change=changes.mean(), low=low, high=high))
    return pd.DataFrame(stats)


def summarize(datasets):
    tables = {"features":[], "omissions":[], "deletions":[], "checks":[], "matched_roles":[]}
    for t,(rows,events) in datasets.items():
        error = rows.probability - rows.reference - rows.filter(regex="^ig_").sum(axis=1)
        np.testing.assert_allclose(error, rows.residual, atol=2e-6)
        if error.abs().max() > .00101:
            raise ValueError("Integrated gradients failed completeness check")
        tables["features"].append(feature_table(rows).assign(target=t))
        tables["matched_roles"].append(matched_roles_table(rows).assign(target=t))
        tables["omissions"].append(omissions(rows,t).assign(target=t))
        tables["deletions"].append(single_deletions(events).assign(target=t))
        tables["checks"].append(pd.DataFrame([dict(target=t, decisions=len(rows),
                 events=len(events), families=rows.family.nunique(),
                 max_forecast_error=(rows.probability-rows.GRU).abs().max(),
                 median_residual=error.abs().median(), max_residual=error.abs().max(),
                 max_steps=rows.steps.max())]))
    return {k: pd.concat(parts, ignore_index=True) for k, parts in tables.items()}


def save(tables):
    for key,table in tables.items():
        table.to_csv(OUT / f"{key}.csv", index=False)


if __name__ == "__main__":
    save(summarize({t:read(t) for t in LABELS}))
