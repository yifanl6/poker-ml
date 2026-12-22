"""Development-only coverage and regression checks for Notebook 19."""

import numpy as np
import pandas as pd

from src.multiway import KEY, NEURAL, OUT, TABLES, build, development_folds, save


def phase_one(d, o, y):
    """Compare observations in the old observer orientation, then the old responder orientation."""
    sole = o.loc[~o.duplicated(KEY, keep=False), KEY + ["opponent"]]
    two = (
        d[d.n_active.eq(2)]
        .merge(sole, on=KEY, validate="one_to_one", how="left")
        .merge(y, on=KEY, validate="one_to_one")
    )
    # The pre-bet dataset called the observer 'actor'. Here 'actor' always acts next.
    opening = two[two.situation.eq("unopened")].copy()
    opening["bettor"] = opening.actor
    opening["actor"] = opening.opponent
    opening["target_bet"] = opening.action.eq("bet").astype(int)
    # A fold between the opening and this response was outside the original definition.
    response = two[
        two.situation.eq("facing bet")
        & two.public_history.str.rsplit("|", n=1).str[-1].str.contains(" cbr ")
    ].copy()
    response["bettor"] = response.opponent
    records = []
    for t, part in [("target_bet", opening), ("target_ahead", response)]:
        part["length"] = part.public_history.str.count(r"\|") + 1
        cols = KEY + ["source_path", "family", "fold", "street", "actor", "bettor", "pot", "length", t]
        if t == "target_ahead":
            cols.append("last_wager_fraction")
        old = pd.read_csv(NEURAL / f"rows_{t}.csv", dtype={"family": str})
        pd.testing.assert_frame_equal(
            old[cols].sort_values(KEY, ignore_index=True),
            part[cols].sort_values(KEY, ignore_index=True),
            check_dtype=False,
        )
        records.append(
            dict(target=t, original=len(old), matched=len(part), families=part.family.nunique())
        )
    return pd.DataFrame(records)


def audit(tables):
    d, o, y, cards = (tables[k] for k in TABLES)
    folds = development_folds()
    if (
        d.hand_id.nunique() != 8146
        or set(d.family) != set(folds)
        or not d.family.map(folds).eq(d.fold).all()
        or not d.source_folder.str.removesuffix("b").eq(d.family).all()
        or d.duplicated(KEY).any()
        or o.duplicated(KEY + ["opponent"]).any()
        or not d[KEY].equals(y[KEY])
        or cards.duplicated(["hand_id", "seat"]).any()
        or not cards.groupby("hand_id").size().eq(6).all()
        or set(cards.hand_id) != set(d.hand_id)
    ):
        raise ValueError("Invalid development coverage, fold or keys")
    if {"cards", "action", "wager_to", "target_ahead", "paid", "went_all_in", "tied_for_best"} & (
        set(d.columns) | set(o.columns)
    ) or d.public_history.str.contains("d dh | sm").any():
        raise ValueError("Private deal, reveal or target in a predictor table")
    heroes = d.merge(
        cards,
        left_on=["hand_id", "actor"],
        right_on=["hand_id", "seat"],
        how="left",
        validate="many_to_one",
    )
    if not heroes.hero_cards.eq(heroes.cards).all():
        raise ValueError("Hero deal mismatch")
    expected = d.n_active - 1
    counts = o.groupby(KEY).size().reindex(pd.MultiIndex.from_frame(d[KEY]))
    if len(o) != expected.sum() or not np.array_equal(counts.to_numpy(), expected.to_numpy()):
        raise ValueError("Missing or extra opponent")
    matched = o.merge(d[KEY + ["actor", "active", "pending"]], on=KEY, validate="many_to_one")
    if any(
        r.actor == r.opponent
        or r.opponent not in r.active.split()
        or r.still_to_act != (r.opponent in r.pending.split())
        or (r.all_in and r.still_to_act)
        for r in matched.itertuples()
    ):
        raise ValueError("Invalid live opponents or turn order")
    if not d.pending.str.split().str[0].eq(d.actor).all():
        raise ValueError("Pending queue mismatch")
    post = d.street.ne("preflop")
    if (
        not y.target_ahead.notna().eq(post).all()
        or not (y.target_ahead + y.tied_for_best + y.stronger_opponents.gt(0).astype("Int64"))[post]
        .eq(1)
        .all()
    ):
        raise ValueError("Invalid current hand labels")
    if any(move not in space.split() for move, space in zip(y.action, d.legal_actions)):
        raise ValueError("Invalid observed action")
    aggressive = y.action.isin(["bet", "raise"])
    valid_size = y.wager_to.between(d.min_to, d.max_to)
    if (
        not y.wager_to.notna().eq(aggressive).all()
        or not valid_size[aggressive].fillna(False).all()
        or not y.paid.le(d["stack"]).all()
    ):
        raise ValueError("Invalid chip amounts")
    return phase_one(d, o, y)


def coverage(d):
    return pd.crosstab(d.street, d.n_active).reindex(
        index=["preflop", "flop", "turn", "river"], columns=range(2, 7), fill_value=0
    )


def run():
    tables = build()
    matches = audit(tables)
    save(tables)
    matches.to_csv(OUT / "phase_one.csv", index=False)
    coverage(tables["decisions"]).to_csv(OUT / "coverage.csv")
    return tables


if __name__ == "__main__":
    run()
