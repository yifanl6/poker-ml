"""Leakage-safe player histories, training priors and bettor-relative features."""

from random import Random

import pandas as pd

from src.behavior import GROUP, order_hands, player_history

# Each denominator is measured in its natural unit (hands, decisions, or bets).
RATES = {
    "vpip_prior": ("vpip_20", "hands_seen", "vpip_mean"),
    "pfr_prior": ("pfr_20", "hands_seen", "pfr_mean"),
    "agg_rate_prior": ("agg_rate_20", "actions_seen", "aggression_mean"),
    "avg_bet_prior": ("mean_bet_20", "bets_seen", "size_mean"),
}


def split_recordings(folders, seed=42):
    """Randomize recording numbers once, keeping suffixes in the same partition."""
    family = sorted({str(folder).removesuffix("b") for folder in folders})
    Random(seed).shuffle(family)
    n = len(family)
    if n < 5:
        raise ValueError("Use at least five recording groups for three splits")
    train_end, val_end = round(0.70 * n), round(0.85 * n)
    return {name: ("train" if i < train_end else "validation" if i < val_end else "test")
            for i, name in enumerate(family)}


def prior_counts(ordered):
    """Exposure denominators before each hand, including no-action hands."""
    cols = ["postflop_actions", "bet_count"]
    groups = ordered.groupby(GROUP, sort=False)
    totals = groups[cols].cumsum() - ordered[cols]
    recent = groups[cols].rolling(20, min_periods=1, closed="left").sum().droplevel(GROUP)
    # No hands observed means an exact count of zero, while a rate is undefined.
    recent.loc[groups.cumcount().eq(0), :] = 0
    totals.columns = ["actions_seen", "bets_seen"]
    recent.columns = ["actions_seen_20", "bets_seen_20"]
    return pd.concat([totals, recent.astype(int)], axis=1)


def raw_history(player_df):
    """Keep completed-hand outcomes out of the table used for the decision join."""
    ordered = order_hands(player_df)
    history = player_history(ordered)
    history["hand_id"] = ordered.hand_id
    history["family"] = ordered.source_folder.str.removesuffix("b")
    history["hands_seen_20"] = history.hands_seen.clip(upper=20)
    return pd.concat([history, prior_counts(ordered)], axis=1)


def training_priors(player_df, splits):
    """For training, leave out the entire recipient family. For evaluation, use train."""
    family = player_df.source_folder.str.removesuffix("b")
    if not set(family).issubset(splits):
        raise ValueError("Missing recording assignment")
    train = family.map(splits).eq("train")
    priors = []
    for group, split in splits.items():
        pool = player_df.loc[train & family.ne(group)]
        actions, bets = pool.postflop_actions.sum(), pool.bet_count.sum()
        if not len(pool) or not actions or not bets:
            raise ValueError("Training pool has insufficient hands, actions or bets")
        priors.append({
            "family": group, "split": split, "pool_hands": len(pool),
            "vpip_mean": pool.vpip.mean(), "pfr_mean": pool.pfr.mean(),
            "aggression_mean": pool.aggressive.sum() / actions,
            "size_mean": pool.bet_sum.sum() / bets,
            "loss_frequency": pool.profit_bb.le(-10).mean(),
        })
    return pd.DataFrame(priors)


def smooth_mean(observed, count, prior, weight):
    """Shrink toward the training mean using weight equivalent observations."""
    if weight <= 0 or (count < 0).any():
        raise ValueError("Expected a positive prior weight and nonnegative counts")
    estimate = (count * observed + weight * prior) / (count + weight)
    return estimate.where(count > 0, prior)


def smooth_history(history, priors, *, rate_weight=20, size_weight=5):
    """Keep raw histories alongside posterior estimates, including at cold starts."""
    out = history.merge(priors, on="family", how="left", validate="many_to_one")
    if out.split.isna().any():
        raise ValueError("Missing training prior")
    for overall, (recent, count, mean) in RATES.items():
        weight = size_weight if overall == "avg_bet_prior" else rate_weight
        out[overall + "_smoothed"] = smooth_mean(out[overall], out[count], out[mean], weight)
        out[recent + "_smoothed"] = smooth_mean(out[recent], out[count + "_20"], out[mean], weight)
    out["vpip_change_smoothed"] = out.vpip_20_smoothed - out.vpip_prior_smoothed
    out["aggression_change_smoothed"] = out.agg_rate_20_smoothed - out.agg_rate_prior_smoothed
    # If the last result is known, it is a fact. Otherwise use the pool probability.
    out["last_loss_probability"] = out.large_loss_last.astype(float).where(
        out.hands_seen > 0, out.loss_frequency
    )
    return out.drop(columns=priors.columns.difference(["family", "split"]))


def merge_bettor(model_df, history_df):
    """Match the bettor's seat in this hand, and independently check identity."""
    if model_df.duplicated(["hand_id", "action_no"]).any():
        raise ValueError("Repeated decision")
    if not model_df.bettor.eq(model_df.street_aggressor).all():
        raise ValueError("The bettor must be the observed street aggressor")
    right = history_df.rename(columns={"seat": "bettor", "player": "history_player",
                                      "source_path": "history_path"})
    joined = model_df.merge(right.drop(columns="source_folder"), on=["hand_id", "bettor"],
                            how="left", validate="many_to_one", indicator=True)
    if (not joined._merge.eq("both").all()
            or not joined.history_player.eq(joined.opponent_player).all()
            or not joined.history_path.eq(joined.source_path).all()):
        raise ValueError("Missing or incorrect bettor history")
    return joined.drop(columns=["_merge", "history_player", "history_path"])


def relative_bets(joined):
    """The current opening wager is already visible before the hero responds."""
    out = joined.copy()
    bet = out.last_wager_fraction
    for suffix in ("", "_smoothed"):
        average = out["avg_bet_prior" + suffix]
        out["bet_deviation" + suffix] = bet - average
        out["bet_multiple" + suffix] = bet / average.where(average > 0)
    out["loss_x_bet"] = bet * out.large_loss_last
    out["expected_loss_x_bet"] = bet * out.last_loss_probability
    return out
