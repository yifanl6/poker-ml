"""Opponent tendencies measured before each hand in a Pluribus recording."""

import pandas as pd
from tqdm import tqdm

from src.replay import SEATS, read_hand, replay_hand

GROUP = ["source_folder", "player"]
METRICS = ["vpip", "pfr", "aggressive", "postflop_actions", "bet_sum", "bet_count", "profit_bb"]
FEATURES = [
    "hands_seen", "vpip_prior", "pfr_prior", "agg_rate_prior", "avg_bet_prior",
    "vpip_20", "pfr_20", "agg_rate_20", "mean_bet_20",
    "last_profit_bb", "net_bb_10", "net_bb_20", "net_bb_50", "profit_std_20",
    "large_loss_last", "large_win_last",
    "bet_deviation", "vpip_change", "aggression_change", "profit_momentum",
]


def summarize_hand(hand):
    """Six completed player records. These outcomes must be lagged before use."""
    records = {}
    bb = hand["blinds_or_straddles"][1]
    for i, seat in enumerate(SEATS):
        records[seat] = {
            "source_path": hand["source_path"], "source_folder": hand["source_folder"],
            "hand": int(hand["hand"]), "seat": seat, "player": hand["players"][i],
            "vpip": 0, "pfr": 0, "aggressive": 0, "postflop_actions": 0,
            "bet_sum": 0.0, "bet_count": 0,
            "profit_bb": (hand["finishing_stacks"][i] - hand["starting_stacks"][i]) / bb,
        }
    for frame in replay_hand(hand):
        if frame.kind not in ("call", "raise", "bet", "fold", "check"):
            continue
        row = records[frame.raw.split()[0]]
        if frame.state.street == "preflop":
            if frame.kind in ("call", "raise"):
                row["vpip"] = 1
            if frame.kind == "raise":
                row["pfr"] = 1
        else:
            row["postflop_actions"] += 1
            row["aggressive"] += int(frame.kind in ("bet", "raise"))
            if frame.kind == "bet":
                row["bet_count"] += 1
                row["bet_sum"] += frame.state.last_wager.pot_fraction
    return list(records.values())


def player_hands(data_dir, *, progress=True):
    """Use every hand, including hands that never produce a prediction row."""
    paths = sorted(data_dir.rglob("*.phh"))
    records = (
        row
        for path in tqdm(paths, desc="Replaying hands", disable=not progress)
        for row in summarize_hand(read_hand(path, data_dir))
    )
    return pd.DataFrame.from_records(records)


def order_hands(records):
    """Seats rotate. Each player's clock is the numeric hand in their folder."""
    ordered = records.assign(hand=pd.to_numeric(records["hand"], errors="raise"))
    keys = GROUP + ["hand"]
    if ordered[keys].isna().any().any() or ordered.duplicated(keys).any():
        raise ValueError("Expected one row per recording, player and hand number")
    return ordered.sort_values(keys, ignore_index=True)


def tendencies(window, names):
    """Weight VPIP and PFR by hands, aggression by actions, and sizing by bets."""
    totals = window.sum().droplevel(GROUP)
    means = window.mean().droplevel(GROUP)
    return pd.DataFrame({
        names[0]: means.vpip,
        names[1]: means.pfr,
        names[2]: totals.aggressive / totals.postflop_actions.replace(0, float("nan")),
        names[3]: totals.bet_sum / totals.bet_count.replace(0, float("nan")),
    })


def profit_features(prior, grouped):
    """Prior has already been shifted within each player's recording."""
    last = prior.profit_bb
    result = pd.DataFrame({"last_profit_bb": last})
    for n in (10, 20, 50):
        window = grouped.profit_bb.rolling(n, min_periods=1)
        result[f"net_bb_{n}"] = window.sum().droplevel(GROUP)
    recent = grouped.profit_bb.rolling(20, min_periods=2)
    result["profit_std_20"] = recent.std(ddof=1).droplevel(GROUP)
    result["large_loss_last"] = last.le(-10).where(last.notna()).astype("Int8")
    result["large_win_last"] = last.ge(10).where(last.notna()).astype("Int8")
    short = grouped.profit_bb.rolling(10, min_periods=1).mean().droplevel(GROUP)
    long = grouped.profit_bb.rolling(50, min_periods=1).mean().droplevel(GROUP)
    result["profit_momentum"] = short - long
    return result


def player_history(records):
    """One row per player at the start of each hand, excluding current outcomes."""
    ordered = order_hands(records)
    players = ordered.groupby(GROUP, sort=False)
    prior = players[METRICS].shift(1)
    # Group again after shift so rolling windows cannot cross a player boundary.
    grouped = prior.groupby([ordered.source_folder, ordered.player], sort=False)
    lifetime = tendencies(grouped.expanding(min_periods=1),
                          ("vpip_prior", "pfr_prior", "agg_rate_prior", "avg_bet_prior"))
    recent = tendencies(grouped.rolling(20, min_periods=1),
                        ("vpip_20", "pfr_20", "agg_rate_20", "mean_bet_20"))
    keys = ordered[["source_folder", "source_path", "player", "seat"]].copy()
    keys["hands_seen"] = players.cumcount()
    history = pd.concat([keys, lifetime, recent, profit_features(prior, grouped)], axis=1)
    history["vpip_change"] = history.vpip_20 - history.vpip_prior
    history["aggression_change"] = history.agg_rate_20 - history.agg_rate_prior
    return history


def attach_behavior(targets, history):
    """Join the bettor's history to each decision, keeping its visible wager."""
    bettor = history.rename(columns={"player": "opponent_player", "seat": "opponent"})
    keys = ["source_folder", "source_path", "opponent_player", "opponent"]
    joined = targets.merge(bettor, how="left", on=keys, validate="many_to_one")
    if joined.hands_seen.isna().any():
        raise ValueError("Could not match every opponent to a player history")
    joined["bet_deviation"] = joined.last_wager_fraction - joined.avg_bet_prior
    return joined[[*targets.columns, *FEATURES]]
