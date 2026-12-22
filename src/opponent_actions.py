"""Two forecasting times: a potential bettor's choice and the response to a bet."""

from collections import Counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.cv_analysis import improvements, metrics
from src.enhanced import raw_history, smooth_history, training_priors
from src.grouped_cv import DATA, OUTPUT, TARGET, KEY, baseline_logit, load_development, save_tables
from src.logistic import H, F, design, fit_model
from src.logit_m1 import LOGIT_B, RESULTS, frozen_folds
from src.replay import read_hand, replay_hand, SEATS
from src.strength import hand_strength

DEST = OUTPUT.parent / "dual_probability"
BET = "target_bet"
ACTION_B = ["logit_strength", "p_tie", "pot", "street", "actor", "bettor",
            "checked_to", "prior_aggressor", "paired_board", "max_suit_count"]
METHODS = ["context", "history", "plus_loss", "plus_finance"]
PAIRS = [("context", "history"), ("history", "plus_loss"), ("history", "plus_finance")]


def check_or_bet(hand):
    """Orient rows to the observer. actor = hero, bettor = opponent who can check."""
    frames = replay_hand(hand)
    for before, after in zip(frames, frames[1:]):
        s = before.state
        if not s.board or len(s.active) != 2 or after.kind not in ("check", "bet"):
            continue
        bettor = after.raw.split()[0]
        hero, = (seat for seat in s.active if seat != bettor)
        if max(s.contributions) or s.to_call(bettor):
            raise ValueError("Expected an unopened street")
        # The hero knows their own two cards only. Nothing from after.state enters X.
        strength = hand_strength(s.holes[SEATS.index(hero)], s.board)
        yield {
            "source_path": hand["source_path"], "action_no": after.number,
            "actor": hero, "bettor": bettor, "street": s.street, "pot": s.pot,
            "p_ahead": strength["p_ahead"], "p_tie": strength["p_tie"],
            "paired_board": int(len(set(c[0] for c in s.board)) < len(s.board)),
            "max_suit_count": max(Counter(c[1] for c in s.board).values()),
            "checked_to": int(before.kind == "check"),
            "prior_aggressor": int(s.last_wager is not None and s.last_wager.seat == bettor),
            BET: int(after.kind == "bet"),
        }


def action_frame(players, family_folds, data=DATA):
    root = data / "raw/pluribus"
    rows = (row for path in sorted(players.source_path.unique())
            for row in check_or_bet(read_hand(root / path, root)))
    actions = pd.DataFrame.from_records(rows)
    history = raw_history(players).rename(columns={"seat": "bettor", "player": "opponent_player"})
    actions = actions.merge(history, on=["source_path", "bettor"], how="left", validate="many_to_one")
    actions["fold"] = actions.family.map(family_folds)
    actions["logit_strength"] = baseline_logit(actions).ravel()
    if actions.fold.isna().any() or actions.duplicated(KEY).any():
        raise ValueError("Unexpected recording or duplicate action")
    return actions


def compare_finance(frame, players, target, base, penalties):
    """Hold the outer partitions and penalty fixed for each addition."""
    specs = [base, base + H, base + H + ["large_loss_last"], base + H + F]
    parts = []
    with threadpool_limits(limits=1):
        for fold, C in penalties.items():
            families = frame.groupby("family").fold.first()
            split = {g: "validation" if f == fold else "train" for g, f in families.items()}
            priors = training_priors(players, split)
            features = smooth_history(frame, priors)
            fit = features.loc[features.fold.ne(fold)]
            hold = features.loc[features.fold.eq(fold)]
            output = hold[[*KEY, "source_path", "family", "fold", "street", "actor", "bettor",
                           "large_loss_last", target]].copy()
            for name, cols in zip(METHODS, specs, strict=True):
                model = fit_model(fit, cols, C, target=target)
                output[name] = model.predict_proba(design(hold, cols))[:, 1]
            parts.append(output)
    oof = pd.concat(parts).sort_values(KEY).reset_index(drop=True)
    if len(oof) != len(frame) or oof.duplicated(KEY).any() or oof[METHODS].isna().any().any():
        raise ValueError("Incomplete out-of-fold coverage")
    return oof


def link_predictions(actions, responses):
    """Opening bets have an immediate hero response. Checks have no such forecast."""
    left = actions.rename(columns={"action_no": "opportunity_no", "context": "p_opp_bets",
                                  "history": "p_opp_bets_history", "plus_loss": "p_opp_bets_loss",
                                  "plus_finance": "p_opp_bets_finance"}).copy()
    left["response_no"] = (left.opportunity_no + 1).where(left[BET].eq(1)).astype("Int64")
    keys = ["hand_id", "response_no", "actor", "bettor", "street", "fold"]
    right = responses.rename(columns={"action_no": "response_no", "context": "p_ahead_logit_M1",
                                      "history": "p_ahead_history", "plus_loss": "p_ahead_loss",
                                      "plus_finance": "p_ahead_finance"})
    cols = [*keys, TARGET, "p_ahead_logit_M1", "p_ahead_history", "p_ahead_loss", "p_ahead_finance"]
    linked = left.merge(right[cols], on=keys, how="left", validate="many_to_one", indicator=True)
    if (not linked._merge.eq("both").eq(linked[BET].eq(1)).all()
            or linked[BET].sum() != len(responses)
            or linked.loc[linked[BET].eq(1)].duplicated(keys).any()):
        raise ValueError("A bet and its response failed to align")
    return linked.drop(columns="_merge")


def observed_loss_gaps(linked, draws=5000):
    """Unadjusted rate differences after a loss of 10 BB or more, excluding cold starts."""
    known = linked.dropna(subset=["large_loss_last"])
    families = sorted(known.family.unique())
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(families), np.full(len(families), 1/len(families)), draws)
    rows = []
    for target in [BET, TARGET]:
        rates, sizes, resamples = [], [], []
        for flag in [0, 1]:
            part = known.loc[known.large_loss_last.eq(flag)].dropna(subset=[target])
            counts = part.groupby("family")[target].agg(["sum", "size"]).reindex(families, fill_value=0)
            sizes.append(len(part))
            rates.append(part[target].mean())
            den = weights @ counts["size"].to_numpy()
            resamples.append((weights @ counts["sum"].to_numpy()) / np.where(den > 0, den, np.nan))
        low, high = np.nanquantile(resamples[1] - resamples[0], [.025, .975])
        rows.append(dict(target=target, other_n=sizes[0], loss_n=sizes[1], other_rate=rates[0],
                         loss_rate=rates[1], difference=rates[1]-rates[0], low=low, high=high))
    return pd.DataFrame(rows)


def run():
    dev, players = load_development()
    responses, penalties = frozen_folds(dev)
    responses["logit_strength"] = baseline_logit(responses).ravel()
    actions = action_frame(players, responses.groupby("family").fold.first())
    opportunity_oof = compare_finance(actions, players, BET, ACTION_B, penalties)
    response_oof = compare_finance(responses, players, TARGET, LOGIT_B, penalties)
    check = pd.read_csv(RESULTS / "oof.csv").sort_values(KEY)
    np.testing.assert_allclose(response_oof.context, check.logit_M1, atol=1e-6)
    tables = {"probabilities": link_predictions(opportunity_oof, response_oof)}
    for key, function, options in [("metrics", metrics, {"methods": METHODS}),
                                   ("paired_gains", improvements, {"comparisons": PAIRS})]:
        tables[key] = pd.concat([
            function(rows, target=target, **options).assign(target=target)
            for rows, target in [(opportunity_oof, BET), (response_oof, TARGET)]
        ], ignore_index=True)
    tables["observed_loss_gaps"] = observed_loss_gaps(tables["probabilities"])
    save_tables(tables, DEST)
    return tables


if __name__ == "__main__":
    tables = run()
    print(tables["metrics"].to_string(index=False))
    print(tables["paired_gains"].to_string(index=False))
    print(tables["probabilities"].groupby("large_loss_last", dropna=False).target_bet.agg(["size","mean"]))
