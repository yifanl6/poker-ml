"""Evaluate river strategies against specified defenders with exact holding weights."""

import numpy as np
import pandas as pd

from src.equity_study import decisions
from src.expected_value import Decision, Models, choose
from src.multiway import KEY, BB, OUT as MULTIWAY
from src.ranges import buckets
from src.response_cv import data, FOLDS

OUT = MULTIWAY.parent / "strategy"
DEFENDERS = {"Loose": 0.20, "Middle": 0.35, "Tight": 0.50}
STRATEGIES = ("Check", "Half pot", "Screened", "Unrestricted")


def cohort():
    rows = data()
    match = rows.loc[
        (rows.street == "river")
        & (rows.n_active == 2)
        & (rows.situation == "unopened")
        & (rows.n_behind == 0),
        KEY + ["pot"],
    ]
    d = match.merge(decisions(), on=KEY, validate="one_to_one", how="left")
    if d.isna().any().any() or not d.hand_id.is_unique or not d.public_history.str.endswith(" cc").all():
        raise ValueError("Expected one checked-to closing decision per hand")
    return d


def policy_moves(table):
    """Select using public forecasts, never the recorded response or opposing cards."""
    if table.index[0] != "check" or not table.action.isin(["bet", "check"]).all():
        raise ValueError("A river check-back must be available")
    options = table[table.action.eq("bet") & table.eligible]
    half = (options.fraction - 0.5).abs().idxmin() if len(options) else "check"
    return {
        "Check": "check",
        "Half pot": half,
        "Screened": choose(table),
        "Unrestricted": table.ev_bb.idxmax(),
    }


def defender(strength, price, threshold, can_raise):
    """Known synthetic probabilities in fold, call, raise order."""
    cont = 1 / (1 + np.exp(-10 * (strength - threshold - price)))
    raise_rate = np.where(can_raise, np.where(strength >= 0.9, 0.45, 0.03), 0.0)
    return 1 - cont, cont * (1 - raise_rate), cont * raise_rate


def payoff(share, pot, bet, probabilities):
    """Net in chips. Hero folds to raises, returning none of the new bet."""
    fold, call, raise_prob = probabilities
    return fold * pot + call * (share * (pot + 2 * bet) - bet) - raise_prob * bet


def scenario_values(d, table, threshold):
    """Expected values by action under the same prior range and one known defender."""
    if not d.exact or d.row["n_behind"] != 0 or d.row["situation"] != "unopened":
        raise ValueError("Expected a heads-up river with no further action after checking")
    ids = next(iter(d.ids.values()))
    strength = (buckets(d.state.board)[0][ids] + 0.5) / 10
    share = d.shares(d.state.active)
    pot = d.state.pot
    values = []
    for r in table.itertuples():
        if r.action == "check":
            v = pot * share
        else:
            price = r.cost / (pot + 2 * r.cost)
            probs = defender(strength, price, threshold, r.cost < d.row["stack"])
            v = payoff(share, pot, r.cost, probs)
        values.append(d.mass @ v / BB)
    return pd.Series(values, index=table.index)


def evaluate_one(d):
    table = d.evaluate()
    moves = policy_moves(table)
    values = {name: scenario_values(d, table, cutoff) for name, cutoff in DEFENDERS.items()}
    results = []
    for name, ev in values.items():
        for policy, move in moves.items():
            row = table.loc[move]
            results.append(
                dict(
                    defender=name,
                    strategy=policy,
                    move=move,
                    support=row.support,
                    cost=row.cost,
                    predicted_bb=row.ev_bb,
                    ev_bb=ev[move],
                    delta_bb=ev[move] - ev["check"],
                    regret_bb=ev.max() - ev[move],
                    screen_cost_bb=ev.max() - ev[table.eligible].max(),
                )
            )
    return results


def simulate():
    """Lock every choice before reading the recorded opponent cards."""
    records = []
    d = cohort()
    for fold, part in d.groupby("fold"):
        models = Models.load(fold)
        for r in part.itertuples():
            spot = Decision(models, r.actor, r.hero_cards, r.public_history.split("|"))
            if spot.state.pot != r.pot:
                raise ValueError("Reconstruction mismatch")
            for result in evaluate_one(spot):
                records.append(
                    dict(hand_id=r.hand_id, action_no=r.action_no, fold=fold, family=r.family, **result)
                )
        print(f"Fold {fold} evaluated {len(part)} river decisions", flush=True)
    results = pd.DataFrame(records)
    validate(results, d)
    OUT.mkdir(exist_ok=True, parents=True)
    results.to_csv(OUT / "scenarios.csv.gz", index=False)
    return results


def validate(d, rows):
    key = KEY + ["family", "fold"]
    expected = (
        rows[key]
        .merge(pd.DataFrame({"strategy": STRATEGIES}), how="cross")
        .merge(pd.DataFrame({"defender": list(DEFENDERS)}), how="cross")
    )
    cols = key + ["strategy", "defender"]
    pd.testing.assert_frame_equal(
        d[cols].sort_values(cols, ignore_index=True),
        expected.sort_values(cols, ignore_index=True),
        check_dtype=False,
    )
    if (
        d.groupby(KEY + ["strategy"]).move.nunique().max() != 1
        or not d.loc[d.strategy.eq("Check"), "delta_bb"].eq(0).all()
        or d.regret_bb.min() < -1e-9
        or not d.loc[d.strategy.ne("Unrestricted"), "support"].isin(["passive", "covered"]).all()
        or not np.isfinite(d[["ev_bb", "delta_bb", "regret_bb", "screen_cost_bb", "predicted_bb"]])
        .all()
        .all()
    ):
        raise ValueError("Invalid strategy comparison")


def read():
    d = pd.read_csv(OUT / "scenarios.csv.gz", dtype={"family": str})
    validate(d, cohort())
    return d


if __name__ == "__main__":
    simulate()
