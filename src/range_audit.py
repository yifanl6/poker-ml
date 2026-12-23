"""Compare the prefix-only interface with the predictions from chronological replay."""

import numpy as np
import pandas as pd
from src.multiway import KEY, load
from src.ranges import OUT, RangeModel, INDEX, HOLDINGS, parse_cards
from src.range_report import read_scores


def verify_live():
    tables = load()
    rows = tables["decisions"]
    cards = {
        (r.hand_id, r.seat): HOLDINGS[INDEX[frozenset(parse_cards(r.cards))]]
        for r in tables["private"].itertuples()
    }
    scores = read_scores().set_index(KEY + ["opponent"])
    # Check every multiway postflop row and additional examples from all streets.
    multi = rows.n_active.gt(2) & rows.street.ne("preflop")
    sample = rows[~multi].groupby(["fold", "street"]).sample(n=30, random_state=42)
    chosen = pd.concat([rows[multi], sample]).sort_values(KEY)
    checks = []
    for fold, d in chosen.groupby("fold"):
        model = RangeModel.load(OUT / f"fold_{fold}.json.gz")
        if fold in model.folds:
            raise ValueError("Attempted to evaluate an in-sample model")
        errors = []
        for r in d.itertuples():
            moves = r.public_history.split("|") if r.public_history else []
            ranges = model.predict(r.actor, r.hero_cards, moves)
            if set(ranges) != set(r.active.split()) - {r.actor}:
                raise ValueError("Missing opponent")
            for seat, dist in ranges.items():
                expected = scores.at[(r.hand_id, r.action_no, seat), "full"]
                (p,) = dist.probability[dist.holding.eq(cards[r.hand_id, seat])]
                errors.append(abs(p - expected))
        if not np.isfinite(errors).all() or max(errors) > 1e-12:
            raise ValueError(f"Live mismatch in fold {fold} with max error {max(errors)}")
        checks.append(dict(fold=fold, decisions=len(d), opponents=len(errors), max_error=max(errors)))
    pd.DataFrame(checks).to_csv(OUT / "live_checks.csv", index=False)
    return pd.DataFrame(checks)


if __name__ == "__main__":
    print(verify_live())
