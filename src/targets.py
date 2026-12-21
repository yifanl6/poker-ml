"""Link heads-up decisions to deals and score them on the current street."""

from itertools import combinations

import eval7
import pandas as pd
from tqdm import tqdm

from src.replay import SEATS, decisions, extract_hole_cards, replay_hand
from src.strength import DECK, actual_result, hand_strength


def target_labels(hero, board, opponent):
    """Strict lead is the positive class. Keep ties distinguishable from losses."""
    result = actual_result(hero, board, opponent)
    return {"target_ahead": int(result == "ahead"), "target_tie": int(result == "tie")}


def private_card_lookup(df):
    """Index deals by relative file path and seat. Hand numbers repeat."""
    if not df["source_path"].is_unique:
        raise ValueError("Duplicate hand paths")
    lookup = {}
    for hand in df.itertuples(index=False):
        holes = extract_hole_cards(hand.actions)
        if set(holes) != set(SEATS) or len(set(sum(holes.values(), ()))) != 12:
            raise ValueError(f"Expected six distinct two-card hands in {hand.source_path}")
        for seat, cards in holes.items():
            lookup[hand.source_path, seat] = cards
    return lookup


def prediction_opportunities(df):
    """Select heads-up postflop responses immediately following an opening bet."""
    for hand in df.to_dict("records"):
        frames = replay_hand(hand)
        for row in decisions(hand, frames):
            before = frames[row["action_no"] - 1]
            if not row["board"] or len(row["active"]) != 2 or before.kind != "bet":
                continue
            opponent = row["street_aggressor"]
            if opponent == row["actor"] or opponent not in row["active"] or row["to_call"] <= 0:
                raise ValueError(f"Invalid bettor at {row['source_path']} action {row['action_no']}")
            row.pop("label")  # This is the hero's future action.
            row.pop("hole_cards")  # Reattach by seat from the original hand.
            row["opponent"] = opponent
            row["opponent_player"] = before.state.players[SEATS.index(opponent)]
            yield row


def attach_hero_cards(decisions_df, lookup):
    """Also accept the replay's original hole_cards column and check agreement."""
    cards = [lookup[path, seat] for path, seat in zip(decisions_df.source_path, decisions_df.actor)]
    if "hole_cards" in decisions_df and decisions_df["hole_cards"].tolist() != cards:
        raise ValueError("The hero's cards disagree with the original deal")
    return decisions_df.drop(columns=["hole_cards"], errors="ignore").assign(hero_cards=cards)


def score_observation(row, lookup):
    """Compute the baseline before looking up the opponent's private holding."""
    baseline = hand_strength(row.hero_cards, row.board)
    hidden = lookup[row.source_path, row.opponent]
    labels = target_labels(row.hero_cards, row.board, hidden)
    return {**baseline, **labels}


def score_decisions(decisions_df, lookup, *, progress=True):
    """Return one feature and target row per decision, keeping its original index."""
    if decisions_df.duplicated(["source_path", "action_no"]).any():
        raise ValueError("Repeated decisions")
    rows = tqdm(decisions_df.itertuples(index=False), total=len(decisions_df),
                desc="Scoring decisions", unit="decision", disable=not progress)
    scores = pd.DataFrame.from_records(score_observation(row, lookup) for row in rows)
    scores.index = decisions_df.index
    return pd.concat([decisions_df, scores], axis=1, verify_integrity=True)


def best_five(cards):
    """Cross-check eval7's full hand score by trying each five-card subset."""
    return max(eval7.evaluate(five) for five in combinations([DECK[c] for c in cards], 5))


def validate_targets(scored, lookup):
    """Check denominators, probabilities, seat assignments and every actual label."""
    assert not scored.duplicated(["source_path", "action_no"]).any()
    assert not {"opponent_cards", "opponent_score", "label", "target_result"} & set(scored)
    sizes = scored.street.map({"flop": 3, "turn": 4, "river": 5})
    assert scored.board.map(len).eq(sizes).all()
    totals = (50 - sizes) * (49 - sizes) // 2
    counts = scored[["wins", "ties", "losses"]]
    assert counts.ge(0).all().all() and counts.sum(axis=1).eq(totals).all()
    for name, count in [("p_ahead", "wins"), ("p_tie", "ties"), ("p_behind", "losses")]:
        assert scored[name].between(0, 1).all()
        assert (scored[name] - scored[count] / totals).abs().lt(1e-12).all()
    assert (scored.strength - (scored.wins + scored.ties / 2) / totals).abs().lt(1e-12).all()
    for row in scored.itertuples(index=False):
        assert set(row.active) == {row.actor, row.opponent} and row.actor != row.opponent
        assert row.hero_cards == lookup[row.source_path, row.actor]
        hidden = lookup[row.source_path, row.opponent]
        ours = best_five(row.hero_cards + row.board)
        theirs = best_five(hidden + row.board)
        assert (row.target_ahead, row.target_tie) == (ours > theirs, ours == theirs)
    return int(totals.sum())
