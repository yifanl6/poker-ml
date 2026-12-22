"""Causal PHH event prefixes for the two development tasks from notebook 09."""
import numpy as np
import pandas as pd

from src.grouped_cv import DATA, KEY, OUTPUT, TARGET, baseline_logit, load_development
from src.logit_m1 import LOGIT_B, frozen_folds
from src.opponent_actions import ACTION_B, BET, action_frame
from src.replay import STREETS, read_hand, replay_hand

OUT = OUTPUT.parent / "neural"
FEATURES = {TARGET: LOGIT_B, BET: ACTION_B}
KINDS = ("fold", "check", "call", "bet", "raise", "board")
ROLES = ("hero", "opponent", "other", "dealer")
CONT = ("log_pot_bb", "log_paid_bb", "log_call_bb", "wager_fraction", "active_before")
CHANNELS = (*KINDS, *ROLES, *STREETS.values(), *CONT)


def encode_event(before, after, hero, opponent):
    """Only read public events. Board markers identify the newly opened street."""
    s, t = before.state, after.state
    if after.kind not in KINDS:
        raise ValueError("Expected a public betting action or board deal")
    seat = None if after.kind == "board" else after.raw.split()[0]
    role = {hero: "hero", opponent: "opponent", None: "dealer"}.get(seat, "other")
    flags = [int(name in (after.kind, role, t.street)) for name in CHANNELS[:-len(CONT)]]
    chips = [s.pot, t.pot - s.pot, s.to_call(seat) if seat else 0]
    fraction = t.last_wager.pot_fraction if after.kind in ("bet", "raise") else 0
    return [*flags, *np.log1p(np.asarray(chips) / 100), fraction, len(s.active)]


def prefix(frames, action_no, hero, opponent):
    """PHH action numbers are one-based. Exclude the action being forecast."""
    if not 1 < action_no <= len(frames) or hero == opponent:
        raise ValueError("Invalid cutoff or seats")
    events = [encode_event(frames[i-1], frames[i], hero, opponent)
              for i in range(1, action_no) if frames[i].kind in KINDS]
    if not events:
        raise ValueError("Empty postflop sequence")
    return np.asarray(events, dtype=np.float32)


def verify(frame, target):
    ref = pd.read_csv(OUTPUT.parent / "xgboost" / f"oof_{target}.csv", dtype={"family": str})
    cols = [*KEY, "source_path", "family", "fold", "actor", "bettor", "street", target]
    pd.testing.assert_frame_equal(frame[cols], ref[cols], check_dtype=False)
    if frame.duplicated(KEY).any() or not frame.groupby("family").fold.nunique().eq(1).all():
        raise ValueError("Unexpected group or key")
    return ref


def build():
    dev, players = load_development()
    responses, _ = frozen_folds(dev)
    responses["logit_strength"] = baseline_logit(responses).ravel()
    actions = action_frame(players, responses.groupby("family").fold.first())
    OUT.mkdir(exist_ok=True, parents=True)
    root = DATA / "raw/pluribus"
    for target, rows in [(TARGET, responses), (BET, actions)]:
        cols = [*KEY, "source_path", "family", "fold", "hands_seen", "large_loss_last",
                target, *FEATURES[target]]
        frame = rows[cols].sort_values(KEY, ignore_index=True)
        verify(frame, target)
        sequences = [None] * len(frame)
        for path, group in frame.groupby("source_path"):
            frames = replay_hand(read_hand(root / path, root))
            for row in group.itertuples():
                n = row.action_no
                if target == BET:
                    assert frames[n].kind in ("bet", "check") and frames[n].raw.split()[0] == row.bettor
                    assert int(frames[n].kind == "bet") == row.target_bet
                else:
                    assert frames[n-1].kind == "bet" and frames[n-1].raw.split()[0] == row.bettor
                    assert frames[n].raw.split()[0] == row.actor
                sequences[row.Index] = prefix(frames, n, row.actor, row.bettor)
        frame["length"] = list(map(len, sequences))
        frame.to_csv(OUT / f"rows_{target}.csv", index=False)
        np.savez_compressed(OUT / f"events_{target}.npz", events=np.concatenate(sequences),
                            hand=frame.hand_id.to_numpy(dtype=str), action=frame.action_no,
                            lengths=frame.length, channels=CHANNELS)
        print(target, len(frame), frame.length.describe().to_dict(), flush=True)


def load(target):
    frame = pd.read_csv(OUT / f"rows_{target}.csv", dtype={"family": str})
    verify(frame, target)
    with np.load(OUT / f"events_{target}.npz") as saved:
        for name, expected in [("hand", frame.hand_id), ("action", frame.action_no),
                               ("lengths", frame.length), ("channels", CHANNELS)]:
            np.testing.assert_array_equal(saved[name], expected)
        events = saved["events"]
    if (events.shape != (frame.length.sum(), len(CHANNELS)) or frame.length.min() < 1
            or not np.isfinite(events).all()):
        raise ValueError("Invalid event storage")
    return frame, np.split(events, frame.length.cumsum().values[:-1])


if __name__ == "__main__":
    build()
