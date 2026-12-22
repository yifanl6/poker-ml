"""Opponent sequences of completed hands, strictly before each decision hand."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.behavior import GROUP, order_hands
from src.sequences import DATA, OUT as NEURAL, load

OUT = NEURAL.parent / "cross_hand"
WINDOW = 20
BEHAVIOR = ["vpip", "pfr", "postflop_actions", "aggressive", "bet_count", "bet_sum"]
MONEY = ["profit_bb", "loss_10", "win_10"]
COLUMNS = BEHAVIOR + MONEY
SCALE = [COLUMNS.index(x) for x in ["postflop_actions", "aggressive", "bet_count", "bet_sum", "profit_bb"]]


def development_players():
    manifest = pd.read_csv(DATA / "interim/behavior_priors.csv", dtype={"family": str})
    allowed = set(manifest.loc[manifest.split.isin(["train","validation"]), "family"])
    players = pd.read_csv(DATA / "interim/player_hands.csv", dtype={"source_folder": str})
    players["family"] = players.source_folder.str.removesuffix("b")
    players = players.loc[players.family.isin(allowed)]
    if len(allowed) != 57 or allowed.intersection(manifest.loc[manifest.split.eq("test"), "family"]):
        raise ValueError("Unexpected development recordings")
    return order_hands(players)


@dataclass
class History:
    players: pd.DataFrame
    current: np.ndarray
    indices: np.ndarray
    lengths: np.ndarray

    def previous(self, i):
        return self.players.iloc[self.indices[i, :self.lengths[i]]]


def history_index(rows, players):
    """Resolve today's seat once, then walk back through the same player and folder."""
    p = order_hands(players)
    p["loss_10"] = p.profit_bb.le(-10).astype(int)
    p["win_10"] = p.profit_bb.ge(10).astype(int)
    key = ["source_path", "hand_id", "seat"]
    lookup = rows[["source_path", "hand_id", "bettor"]].rename(columns={"bettor": "seat"})
    current = pd.MultiIndex.from_frame(p[key]).get_indexer(pd.MultiIndex.from_frame(lookup))
    if (current < 0).any() or not np.array_equal(p.family.to_numpy()[current], rows.family.to_numpy()):
        raise ValueError("Unmatched player or recording")
    seen = p.groupby(GROUP, sort=False).cumcount().to_numpy()[current]
    np.testing.assert_array_equal(seen, rows.hands_seen)
    lengths = np.minimum(seen, WINDOW)
    offsets = np.arange(WINDOW)
    ids = np.where(offsets < lengths[:, None], (current-lengths)[:, None] + offsets, -1)
    valid = ids >= 0
    for col in GROUP:
        values = p[col].to_numpy()
        if not np.all(~valid | (values[ids] == values[current, None])):
            raise ValueError("History crossed a player or folder boundary")
    if not np.all(~valid | (p.hand.to_numpy()[ids] < p.hand.to_numpy()[current, None])):
        raise ValueError("History includes current or future hand")
    flag = np.where(seen > 0, p.loss_10.to_numpy()[current-1], np.nan)
    np.testing.assert_allclose(flag, rows.large_loss_last.to_numpy(float), equal_nan=True)
    return History(p, current, ids, lengths)


@lru_cache(maxsize=2)
def dataset(target):
    rows, events = load(target)
    p = development_players()
    if set(rows.family) != set(p.family):
        raise ValueError("Development data mismatch")
    return rows, events, history_index(rows, p)


def scale_history(history, fit_indices):
    """Fit each continuous channel on unique past hands in the fit windows only."""
    raw = history.players[COLUMNS].to_numpy(dtype=np.float32)
    profit = COLUMNS.index("profit_bb")
    raw[:, profit] = np.arcsinh(raw[:, profit])
    used = np.unique(history.indices[fit_indices])
    fit = used[used >= 0]
    scaler = StandardScaler().fit(raw[fit][:, SCALE])
    raw[:, SCALE] = scaler.transform(raw[:, SCALE])
    return raw


def windows(history, values, indices, arm, seed):
    """Shuffle whole tokens consistently for repeated decisions on a given player-hand."""
    ids = history.indices[indices].copy()
    lengths = history.lengths[indices]
    if arm == "shuffled":
        rng = np.random.default_rng(seed)
        unique, inverse = np.unique(history.current[indices], return_inverse=True)
        noise = rng.random((len(unique), WINDOW))[inverse]
        noise[ids < 0] = 2
        ids = np.take_along_axis(ids, noise.argsort(axis=1), axis=1)
    elif arm not in ("ordered", "behavior"):
        raise ValueError(arm)
    tokens = values[ids]  # Advanced indexing copies, so masking leaves the shared array intact.
    tokens[ids < 0] = 0
    if arm == "behavior":
        tokens[:, :, len(BEHAVIOR):] = 0
    return tokens, lengths


def metadata(rows, history):
    p, idx = history.players, history.current
    data = rows[["hand_id","action_no","family","fold","street","bettor","hands_seen","large_loss_last"]].copy()
    data["player"] = p.player.to_numpy()[idx]
    data["history_length"] = history.lengths
    known = history.lengths > 0
    data["last_profit_bb"] = np.where(known, p.profit_bb.to_numpy()[idx-1], np.nan)
    data["prior_hand_id"] = np.where(known, p.hand_id.to_numpy()[idx-1], None)
    data["outcome"] = np.select([~known, data.last_profit_bb.le(-10), data.last_profit_bb.ge(10)],
                                ["unknown", "large loss", "large win"], default="other")
    return data
