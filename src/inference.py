"""Local inference from hero cards and observed public PHH actions only."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from src.replay import SEATS, STREETS, new_state, replay_hand
from src.strength import card_strings, hand_strength

# Keep the frozen research pipeline (including training libraries) out of the API.
BET, TARGET = "target_bet", "target_ahead"
KINDS = ("fold", "check", "call", "bet", "raise", "board")
CONT = ("log_pot_bb", "log_paid_bb", "log_call_bb", "wager_fraction", "active_before")
CHANNELS = (*KINDS, "hero", "opponent", "other", "dealer", *STREETS.values(), *CONT)

BUNDLE = Path(__file__).resolve().parents[1] / "artifacts/gru_v1.zip"
TABLE = dict(variant="NT", players=SEATS, antes=[0]*6, starting_stacks=[10_000]*6,
             blinds_or_straddles=[50, 100, 0, 0, 0, 0], source_path="public prefix")


@dataclass(frozen=True)
class Observation:
    target: str
    snapshot: dict
    events: np.ndarray


@dataclass(frozen=True)
class Forecast:
    target: str
    probability: float
    hero: str
    opponent: str
    street: str
    pot: int
    event_count: int


def _next_seat(frames):
    """Track who still owes action. Preflop starts after the big blind."""
    pending = list(SEATS[2:] + SEATS[:2])
    for frame in frames[1:]:
        state = frame.state
        if frame.kind == "board":
            if pending or len(state.active) < 2:
                raise ValueError("Board dealt before betting closed or after hand ended")
            pending = list(state.active)
        else:
            seat = frame.raw.split()[0]
            if not pending or pending.pop(0) != seat:
                raise ValueError("Action out of turn")
            if frame.kind in ("bet", "raise"):
                i = state.active.index(seat)
                pending = list(state.active[i+1:] + state.active[:i])
        pending = [s for s in pending if state.stacks[SEATS.index(s)] > 0]
        if len(state.active) == 1:
            pending.clear()
    if not pending:
        raise ValueError("No pending betting decision")
    return pending[0]


def public_events(frames, hero, opponent):
    """Serving equivalent of the frozen src.sequences.prefix, tested against it."""
    roles = {hero: "hero", opponent: "opponent", None: "dealer"}
    events = []
    for before, after in zip(frames, frames[1:]):
        if after.kind not in KINDS:
            continue
        s, t = before.state, after.state
        seat = None if after.kind == "board" else after.raw.split()[0]
        active = (after.kind, roles.get(seat, "other"), t.street)
        flags = [name in active for name in CHANNELS[:-len(CONT)]]
        chips = [s.pot, t.pot - s.pot, s.to_call(seat) if seat else 0]
        fraction = t.last_wager.pot_fraction if after.kind in ("bet", "raise") else 0
        events.append([*flags, *np.log1p(np.asarray(chips) / 100), fraction, len(s.active)])
    return np.asarray(events, dtype=np.float32)


def observe(hero, cards, actions):
    """Build features from public actions ending immediately before the decision."""
    actions = list(actions)
    for raw in actions:
        fields = raw.split()
        if len(fields) < 2 or fields[1] not in {"db", "cc", "f", "cbr"}:
            raise ValueError("Supply only public betting actions and board deals")
    frames = replay_hand(dict(TABLE, actions=actions))
    last = frames[-1]
    s = last.state
    if not s.board or len(s.active) != 2 or hero not in s.active:
        raise ValueError("Need two active players postflop, including hero")
    opponent, = (seat for seat in s.active if seat != hero)
    acting = _next_seat(frames)
    if not max(s.contributions) and acting == opponent and all(s.stacks[i] for i in
            (SEATS.index(hero), SEATS.index(opponent))):
        target = BET
        extras = dict(checked_to=int(last.kind == "check"),
                      prior_aggressor=int(s.last_wager is not None and s.last_wager.seat == opponent),
                      paired_board=int(len({c[0] for c in s.board}) < len(s.board)),
                      max_suit_count=max(Counter(c[1] for c in s.board).values()))
    elif (acting == hero and last.kind == "bet" and s.street_aggressor == opponent
          and s.to_call(hero) > 0):
        target = TARGET
        extras = {"last_wager_fraction": s.last_wager.pot_fraction}
    else:
        raise ValueError("Expected opponent's opening opportunity or hero facing an opening bet")
    result = hand_strength(cards, s.board)
    p = np.clip(result["p_ahead"], 1e-6, 1-1e-6)
    z = float(np.log(p / (1 - p)))
    snapshot = dict(actor=hero, bettor=opponent, street=s.street, pot=s.pot,
                    logit_strength=z, p_tie=result["p_tie"], **extras)
    return Observation(target, snapshot, public_events(frames, hero, opponent))


def before_action(hand, action_no, hero):
    """One-based cutoff. Ignore other private deals and every action from the cutoff onward."""
    new_state(hand)  # Validate the six-seat table and blind structure.
    if hand.get("min_bet", 100) != 100 or not 1 <= action_no <= len(hand["actions"])+1:
        raise ValueError("Unexpected minimum bet or action number")
    cards, public = None, []
    for raw in hand["actions"][:action_no-1]:
        fields = raw.split()
        if fields[:2] == ["d", "dh"]:
            if fields[2] == hero:
                if cards is not None or len(fields) != 4:
                    raise ValueError("Invalid hero deal")
                cards = card_strings(fields[3])
        else:
            public.append(raw)
    if cards is None:
        raise ValueError("Hero cards missing before cutoff")
    return observe(hero, cards, public)


def _snapshot(values, spec):
    if set(values) != set(spec["features"]):
        raise ValueError("Unexpected snapshot columns")
    numeric = np.asarray([values[name] for name in spec["numeric"]], dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Incomplete snapshot")
    z = (numeric - spec["mean"]) / spec["scale"]
    flags = []
    for name, levels in spec["categories"]:
        if values[name] not in levels:
            raise ValueError(f"Unknown {name}")
        flags.extend(values[name] == level for level in levels)
    return np.asarray([*z, *flags], dtype=np.float32)


def _events(events, spec):
    e = np.array(events, dtype=np.float32, copy=True)
    if e.ndim != 2 or e.shape[1] != len(CHANNELS) or not len(e) or not np.isfinite(e).all():
        raise ValueError("Invalid event sequence")
    # Match the training scaler's two in-place float32 operations before padding.
    e[:, -len(CONT):] -= np.asarray(spec["event_mean"])
    e[:, -len(CONT):] /= np.asarray(spec["event_scale"])
    return e


class Predictor:
    """Load once. Only the bundle and project code are required for inference."""

    def __init__(self, path=BUNDLE):
        import torch
        from src.networks import GRU
        from src.sequences import FEATURES

        self.models = {}
        with ZipFile(path) as archive, torch.random.fork_rng(devices=[]):
            meta = json.loads(archive.read("manifest.json"))
            if (meta["format"] != 1 or meta["channels"] != list(CHANNELS)
                    or meta["continuous"] != list(CONT) or meta["seeds"] != [42,123,456]
                    or meta["calibration"] != "identity" or set(meta["tasks"]) != {BET,TARGET}):
                raise ValueError("Incompatible inference bundle")
            for target, spec in meta["tasks"].items():
                names = spec["numeric"] + [f"{k}_{v}" for k, levels in spec["categories"] for v in levels]
                if spec["features"] != FEATURES[target] or spec["encoded"] != names:
                    raise ValueError("Incompatible snapshot schema")
                models = []
                for seed in meta["seeds"]:
                    name = f"{target}_{seed}.pt"
                    payload = archive.read(name)
                    if hashlib.sha256(payload).hexdigest() != spec["weights"][name]:
                        raise ValueError("Weight checksum mismatch")
                    model = GRU(len(names), len(CHANNELS), **meta["network"])
                    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                    model.load_state_dict(state)
                    models.append(model.eval().requires_grad_(False))
                self.models[target] = models
        self.metadata = meta

    def seed_probabilities(self, target, snapshots, events):
        """Score one target in a batch with the original event lengths."""
        import torch
        from torch.nn.utils.rnn import pad_sequence

        if not len(snapshots) or len(snapshots) != len(events):
            raise ValueError("Unequal or empty input batches")
        spec = self.metadata["tasks"][target]
        x = torch.from_numpy(np.stack([_snapshot(row, spec) for row in snapshots]))
        seq = [torch.from_numpy(_events(e, spec)) for e in events]
        padded = pad_sequence(seq, batch_first=True)
        lengths = torch.tensor([len(e) for e in seq])
        result = torch.stack([m(x, padded, lengths).sigmoid() for m in self.models[target]], 1)
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite model output")
        return result.numpy()

    def predict(self, observation):
        d = observation.snapshot
        scores = self.seed_probabilities(observation.target, [d], [observation.events])
        return Forecast(observation.target, float(scores.mean(dtype=float)), d["actor"],
                        d["bettor"], d["street"], d["pot"], len(observation.events))

    def before_action(self, hand, action_no, hero):
        return self.predict(before_action(hand, action_no, hero))

    def forecast(self, hero, cards, actions):
        return self.predict(observe(hero, cards, actions))
