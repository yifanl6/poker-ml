"""Pre-action snapshots for every betting decision in the development recordings."""

from collections import Counter
import json
from pathlib import Path

import pandas as pd

from src.replay import SEATS, read_hand, replay_hand, settle, parse_cards
from src.strength import hand_score

# Serving uses the public betting engine independently of the evaluation toolchain.
ROOT = Path(__file__).resolve().parents[1]
NEURAL = ROOT / "data/processed/neural"
PLAN = ROOT / "config/evaluation_v1.json"
RAW = ROOT / "data/raw/pluribus"
OUT = NEURAL.parent / "multiway"
KEY = ["hand_id", "action_no"]
MOVES = ("fold", "check", "call", "bet", "raise")
TABLES = ("decisions", "opponents", "outcomes", "private")
BB = 100


def development_folds():
    """Reuse the two original family assignments, including paired b folders."""
    plan = json.loads(PLAN.read_text())
    allowed = set(plan["training_families"])
    if len(allowed) != 57 or allowed.intersection(plan["previously_examined"]):
        raise ValueError("Unexpected family split")
    mapping = {}
    for target in ("target_bet", "target_ahead"):
        frame = pd.read_csv(
            NEURAL / f"rows_{target}.csv", dtype={"family": str}, usecols=["family", "fold"]
        ).drop_duplicates()
        if (
            set(frame.family) != allowed
            or frame.family.duplicated().any()
            or set(frame.fold) != set(range(1, 6))
        ):
            raise ValueError("Invalid development folds")
        current = dict(zip(frame.family, frame.fold))
        if mapping and current != mapping:
            raise ValueError("Phase 1 tasks disagree on folds")
        mapping = current
    return mapping


def recordings(folds):
    """Construct allowed paths directly, without scanning excluded recordings."""
    for family, fold in sorted(folds.items()):
        for folder in (family, family + "b"):
            paths = sorted((RAW / folder).glob("*.phh"), key=lambda p: int(p.stem))
            for path in paths:
                hand = read_hand(path, RAW)
                if hand["hand"] != int(path.stem):
                    raise ValueError(f"Hand number mismatch at {path}")
                yield hand, family, fold


def action_space(state, actor, last_increment):
    """Amounts are chips. Aggressive bounds are total street commitments."""
    i = SEATS.index(actor)
    stack, committed = state.stacks[i], state.contributions[i]
    if actor not in state.active or not stack or len(state.active) < 2:
        raise ValueError("Inactive player or no betting decision")
    current, call = max(state.contributions), state.to_call(actor)
    # The action set excludes folding for free. A posted big blind is a live wager.
    actions = ["fold", "call"] if call else ["check"]
    maximum = stack + committed
    minimum = current + last_increment
    other_can_act = any(p != actor and state.stacks[SEATS.index(p)] for p in state.active)
    # In equal-stack hands a short all-in leaves no chips for any further raise.
    aggressive = maximum > current and other_can_act
    if aggressive:
        actions.append("raise" if current else "bet")
    return dict(
        to_call=call,
        street_high=current,
        legal_actions=" ".join(actions),
        min_to=min(maximum, minimum) if aggressive else None,
        max_to=maximum if aggressive else None,
        all_in_only=bool(aggressive and maximum <= minimum),
    )


def snapshot(s, actor, pending, increment, history, last_kind):
    """Use only the state immediately before the decision and the acting seat's cards."""
    space = action_space(s, actor, increment)
    i = SEATS.index(actor)
    if not s.board and not s.street_aggressor:
        situation = "blind option" if not space["to_call"] else "blinds"
    elif not s.street_aggressor:
        situation = "unopened"
    else:
        situation = "facing " + last_kind
    return dict(
        street=s.street,
        board="".join(s.board),
        actor=actor,
        hero_cards="".join(s.holes[i]),
        pot=s.pot,
        stack=s.stacks[i],
        committed=s.contributions[i],
        active=" ".join(s.active),
        n_active=len(s.active),
        pending=" ".join(pending),
        n_behind=len(pending) - 1,
        situation=situation,
        street_aggressor=s.street_aggressor,
        previous_aggressor=s.last_wager.seat if s.last_wager else None,
        last_wager_fraction=s.last_wager.pot_fraction if s.street_aggressor else None,
        last_full_increment=increment,
        public_history="|".join(history),
        **space,
    )


def opponent_views(s, actor, pending, previous, counts):
    """Include every live opponent, even players who are all-in or have already acted."""
    for seat in s.active:
        if seat == actor:
            continue
        i = SEATS.index(seat)
        yield dict(
            opponent=seat,
            opponent_player=s.players[i],
            stack=s.stacks[i],
            committed=s.contributions[i],
            all_in=s.stacks[i] == 0,
            still_to_act=seat in pending,
            acts_later_postflop=seat > actor,
            last_action=previous.get(seat),
            actions_so_far=counts[seat],
            street_aggressor=s.street_aggressor == seat,
        )


def outcome(s, frame, actor, space):
    """Keep observed choices, sizes and private-card labels out of predictor tables."""
    i = SEATS.index(actor)
    aggressive = frame.kind in ("bet", "raise")
    amount = frame.state.contributions[i] if aggressive else None
    if frame.kind not in space["legal_actions"].split() or (
        aggressive and not space["min_to"] <= amount <= space["max_to"]
    ):
        raise ValueError(f"Recorded action outside bounds at {frame.number}")
    lead = tied = stronger = None
    if s.board:
        hero = hand_score(s.holes[i], s.board)
        rivals = [hand_score(s.holes[SEATS.index(p)], s.board) for p in s.active if p != actor]
        stronger = sum(v > hero for v in rivals)
        lead, tied = int(hero > max(rivals)), int(hero == max(rivals))
    return dict(
        action=frame.kind,
        paid=frame.state.pot - s.pot,
        wager_to=amount,
        wager_fraction=frame.state.last_wager.pot_fraction if aggressive else None,
        went_all_in=frame.state.stacks[i] == 0,
        target_ahead=lead,
        tied_for_best=tied,
        stronger_opponents=stronger,
    )


class BettingRound:
    """Track outstanding turns through a public prefix, including raises and checks."""

    def __init__(self):
        self.pending = list(SEATS[2:] + SEATS[:2])
        self.increment = BB
        self.last_kind = None
        self.history = []
        self.previous = {}
        self.counts = Counter()

    def view(self, state):
        if not self.pending:
            raise ValueError("No pending decision")
        actor = self.pending[0]
        row = snapshot(state, actor, self.pending, self.increment, self.history, self.last_kind)
        opponents = list(opponent_views(state, actor, self.pending, self.previous, self.counts))
        return row, opponents

    def advance(self, before, frame):
        state = frame.state
        if frame.kind == "board":
            if self.pending or len(state.active) < 2:
                raise ValueError("Unexpected street transition")
            self.pending = list(state.active)
            self.increment, self.last_kind = BB, None
        elif frame.kind in MOVES:
            if not self.pending or self.pending[0] != frame.raw.split()[0]:
                raise ValueError(f"Incorrect turn at action {frame.number}")
            actor = self.pending.pop(0)
            if frame.kind in ("bet", "raise"):
                change = max(state.contributions) - max(before.state.contributions)
                if change < self.increment and state.stacks[SEATS.index(actor)]:
                    raise ValueError("Undersized wager without an all-in")
                self.increment = max(self.increment, change)
                self.last_kind = frame.kind
                i = state.active.index(actor)
                self.pending = list(state.active[i + 1 :] + state.active[:i])
            self.previous[actor] = frame.kind
            self.counts[actor] += 1
        else:
            return
        self.history.append(frame.raw)
        self.pending = [p for p in self.pending if state.stacks[SEATS.index(p)]]
        if len(state.active) <= 1:
            self.pending.clear()


def public_round(actions):
    """Replay a public prefix and retain the turn queue for hypothetical actions."""
    actions = list(actions)
    for raw in actions:
        fields = raw.split()
        if len(fields) < 2 or fields[1] not in {"db", "cc", "f", "cbr"}:
            raise ValueError("Expected board deals and betting actions only")
    hand = dict(
        variant="NT",
        players=SEATS,
        antes=[0] * 6,
        starting_stacks=[10_000] * 6,
        blinds_or_straddles=[50, 100, 0, 0, 0, 0],
        source_path="public prefix",
        actions=actions,
    )
    frames = replay_hand(hand)
    tracker = BettingRound()
    for before, frame in zip(frames, frames[1:]):
        if frame.kind == "board":
            expected = {0: 3, 3: 4, 4: 5}.get(len(before.state.board))
            if len(frame.state.board) != expected:
                raise ValueError("Invalid public board transition")
        elif frame.kind == "fold" and not before.state.to_call(frame.raw.split()[0]):
            raise ValueError("Folding for free is outside the modeled action set")
        tracker.advance(before, frame)
    s = frames[-1].state
    if len(set(s.board)) != len(s.board):
        raise ValueError("Duplicate visible card")
    return s, tracker


def public_response(actions):
    """Identify the next actor and rebuild a decision without any hole cards."""
    s, tracker = public_round(actions)
    row, rivals = tracker.view(s)
    row.pop("hero_cards")
    return row, rivals


def public_decision(hero, cards, actions):
    """Rebuild the acting player's view from just their deal and past public actions."""
    cards = "".join(cards)
    if hero not in SEATS or len(parse_cards(cards)) != 2:
        raise ValueError("Expected a seat and two cards")
    row, rivals = public_response(actions)
    visible = parse_cards(cards + row["board"])
    if len(set(visible)) != len(visible):
        raise ValueError("Duplicate visible card")
    if hero != row["actor"]:
        raise ValueError("Hero has no decision at this cutoff")
    row["hero_cards"] = cards
    return row, rivals


def extract_hand(hand, family, fold):
    """Read the state before the action. Use the action itself only for labels and replay."""
    folder = hand["source_folder"]
    if folder.removesuffix("b") != family or hand.get("min_bet", BB) != BB:
        raise ValueError("Expected original family and 100-chip minimum")
    hand_id = f"{folder}_{hand['hand']}"
    frames = replay_hand(hand)
    result = {name: [] for name in TABLES}
    tracker = BettingRound()
    for before, frame in zip(frames, frames[1:]):
        if sum(frame.state.stacks) + frame.state.pot != 60_000:
            raise ValueError(f"Chip imbalance in {hand_id}")
        if frame.kind in MOVES:
            key = dict(hand_id=hand_id, action_no=frame.number)
            view, rivals = tracker.view(before.state)
            result["decisions"].append(
                dict(
                    **key,
                    family=family,
                    fold=fold,
                    source_folder=folder,
                    source_path=hand["source_path"],
                    **view,
                )
            )
            result["opponents"].extend(dict(**key, **v) for v in rivals)
            label = outcome(before.state, frame, view["actor"], view)
            result["outcomes"].append(dict(**key, **label))
        tracker.advance(before, frame)
    end = frames[-1].state
    if (
        tracker.pending
        or any(len(cards) != 2 for cards in end.holes)
        or len(set(sum(end.holes, ()) + end.board)) != 12 + len(end.board)
    ):
        raise ValueError(f"Incomplete hand or duplicate card in {hand_id}")
    settle(hand, end)
    result["private"] = [
        dict(hand_id=hand_id, seat=p, cards="".join(cards))
        for p, cards in zip(SEATS, end.holes, strict=True)
    ]
    return result


def build():
    parts = {name: [] for name in TABLES}
    for hand, family, fold in recordings(development_folds()):
        for name, values in extract_hand(hand, family, fold).items():
            parts[name].extend(values)
    tables = {k: pd.DataFrame(v) for k, v in parts.items()}
    for name, cols in [
        ("decisions", ["min_to", "max_to"]),
        ("outcomes", ["target_ahead", "tied_for_best", "stronger_opponents", "wager_to"]),
    ]:
        for col in cols:
            tables[name][col] = tables[name][col].astype("Int64")
    return tables


def save(tables, folder=OUT):
    folder.mkdir(exist_ok=True, parents=True)
    for name in TABLES:
        tables[name].to_csv(
            folder / f"{name}.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 3}
        )


def load(folder=OUT):
    result = {}
    for name in TABLES:
        types = {}
        if name == "decisions":
            types = dict(family=str, source_folder=str, min_to="Int64", max_to="Int64")
        if name == "outcomes":
            types = {
                k: "Int64" for k in ["target_ahead", "tied_for_best", "stronger_opponents", "wager_to"]
            }
        result[name] = pd.read_csv(folder / f"{name}.csv.gz", dtype=types)
    for col in ["board", "public_history"]:
        result["decisions"][col] = result["decisions"][col].fillna("")
    return result
