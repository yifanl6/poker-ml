"""Postflop bet and raise candidates, size comparisons and training support."""

from dataclasses import dataclass
import gzip
import json
from math import floor, isfinite, log1p
from pathlib import Path

import pandas as pd

from src.multiway import BB, public_response
from src.response import features, context, softmax

BUNDLE = Path(__file__).resolve().parents[1] / "artifacts/sizing_v1.json.gz"
GRID = (0.25, 0.5, 0.75, 1.0, 1.5)
WINDOW = 0.10
MIN_HANDS, MIN_FAMILIES = 30, 10


def candidates(row, fractions=GRID):
    """Return distinct legal total street commitments with their realized fractions."""
    if row["street"] == "preflop":
        raise ValueError("Sizing study is postflop")
    lo, hi = row["min_to"], row["max_to"]
    if lo is None:
        return {}
    high = row["street_high"]
    after_call = row["pot"] + row["to_call"]
    amounts = {lo, hi}
    for fraction in fractions:
        if not isfinite(fraction) or fraction <= 0:
            raise ValueError("Invalid fraction")
        to = high + floor(fraction * after_call + 0.5)
        if lo <= to <= hi:
            amounts.add(to)
    return {to: (to - high) / after_call for to in sorted(amounts)}


def wager_context(row):
    """Recover the pot after the aggressor matches and before adding their increment."""
    if row["street"] == "preflop" or not row["situation"].startswith("facing"):
        raise ValueError("Expected a postflop response to a wager")
    line = row["public_history"].split("|")
    index = max(i for i, x in enumerate(line) if " cbr " in x)
    before, _ = public_response(line[:index])
    amount = int(line[index].split()[-1])
    denominator = before["pot"] + before["to_call"]
    fraction = (amount - before["street_high"]) / denominator
    if abs(fraction - float(row["last_wager_fraction"])) > 1e-10:
        raise ValueError("Wager fraction mismatch")
    return denominator, fraction, index == len(line) - 1


def inputs(row):
    """Return matched features and the extra information supplied by price."""
    denominator, fraction, direct = wager_context(row)
    common = features(row)
    for name in (
        "log_pot_bb",
        "log_stack_pot",
        "log_call_bb",
        "call_share",
        "log_wager_fraction",
        "all_in_only",
    ):
        common.pop(name, None)
    common["log_pre_size_pot"] = log1p(denominator / BB)
    common["direct"] = float(direct)
    change = log1p(fraction)
    extra = dict(
        log_size=change,
        price=row["to_call"] / (row["pot"] + row["to_call"]),
        log_size_multi=change * (row["n_active"] > 2),
        log_size_raise=change * (row["situation"] == "facing raise"),
        all_in_only=float(row["all_in_only"]),
    )
    return common, common | extra, context(row) + ("|direct" if direct else "|later"), fraction


def support(samples, size):
    """Use distinct hands and families from the fitting folds only."""
    near = [(h, f) for x, h, f in samples if abs(x - size) <= WINDOW + 1e-12]
    hands = len({h for h, _ in near})
    families = len({f for _, f in near})
    outside = not samples or size < samples[0][0] - 1e-12 or size > samples[-1][0] + 1e-12
    status = (
        "outside"
        if outside
        else ("sparse" if hands < MIN_HANDS or families < MIN_FAMILIES else "covered")
    )
    return dict(hands=hands, families=families, support=status)


@dataclass
class SizingModel:
    folds: list
    control: dict
    sized: dict
    samples: dict

    def score(self, row, encoded=None):
        blind, full, key, size = inputs(row) if encoded is None else encoded
        legal = row["legal_actions"]
        return dict(
            control=softmax(self.control[legal], blind),
            sized=softmax(self.sized[legal], full),
            fraction=size,
            **support(self.samples.get(key, []), size),
        )

    def predict(self, actions):
        row, _ = public_response(actions)
        return dict(actor=row["actor"], **self.score(row))

    def curve(self, actions, fractions=GRID):
        actions = list(actions)
        before, _ = public_response(actions)
        rows = []
        for to, f in candidates(before, fractions).items():
            r = self.predict(actions + [f"{before['actor']} cbr {to}"])
            rows.append(
                dict(
                    to=to,
                    increment_fraction=f,
                    all_in=to == before["max_to"],
                    actor=r["actor"],
                    hands=r["hands"],
                    families=r["families"],
                    support=r["support"],
                    **{a: r["sized"][a] for a in ("fold", "call", "raise")},
                )
            )
        return pd.DataFrame(rows)

    def save(self, path=BUNDLE):
        with gzip.open(path, "wt") as f:
            json.dump(vars(self), f, allow_nan=False)

    @classmethod
    def load(cls, path=BUNDLE):
        with gzip.open(path, "rt") as f:
            return cls(**json.load(f))
