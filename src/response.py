"""Legal next-action probabilities from six-seat public PHH prefixes."""

from collections import Counter
from dataclasses import dataclass
import gzip
import json
from math import exp, log1p
from pathlib import Path

import numpy as np

from src.multiway import BB, MOVES, public_response

BUNDLE = Path(__file__).resolve().parents[1] / "artifacts/response_v1.json.gz"
C = 0.25


def group(row):
    """Split the common three-way choice by phase. Pool rare all-in decisions."""
    legal = row["legal_actions"]
    if legal == "fold call raise":
        return row["situation"] if row["street"] == "preflop" else "postflop facing wager"
    return legal


def context(row):
    """Coarse frequency benchmark and training support for a query."""
    return "|".join(
        [
            row["legal_actions"],
            row["street"],
            row["situation"],
            "multiway" if row["n_active"] > 2 else "heads-up",
        ]
    )


def features(row):
    """A sparse numeric dictionary. All inputs are observable before the next move."""
    seat = row["actor"]
    line = row["public_history"].split("|") if row["public_history"] else []
    street = []
    earlier_raiser = None
    last_raiser = None
    prior_move = "none"
    for event in line:
        who, token, *_ = event.split()
        if token == "db":
            street = []
            earlier_raiser = last_raiser
        else:
            if token == "cbr":
                last_raiser = who
            if who == seat:
                prior_move = token
            street.append(token)

    pot, call = row["pot"], row["to_call"]
    board = row["board"]
    ranks, suits = board[::2], board[1::2]
    fraction = row["last_wager_fraction"] if "facing" in row["situation"] else 0
    values = {
        "log_pot_bb": log1p(pot / BB),
        "log_stack_pot": log1p(row["stack"] / pot),
        "log_call_bb": log1p(call / BB),
        "call_share": call / (pot + call),
        "log_wager_fraction": log1p(float(fraction)),
        "log_committed_bb": log1p(row["committed"] / BB),
        "players": row["n_active"],
        "behind": row["n_behind"],
        "last_to_act": row["n_behind"] == 0,
        "multiway": row["n_active"] > 2,
        "all_in_only": row["all_in_only"],
        "prior_aggressor": seat == earlier_raiser,
        "street_wagers": street.count("cbr"),
        "street_passive": street.count("cc"),
        "paired": len(set(ranks)) < len(ranks),
        "max_suit": max(Counter(suits).values(), default=0),
        "high_board": any(r in ranks for r in "AK"),
    }
    for key, value in [
        ("seat", seat),
        ("street", row["street"]),
        ("situation", row["situation"]),
        ("prior_move", prior_move),
        ("aggressor", last_raiser),
        ("previous", street[-1] if street else "none"),
        ("initiative", (seat == earlier_raiser, row["n_behind"] == 0)),
        ("street_position", (row["street"], row["n_behind"] == 0)),
        ("position_vs_raiser", (seat, last_raiser)),
    ]:
        values[f"{key}={value}"] = 1
    return {key: float(value) for key, value in values.items() if value}


def fit_head(x, y, legal):
    """Fit a binary or multinomial model and export simple per-action coefficients."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    encoder = DictVectorizer()
    design = encoder.fit_transform(x)
    model = LogisticRegression(C=C, solver="newton-cholesky", max_iter=100, tol=1e-7).fit(design, y)
    if set(model.classes_) != set(legal.split()) or max(model.n_iter_) >= model.max_iter:
        raise ValueError("Missing legal action or convergence failure")
    coef = model.coef_
    intercept = model.intercept_
    # Binary logistic regression uses the first class as the zero-logit reference.
    if len(model.classes_) == 2:
        coef = np.vstack([np.zeros_like(coef), coef])
        intercept = np.r_[0.0, intercept]
    weights = {}
    for name, b, w in zip(model.classes_, intercept, coef, strict=True):
        weights[name] = {"bias": float(b), **dict(zip(encoder.feature_names_, w.tolist(), strict=True))}
    expected = model.predict_proba(design)
    actual = np.array([[p[name] for name in model.classes_] for p in (softmax(weights, v) for v in x)])
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    return weights


def softmax(weights, x):
    scores = {a: w["bias"] + sum(w.get(k, 0.0) * v for k, v in x.items()) for a, w in weights.items()}
    high = max(scores.values())
    raw = {a: exp(s - high) for a, s in scores.items()}
    total = sum(raw.values())
    return {a: raw.get(a, 0.0) / total for a in MOVES}


@dataclass
class ResponseModel:
    folds: list
    weights: dict
    counts: dict

    def probabilities(self, row, x=None):
        weights = self.weights[group(row)]
        if set(weights) != set(row["legal_actions"].split()):
            raise ValueError("Unexpected legal actions for response model")
        return softmax(weights, features(row) if x is None else x)

    def predict(self, actions):
        """Forecast the next player only. Support counts refer to a broad training context."""
        row, _ = public_response(actions)
        counts = self.counts.get(context(row), {})
        legal = row["legal_actions"].split()
        return dict(
            actor=row["actor"],
            legal=legal,
            probabilities=self.probabilities(row),
            context_counts={a: counts.get(a, 0) for a in legal},
        )

    def save(self, path=BUNDLE):
        path.parent.mkdir(exist_ok=True, parents=True)
        with gzip.open(path, "wt") as f:
            json.dump(vars(self), f, allow_nan=False)

    @classmethod
    def load(cls, path=BUNDLE):
        with gzip.open(path, "rt") as f:
            return cls(**json.load(f))
