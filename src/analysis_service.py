"""Connect the saved GRUs and public action models to a single replay cutoff."""

from typing import Literal

import eval7
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.expected_value import Decision, Models, Policy, choose
from src.compact_gru import CompactPredictor
from src.inference import Forecast
from src.ranges import CARD_PAIRS, CLASS_NAMES, CLASS_ID
from src.strength import DECK
from src.table import InvalidPrefix, Prefix, Seat, Table, TableView


class AnalysisInput(Prefix):
    trials: int = Field(default=2048, ge=256, le=8192)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    reply: Literal["fold", "call"] = "fold"


class ActionForecast(BaseModel):
    actor: Seat
    probabilities: dict[str, float]
    context_counts: dict[str, int]


class Prediction(BaseModel):
    state: TableView
    public_action: ActionForecast | None = Field(
        description="Next player action probabilities using only public events."
    )
    gru: Forecast | None = Field(
        description="Hero-aware probability of an opening bet (target_bet) or a strict current lead (target_ahead)."
    )
    gru_unavailable: str | None


class Value(BaseModel):
    move: str
    action: str
    to: int | None
    fraction: float | None
    cost: int
    ev_bb: float
    support: str
    hands: int | None
    families: int | None
    eligible: bool


class Equity(BaseModel):
    method: Literal["exact", "monte_carlo"]
    deals: int
    seed: int | None
    current_ahead: float = Field(
        description="Probability of strictly leading all active rivals now under the estimated ranges."
    )
    showdown_share: float = Field(description="Expected pot share at the river, splitting ties.")
    showdown_mc_se: float
    top_range_classes: dict[Seat, dict[str, float]]


class Analysis(Prediction):
    equity: Equity
    values: list[Value]
    best_eligible_move: str
    reply: Literal["fold", "call"]
    assumptions: list[str]


def gru_scope(table: Table) -> str | None:
    """Return a reason when the cutoff is outside the two training tasks."""
    s, t = table.state, table.tracker
    hero = table.prefix.hero
    if not t.pending:
        return "No betting decision is pending."
    if not s.board or len(s.active) != 2 or hero not in s.active:
        return "The GRUs require heads-up postflop play with hero active."
    if t.pending[0] != hero and not max(s.contributions):
        return None
    if (
        t.pending[0] == hero
        and t.last_kind == "bet"
        and " cbr " in t.history[-1]
        and s.to_call(hero) > 0
    ):
        return None
    return "Require an opponent opening opportunity or hero immediately facing an opening bet."


def equity_summary(d: Decision, seed: int) -> Equity:
    """Use the EV engine's very same holdings to separate current lead from final pot share."""
    board = tuple(DECK[c] for c in d.state.board)
    hero = eval7.evaluate(tuple(DECK[c] for c in d.range_state.hero) + board)
    scores = np.zeros(len(CARD_PAIRS), dtype=int)
    for i in np.unique(np.concatenate(list(d.ids.values()))):
        scores[i] = eval7.evaluate(CARD_PAIRS[i] + board)
    ahead = np.logical_and.reduce([scores[ids] < hero for ids in d.ids.values()])
    share = d.shares(d.state.active)
    top = {}
    # Summarize per-seat marginal ranges before joint collision conditioning.
    for seat, p in zip(d.range_state.seats, d.range_state.probabilities, strict=True):
        grouped = np.bincount(CLASS_ID, weights=p, minlength=len(CLASS_NAMES))
        top[seat] = {
            str(CLASS_NAMES[i]): float(grouped[i]) for i in np.argsort(-grouped, kind="stable")[:5]
        }
    return Equity(
        method="exact" if d.exact else "monte_carlo",
        deals=len(share),
        seed=None if d.exact else seed,
        current_ahead=np.sum(d.mass * ahead),
        showdown_share=np.sum(d.mass * share),
        showdown_mc_se=0 if d.exact else share.std(ddof=1) / np.sqrt(len(share)),
        top_range_classes=top,
    )


class AnalysisService:
    def __init__(self, *, bundle=None):
        if bundle is None:
            self.gru = CompactPredictor()
            self.models = Models.load()
        else:
            from src.ranges import RangeModel
            from src.response import ResponseModel
            from src.sizing import SizingModel

            self.gru = CompactPredictor(bundle / "gru_v1.zip")
            self.models = Models(
                RangeModel.load(bundle / "ranges_v1.json.gz"),
                ResponseModel.load(bundle / "response_v1.json.gz"),
                SizingModel.load(bundle / "sizing_v1.json.gz"),
            )
        if self.gru.metadata["excluded_fold"] is not None or any(
            set(m.folds) != set(range(1, 6))
            for m in (self.models.ranges, self.models.responses, self.models.sizing)
        ):
            raise ValueError("Expected the full development models")

    def predict(self, table: Table) -> Prediction:
        p = table.prefix
        reason = gru_scope(table)
        gru = None if reason else self.gru.forecast(p.hero, p.cards, p.actions)
        action = None
        if table.tracker.pending:
            action = ActionForecast(**self.models.responses.predict(p.actions))
        return Prediction(state=table.view(), public_action=action, gru=gru, gru_unavailable=reason)

    def analyze(self, p: AnalysisInput) -> Analysis:
        table = Table.replay(p)
        if not table.state.board or table.tracker.pending[:1] != [p.hero]:
            raise InvalidPrefix("Action values require a postflop decision with hero next to act.")
        pred = self.predict(table)
        d = Decision(self.models, p.hero, p.cards, p.actions, trials=p.trials, seed=p.seed)
        values = d.evaluate(Policy(reply=p.reply))
        # Nullable chip amounts and support counts must serialize to JSON null.
        frame = values.reset_index().astype(object)
        records = frame.where(pd.notna(frame), None).to_dict("records")
        return Analysis(
            **pred.model_dump(),
            equity=equity_summary(d, p.seed),
            values=records,
            best_eligible_move=choose(values),
            reply=p.reply,
            assumptions=[
                "Showdown share assumes all active seats reach showdown with equal pot eligibility.",
                "Values are net BB from this decision. Allow one further opposing bet or raise at half pot, then no more betting on later streets.",
                "Only supported initial sizes enter the ranking. Estimates depend on simulated opponent behavior.",
            ]
        )
