"""Audit saved development forecasts. Only the reference calculation sees live hole cards."""

import numpy as np
import pandas as pd

from src.equity import exact_equity
from src.equity_study import OUT, decisions, validate, uniform_control
from src.multiway import KEY, OUT as MULTIWAY


def read_forecasts():
    frame = pd.read_csv(OUT / "oof.csv.gz", dtype={"family": str})
    validate(frame)
    return frame


def reference(rows):
    """Integrate over all runouts conditional on recorded live cards at the decision."""
    cards = (
        pd.read_csv(MULTIWAY / "private.csv.gz")
        .set_index(["hand_id", "seat"], verify_integrity=True)
        .cards.to_dict()
    )
    result = []
    for r in rows.itertuples(index=False):
        if cards[r.hand_id, r.actor] != r.hero_cards:
            raise ValueError("Hero mismatch")
        fixed = {
            seat: pd.DataFrame({"holding": [cards[r.hand_id, seat]], "probability": [1.0]})
            for seat in r.active.split()
            if seat != r.actor
        }
        if len(fixed) != r.n_active - 1:
            raise ValueError("Wrong number of live seats")
        exact = exact_equity(r.hero_cards, r.board, fixed)
        result.append((r.hand_id, r.action_no, exact["equity"], exact["cases"]))
    return pd.DataFrame(result, columns=KEY + ["reference_share", "runouts"])


def audit(forecasts, rebuild=False):
    """Attach the reference only to a separate multiway evaluation table."""
    control = uniform_control(rebuild)
    path = OUT / "reference.csv.gz"
    if rebuild or not path.exists():
        rows = decisions()
        ref = reference(rows.loc[rows.n_active.gt(2)])
        ref.to_csv(path, index=False)
    ref = pd.read_csv(path)
    part = forecasts.loc[forecasts.n_active.gt(2)]
    d = part.merge(control, on=KEY, how="outer", validate="one_to_one")
    d = d.merge(ref, on=KEY, how="outer", validate="one_to_one", indicator=True)
    if (
        d.isna().any().any()
        or not d.uniform.between(0, 1).all()
        or not d._merge.eq("both").all()
        or not d.reference_share.between(0, 1).all()
    ):
        raise ValueError("Invalid multiway reference or decision keys")
    return d.drop(columns="_merge")


def paired_errors(d, draws=5000, seed=42):
    """Decision-weighted MSE differences with paired recording-family resampling."""
    losses = d[["equity", "uniform", "wider", "narrower"]].sub(d.reference_share, axis=0).pow(2)
    by_family = losses.groupby(d.family)
    sizes = by_family.size().to_numpy()
    k = len(sizes)
    mult = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=draws)
    means = (mult @ by_family.sum().to_numpy()) / (mult @ sizes)[:, None]
    result = losses.mean().to_frame("mse")
    result["delta"] = result.mse - result.mse["equity"]
    result["lower"], result["upper"] = np.quantile(means - means[:, [0]], [0.025, 0.975], axis=0)
    return result


def sensitivity_table(d):
    result = []
    for label, part in [("Heads-up", d.loc[d.n_active.eq(2)]), ("Multiway", d.loc[d.n_active.gt(2)])]:
        for change in ("wider", "narrower"):
            delta = 100 * (part[change] - part.equity)
            result.append(
                dict(
                    pot=label,
                    range_change=change,
                    decisions=len(part),
                    mean_pp=delta.mean(),
                    median_abs_pp=delta.abs().median(),
                    p90_abs_pp=delta.abs().quantile(0.9),
                    median_delta_se_pp=100 * part[change + "_delta_se"].median(),
                    min_ess_fraction=(part[change + "_ess"] / part.trials).min(),
                )
            )
    return pd.DataFrame(result).set_index(["pot", "range_change"])


def equity_plot(d):
    """Show binned mean shares and the empirical tail of the multiway sensitivity."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(10, 4.3), layout="constrained")
    left, right = fig.subplots(1, 2)
    blue, orange, ink = "#146882", "#b94c24", "#243448"
    for ax in [left, right]:
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#abb9c4")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e7eb")
        ax.tick_params(colors=ink)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.plot([0, 1], [0, 1], color="#9aa7b3", ls="--", lw=1.5)
    for col, label, color in [("uniform", "Uniform", orange), ("equity", "Action ranges", blue)]:
        bins = pd.qcut(d[col], 10, duplicates="drop")
        points = d.groupby(bins, observed=True)[[col, "reference_share"]].mean()
        left.plot(points[col], points.reference_share, "o-", ms=5, color=color, label=label)
    left.set(
        title="Mean share by forecast decile",
        xlabel="Forecast equity",
        ylabel="Recorded-card reference",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    left.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.legend(loc="upper left", frameon=False)
    for col, color in [("wider", orange), ("narrower", blue)]:
        shift = np.sort(100 * (d[col] - d.equity).abs())
        right.step(
            shift,
            1 - np.arange(1, len(shift) + 1) / len(shift),
            where="post",
            color=color,
            lw=2,
            label=col.capitalize(),
        )
    right.set(
        title="Sensitivity to range concentration",
        xlabel="Absolute equity shift (percentage points)",
        ylabel="Fraction of decisions above shift",
        xlim=(0, 5),
        ylim=(0, 1),
    )
    right.legend(frameon=False)
    fig.suptitle(
        f"Multiway postflop equity   •   {len(d):,} development decisions", color=ink, fontweight="bold"
    )
    return fig
