"""Evaluation and figures for the development-only GRU search in notebook 13b."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from src.cv_analysis import improvements, metrics
from src.probability_audit import TREE, SCORES, LABEL, load_forecasts, reliability
from src.sequences import KEY, BET, TARGET, OUT as NEURAL

OUT = NEURAL.parent / "gru_optimization"
TEAL, GOLD, INK = "#00756d", "#bc551e", "#192f45"
TITLES = {"original": "Original GRU", "extended": "Extended schedule",
          "hidden8": "8 hidden units", "hidden32": "32 hidden units",
          "dropout10": "10% dropout", "dropout40": "40% dropout",
          "lr_half": "Half learning rate"}


def aligned(target, reference, stem="oof"):
    """Check keys and baseline probabilities before comparing saved forecasts."""
    rows = pd.read_csv(OUT / f"{stem}_{target}.csv", dtype={"family": str})
    keys = [*KEY, "family", "fold", "street", target]
    cols = ["LR_M1", TREE[target], "GRU", "GRU_42", "GRU_123", "GRU_456"]
    if target == TARGET:
        cols.append("recalibrated")
    merged = rows[keys + ["selected", "tuned", "tuned_42", "tuned_123", "tuned_456"]].merge(
        reference[keys + cols], on=keys, how="outer", validate="one_to_one")
    if len(merged) != len(reference) or merged.isna().any().any():
        raise ValueError("Reference decisions do not match")
    tuned = merged[["tuned_42", "tuned_123", "tuned_456"]]
    if not (tuned.ge(0) & tuned.le(1)).all().all():
        raise ValueError("Invalid seed predictions")
    np.testing.assert_allclose(merged.tuned, tuned.mean(axis=1))
    return merged


def breakdown(rows, target):
    """Check whether the change is isolated to a seed, fold or betting street."""
    groups = [("seed", str(s), rows, f"GRU_{s}", f"tuned_{s}") for s in [42, 123, 456]]
    for dim in ["fold", "street"]:
        groups.extend((dim, str(name), part, "GRU", "tuned")
                      for name, part in rows.groupby(dim))
    items = []
    for dim, level, part, base, new in groups:
        m = metrics(part, [base, new], target).set_index("model")
        diff = m.loc[new, SCORES] - m.loc[base, SCORES]
        items.append(dict(dimension=dim, level=level, n=len(part), log_loss=-diff.log_loss,
                          brier=-diff.brier, auc=diff.auc))
    return pd.DataFrame(items)


def evaluate(draws=5000):
    tables = {name: [] for name in ["metrics", "gains", "calibration", "breakdown"]}
    for target, reference in load_forecasts().items():
        rows = aligned(target, reference)
        zero = aligned(target, reference, stem="oof_zero")
        rows = rows.merge(zero[KEY + ["tuned"]].rename(columns={"tuned": "no_margin"}),
                          on=KEY, validate="one_to_one")
        controls = ["recalibrated"] if target == TARGET else []
        models = controls + ["LR_M1", TREE[target], "GRU", "tuned", "no_margin"]
        scores = metrics(rows, models, target)
        bins = reliability(rows, target, models=models)
        ece = (bins.n * bins.gap.abs()).groupby(bins.model).sum() / len(rows)
        scores["ece_10"] = scores.model.map(ece)
        pairs = [(name, "tuned") for name in models[:-2]] + [("GRU", "no_margin")]
        gains = improvements(rows, draws=draws, comparisons=pairs, target=target)
        slices = pd.concat([breakdown(rows, target).assign(candidate="tuned"),
                            breakdown(zero, target).assign(candidate="no_margin")])
        for key, part in [("metrics", scores), ("gains", gains), ("calibration", bins),
                          ("breakdown", slices)]:
            tables[key].append(part.assign(target=target))
    return {k: pd.concat(parts, ignore_index=True) for k, parts in tables.items()}


def stopping_chart(curves, examples=((BET, 1, 42), (TARGET, 4, 42))):
    """Compare the original budget to a longer run at unchanged architecture."""
    from matplotlib.lines import Line2D
    fig = Figure(figsize=(11.5, 5.6))
    fig.text(.06, .91, "Did the original run stop too soon?", size=17, weight="bold", color=INK)
    fig.text(.06, .84, "Inner validation log loss     /     Lower is better     /     Shading begins after the original run ended",
             size=10.5, color="#475f72")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.09, right=.96, top=.68, bottom=.27, wspace=.29)
    for ax, (target, fold, seed) in zip(axes, examples, strict=True):
        sub = curves.loc[curves.target.eq(target) & curves.fold.eq(fold) & curves.seed.eq(seed)]
        old = sub.loc[sub.candidate.eq("original")]
        long = sub.loc[sub.candidate.eq("extended")]
        stop = old.epoch.max()
        ax.axvspan(stop, long.epoch.max(), color="#ebf3f6")
        ax.plot(long.epoch, long.validation_loss, lw=1.5, color=INK)
        for d, size, color in [(old, 90, GOLD), (long, 25, TEAL)]:
            p = d.loc[d.best.eq(d.epoch)].iloc[0]
            ax.scatter(p.epoch, p.validation_loss, s=size, facecolor="white" if d is old else color,
                       edgecolor=color, lw=1.8, zorder=3)
        ax.set_title(f"{LABEL[target]}   /   fold {fold}, seed {seed}", loc="left",
                     weight="bold", fontsize=10.5, color=INK, pad=12)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.set_xlabel("Epoch", fontsize=10, color=INK)
        ax.grid(axis="y", color="#e4eaef")
        ax.tick_params(length=0, pad=6, colors=INK, labelsize=9)
        ax.spines[:].set_visible(False)
    fig.legend(handles=[Line2D([],[], ls="", marker="o", mec=GOLD, mfc="white", mew=2,
                              label="Original best epoch"),
                        Line2D([],[], ls="", marker="o", color=TEAL,
                              label="Extended best epoch")],
               loc="lower center", bbox_to_anchor=(.5, .025), frameon=False, ncol=2)
    return fig


def selection_chart(summary):
    """Show all trial gains and highlight the per-fold choice."""
    from matplotlib.patches import Rectangle
    from matplotlib.colors import LinearSegmentedColormap

    fig = Figure(figsize=(11, 7))
    fig.text(.06, .93, "Which settings did inner validation favor?", size=17, weight="bold", color=INK)
    fig.text(.06, .873, "Log loss reduction against the original GRU     /     Each column holds out a different outer fold",
             size=10.5, color="#475f72")
    axes = fig.subplots(2, 1, gridspec_kw={"height_ratios": [7, 3]})
    fig.subplots_adjust(top=.75, bottom=.11, left=.24, right=.955, hspace=.47)
    cmap = LinearSegmentedColormap.from_list("change", ["#f9bd96","#f5f7f9","#8bd4c5"])
    lim = max(.001, summary.gain.abs().max())
    for ax, target in zip(axes, [BET, TARGET]):
        data = summary.loc[summary.target.eq(target)]
        order = list(data.candidate.unique())
        table = data.pivot(index="candidate", columns="fold", values="gain").loc[order]
        ax.imshow(table, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        for row in data.itertuples():
            i, j = order.index(row.candidate), row.fold - 1
            if row.selected:
                ax.add_patch(Rectangle((j-.48, i-.45), .96, .90, fill=False, lw=2, edgecolor=INK))
            ax.text(j, i, f"{row.gain:+.6f}" if row.gain else "0", ha="center", va="center",
                    weight="bold" if row.selected else "normal", fontsize=10, color=INK)
        ax.set_xticks(range(5), [f"Fold {f}" for f in table.columns])
        ax.set_yticks(range(len(order)), [TITLES[s] for s in order])
        ax.set_title(LABEL[target], loc="left", fontsize=12, weight="bold", pad=9, color=INK)
        ax.tick_params(length=0, pad=6, labelsize=10, colors=INK)
        ax.xaxis.tick_top()
        ax.spines[:].set_visible(False)
    fig.text(.06,.032, "Outlines mark the settings chosen before outer scoring. Green indicates a gain, orange a deterioration.",
             size=10, color="#475f72")
    return fig


def transfer_chart(summary, breakdown, candidate="tuned"):
    from matplotlib.lines import Line2D
    fig = Figure(figsize=(11.5, 5.2))
    fig.text(.06,.905, "Did the validation gains carry over?", weight="bold", size=17, color=INK)
    rule = "Minimum gain of 0.001" if candidate == "tuned" else "Exploratory rule with no minimum gain"
    fig.text(.06,.83, f"{rule}     /     Log loss reduction versus the original GRU", color="#475f72")
    breakdown = breakdown.loc[breakdown.candidate.eq(candidate)]
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.09, right=.96, top=.68, bottom=.24, wspace=.29)
    for ax, t in zip(axes, [BET, TARGET]):
        chosen = summary.loc[summary.target.eq(t) & summary.selected].sort_values("fold")
        outer = breakdown.loc[breakdown.target.eq(t) & breakdown.dimension.eq("fold")].sort_values("level")
        x = chosen.fold.to_numpy()
        ax.axhline(0, color="#8996a3", ls="--", lw=1)
        ax.vlines(x, chosen.gain, outer.log_loss, color="#b4bec8", lw=2)
        ax.scatter(x, chosen.gain, s=72, color="white", edgecolor=GOLD, lw=2, zorder=3)
        ax.scatter(x, outer.log_loss, s=32, color=TEAL, zorder=4)
        ax.set_title(LABEL[t], weight="bold", loc="left", fontsize=12, color=INK, pad=11)
        ax.set_xticks(x, [f"Fold {v}" for v in x])
        ax.set_xlim(.55, 5.45)
        if max(chosen.gain.abs().max(), outer.log_loss.abs().max()) < 1e-8:
            ax.set_ylim(-.001, .001)
            ax.text(.5, .78, "Original settings in every fold", ha="center", color=INK,
                    transform=ax.transAxes)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e4eaef")
        ax.tick_params(length=0, pad=6, colors=INK, labelsize=9)
        ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([],[], ls="", marker="o", mec=GOLD, mfc="white", mew=2,
                              label="Inner validation, mean of seed losses"),
                        Line2D([],[], ls="", marker="o", color=TEAL,
                              label="Outer evaluation, loss of the ensemble")],
               loc="lower center", bbox_to_anchor=(.5, .035), frameon=False, ncol=2)
    return fig


def calibration_chart(bins):
    fig = Figure(figsize=(11.5, 5.7))
    fig.text(.06,.91, "How reliable are the probabilities after tuning?", weight="bold", size=17, color=INK)
    fig.text(.06,.84, "Ten probability bands     /     Crosses mark fewer than 30 decisions     /     Diagonal shows perfect calibration",
             color="#475f72", size=10)
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.09, right=.97, top=.72, bottom=.18, wspace=.13)
    for ax,t in zip(axes, [BET, TARGET]):
        ax.plot([0,1],[0,1], ls="--", lw=1, color="#95a2ae")
        for name, label, color, marker in [("GRU","Original",GOLD,"s"), ("tuned","Tuned",TEAL,"o")]:
            d = bins.loc[bins.target.eq(t) & bins.model.eq(name)]
            ok = d.n.ge(30)
            ax.plot(d.predicted, d.observed.where(ok), color=color, marker=marker, mfc="white",
                    lw=1.7, ms=5, label=label)
            ax.scatter(d.predicted[~ok], d.observed[~ok], marker="x", color=color)
        ax.set(xlim=(-.015,1.015), ylim=(-.015,1.015))
        ax.set_title(LABEL[t], loc="left", fontsize=12, weight="bold", pad=12, color=INK)
        ax.xaxis.set_major_formatter(PercentFormatter(1,0))
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.spines[:].set_visible(False)
        ax.grid(color="#e0e7ed", lw=.7)
        ax.tick_params(length=0, colors=INK, labelsize=9, pad=5)
        ax.legend(loc="upper left", frameon=False)
    axes[0].set_ylabel("Observed frequency", color=INK)
    fig.text(.5,.06,"Mean forecast in band", ha="center", color=INK)
    return fig


def save(tables):
    for name, data in tables.items():
        data.to_csv(OUT / f"{name}.csv", index=False)
    summary = pd.read_csv(OUT / "selection.csv")
    stopping_chart(pd.read_csv(OUT / "curves.csv")).savefig(OUT / "stopping.png", dpi=135)
    selection_chart(summary).savefig(OUT / "selection.png", dpi=135)
    transfer_chart(summary, tables["breakdown"]).savefig(OUT / "transfer.png", dpi=135)
    zero = pd.read_csv(OUT / "selection_zero.csv")
    transfer_chart(zero, tables["breakdown"], "no_margin").savefig(OUT / "transfer_zero.png", dpi=135)
    calibration_chart(tables["calibration"]).savefig(OUT / "calibration.png", dpi=135)


if __name__ == "__main__":
    save(evaluate())
