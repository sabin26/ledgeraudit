"""Figures of the exploratory alternatives (docs/analysis_plan.md §12 item 9). Every caption names its source and
split and says the analysis is exploratory."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ledgeraudit.report.figures import BASELINE, CATEGORICAL, INK_SECONDARY, new_figure, save_figure

if TYPE_CHECKING:
    from ledgeraudit.context import Context

TAG = "Exploratory (post hoc, not pre-registered)."
SRC = "Source: hybrid dataset (simulated SME ledger + injected violations)"
METHOD_ORDER = ("grid (pre-registered)", "random", "genetic", "bayesian")


def _save(fig: object, ctx: Context, name: str, caption: str) -> None:
    save_figure(fig, ctx.figures_dir, name, caption, ctx.run.figures_dir())  # type: ignore[arg-type]


def search_convergence(history: pd.DataFrame, ctx: Context) -> None:
    models = list(dict.fromkeys(history["model"]))
    fig, axes = new_figure(9.0, 3.6, ncols=len(models), squeeze=False)
    for ax, model in zip(axes[0], models, strict=True):
        rows = history[history["model"] == model]
        for i, method in enumerate(METHOD_ORDER):
            part = rows[rows["method"] == method]
            if len(part):
                ax.step(part["evaluation"], part["best_so_far"], where="post", color=CATEGORICAL[i], label=method)
        ax.set_title("integrated XGBoost" if model == "xgboost_integrated" else "ledger-only XGBoost", loc="left")
        ax.set_xlabel("Proposals evaluated")
        ax.set_ylabel("Best CV average precision so far")
    axes[0][0].legend(frameon=False, fontsize=7.5)
    _save(
        fig,
        ctx,
        "search_convergence",
        f"{TAG} Best mean average precision over the expanding-window folds inside train against the number of "
        f"proposals, per search strategy. {SRC}, train split.",
    )


def fuzzy_convergence(history: pd.DataFrame, ctx: Context) -> None:
    fig, ax = new_figure(6.4, 3.6)
    ax.plot(history["generation"], history["best_train_average_precision"], color=CATEGORICAL[0], label="best (AP)")
    ax.plot(history["generation"], history["mean_fitness"], color=CATEGORICAL[1], label="population mean (fitness)")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Train average precision / fitness")
    ax.legend(frameon=False, fontsize=7.5)
    ax.set_title("Genetic fuzzy system: learning the rule base", loc="left")
    _save(
        fig,
        ctx,
        "fuzzy_ga_convergence",
        f"{TAG} Genetic fuzzy system: best train average precision and mean population fitness per generation. "
        f"{SRC}, train split.",
    )


def alternatives_comparison(validation: pd.DataFrame, test: pd.DataFrame, ctx: Context) -> None:
    order = validation.sort_values("validation_average_precision", kind="stable")["candidate"].tolist()
    v = validation.set_index("candidate").loc[order]
    t = test.set_index("candidate").loc[order]
    fig, axes = new_figure(10.0, 0.42 * len(order) + 1.4, ncols=2, sharey=True)
    y = np.arange(len(order))
    panels = (
        (v["validation_average_precision"], "Validation average precision"),
        (t["layer3_incremental_recall"], "Test: recall on violations the rules miss"),
    )
    for ax, (values, title) in zip(axes, panels, strict=True):
        colours = [CATEGORICAL[0] if "pre-registered" in name else BASELINE for name in order]
        ax.barh(y, values.to_numpy(dtype=float), color=colours, height=0.65)
        for yi, value in zip(y, values.to_numpy(dtype=float), strict=True):
            ax.text(value + 0.01, yi, f"{value:.3f}", va="center", fontsize=7, color=INK_SECONDARY)
        ax.set_xlim(0, 1.08)
        ax.set_title(title, loc="left")
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, order, fontsize=7.5)
    _save(
        fig,
        ctx,
        "alternatives_comparison",
        f"{TAG} Layer 3 candidates: validation average precision (the data every choice was made on) and, as the "
        "framework's Layer 3 at its validation tau, recall on the test violations Layers 1 + 2 miss (mean over the "
        f"test replicates). Blue: the pre-registered framework model. {SRC}.",
    )


def conformal_rates(outlier: pd.DataFrame, ctx: Context) -> None:
    fig, ax = new_figure(5.6, 4.0)
    rows = outlier[outlier["procedure"].str.startswith("conformal")]
    levels = rows["level"].to_numpy(dtype=float)
    top = float(max(levels.max(), rows["test_false_positive_rate_max"].max())) * 1.15
    ax.plot([0, top], [0, top], color=BASELINE, linewidth=1)
    ax.text(top * 0.98, top * 0.9, "guaranteed bound", ha="right", fontsize=7.5, color=INK_SECONDARY)
    ax.plot(levels, rows["test_false_positive_rate"], marker="o", color=CATEGORICAL[0], label="test replicates (mean)")
    ax.plot(levels, rows["test_false_positive_rate_max"], marker="^", color=CATEGORICAL[1], label="worst replicate")
    ax.plot(levels, rows["clean_world_false_positive_rate"], marker="s", color=CATEGORICAL[2], label="clean world")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("alpha (target false-positive rate)")
    ax.set_ylabel("Realised false-positive rate")
    ax.legend(frameon=False, fontsize=7.5)
    ax.set_title("Conformal false-positive control", loc="left")
    _save(
        fig,
        ctx,
        "conformal_fpr",
        f"{TAG} Realised false-positive rate of conformal outlier tests on the framework model's score against the "
        f"target alpha (reference: clean validation entries). {SRC}, test replicates and the uninjected clean world.",
    )
