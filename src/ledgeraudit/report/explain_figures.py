"""SHAP figures: beeswarm and bar summaries, waterfall examples, stability heatmap and fidelity curves."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ledgeraudit.explain.shap_analysis import readable
from ledgeraudit.report.figures import (
    CATEGORICAL,
    DIVERGING_CMAP,
    INK_SECONDARY,
    SEQUENTIAL_CMAP,
    STYLE,
    new_figure,
    save_figure,
)

if TYPE_CHECKING:
    from ledgeraudit.context import Context

SRC = "Source: hybrid dataset, framework Layer 3 model (XGBoost with Layer 1/2 flags), test replicates"


def _save(fig: object, ctx: Context, name: str, caption: str) -> None:
    save_figure(fig, ctx.figures_dir, name, caption, ctx.run.figures_dir())  # type: ignore[arg-type]


def shap_summary(values: np.ndarray, x: pd.DataFrame, columns: list[str], ctx: Context) -> None:
    import shap

    plt.rcParams.update(STYLE)
    explanation = shap.Explanation(
        values=values, data=x[columns].to_numpy(dtype=float), feature_names=[readable(c) for c in columns]
    )
    # The beeswarm jitters and orders points with NumPy's global random state: seed it for identical figures.
    state = np.random.get_state()  # noqa: NPY002 (shap uses the legacy global state)
    np.random.seed(ctx.run.seed("explain", "beeswarm") % 2**32)  # noqa: NPY002
    shap.plots.beeswarm(explanation, max_display=15, show=False, color=DIVERGING_CMAP, plot_size=(9, 6.2))
    np.random.set_state(state)  # noqa: NPY002
    fig = plt.gcf()
    fig.axes[0].set_title("SHAP values of the framework's Layer 3 model (top 15)", loc="left")
    _save(
        fig,
        ctx,
        "shap_beeswarm",
        f"SHAP beeswarm (log-odds; colour = feature value, blue low to red high), pooled test replicates. {SRC}.",
    )
    plt.rcParams.update(STYLE)
    shap.plots.bar(explanation, max_display=15, show=False)
    fig = plt.gcf()
    for patch in fig.axes[0].patches:
        patch.set_facecolor(CATEGORICAL[0])
    fig.set_size_inches(9, 5.6)
    fig.axes[0].set_title("Mean |SHAP| (top 15)", loc="left")
    _save(
        fig,
        ctx,
        "shap_bar",
        f"Mean absolute SHAP value per feature (log-odds), pooled test replicates. {SRC}.",
    )


def waterfall(values: np.ndarray, base: float, row: pd.Series, columns: list[str], label: str, ctx: Context) -> None:
    order = np.argsort(-np.abs(values), kind="stable")[:10]
    names = [
        f"{readable(columns[j])} = {row[columns[j]]:.3g}"
        if pd.notna(row[columns[j]])
        else f"{readable(columns[j])} = n/a"
        for j in order
    ]
    contrib = values[order]
    rest = float(values.sum() - contrib.sum())
    fig, ax = new_figure(8.4, 4.8)
    running = base
    starts, widths = [], []
    for c in [*contrib, rest]:
        starts.append(running)
        widths.append(c)
        running += c
    labels = [*names, "all other features"]
    y = np.arange(len(labels))[::-1]
    colors = [CATEGORICAL[7] if w > 0 else CATEGORICAL[0] for w in widths]
    ax.barh(y, widths, left=starts, height=0.6, color=colors)
    ax.set_yticks(y, labels)
    ax.axvline(base, color="#c3c2b7", linewidth=1)
    ax.axvline(running, color=INK_SECONDARY, linewidth=1)
    right = running >= base
    ax.text(
        running,
        len(labels) - 0.4,
        f" f(x) = {running:.2f} ",
        fontsize=8,
        color=INK_SECONDARY,
        ha="left" if right else "right",
    )
    ax.text(
        base,
        len(labels) - 0.4,
        f" E[f(x)] = {base:.2f} ",
        fontsize=8,
        color=INK_SECONDARY,
        ha="right" if right else "left",
    )
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Log-odds (red pushes towards a violation, blue away)")
    title = {
        "true_positive": "a true positive",
        "false_positive": "a Layer 3-only false positive",
        "subtle_catch": "a subtle violation caught by Layer 3",
    }[label]
    ax.set_title(f"Waterfall for {title}", loc="left")
    _save(
        fig,
        ctx,
        f"shap_waterfall_{label}",
        f"SHAP waterfall (log-odds) for {title}: the ten largest contributions and the rest summed. {SRC}.",
    )


def stability_heatmap(taus: pd.DataFrame, ctx: Context) -> None:
    fig, ax = new_figure(6.4, 5.4)
    image = ax.imshow(taus.to_numpy(dtype=float), cmap=SEQUENTIAL_CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(len(taus)), taus.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(taus)), taus.index)
    ax.grid(False)
    for i in range(len(taus)):
        for j in range(len(taus)):
            v = float(taus.to_numpy(dtype=float)[i, j])
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="#ffffff" if v > 0.35 else INK_SECONDARY,
            )
    fig.colorbar(image, ax=ax, fraction=0.04, label="Kendall tau")
    ax.set_title("Stability of global SHAP rankings", loc="left")
    _save(
        fig,
        ctx,
        "shap_stability_heatmap",
        f"Kendall tau between global top-10 SHAP rankings of the main model and 10 "
        f"bootstrap retrains, test replicate 1. {SRC}.",
    )


def fidelity_curve(table: pd.DataFrame, ctx: Context) -> None:
    fig, ax = new_figure(6.0, 4.0)
    ax.plot(table["k"], table["mean_drop_top_k"], color=CATEGORICAL[0], marker="o", label="top-k SHAP features")
    ax.plot(table["k"], table["mean_drop_random_k"], color=CATEGORICAL[1], marker="o", label="k random features")
    ax.set_xlabel("k features set to their train median")
    ax.set_ylabel("Mean drop in log-odds")
    ax.legend(loc="upper left")
    ax.set_title("Explanation fidelity", loc="left")
    _save(
        fig,
        ctx,
        "shap_fidelity",
        f"Fidelity: mean drop in the model's log-odds when the top-k SHAP features of each "
        f"Layer 3-flagged entry are replaced by train medians, vs k random features (20 draws). "
        f"{SRC}.",
    )
