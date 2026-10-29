"""Figures of the test evaluation. Every caption names its source and split."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter
from sklearn.metrics import precision_recall_curve

from ledgeraudit.baseline_sampling import sampling
from ledgeraudit.evaluate.detectors import EvalWorld, recall_at_k
from ledgeraudit.report.figures import (
    CATEGORICAL,
    INK_SECONDARY,
    SEQUENTIAL_CMAP,
    STATUS,
    new_figure,
    save_figure,
)

if TYPE_CHECKING:
    from ledgeraudit.context import Context
    from ledgeraudit.evaluate.run import Settings

SRC = "Source: hybrid dataset (simulated SME ledger + injected violations), 10 test replicates"


def _save(fig: object, ctx: Context, name: str, caption: str) -> None:
    save_figure(fig, ctx.figures_dir, name, caption, ctx.run.figures_dir())  # type: ignore[arg-type]


def per_type_heatmap(types: pd.DataFrame, detectors: list[str], ctx: Context) -> None:
    data = types.set_index("violation_type")[detectors]
    fig, ax = new_figure(9.5, 8.2)
    image = ax.imshow(data.to_numpy(dtype=float), cmap=SEQUENTIAL_CMAP, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(
        range(len(detectors)),
        [d.replace("L3 (framework model at tau)", "L3 at tau") for d in detectors],
        rotation=40,
        ha="right",
    )
    labels = [f"{t} ({layer})" for t, layer in zip(types["violation_type"], types["target_layer"], strict=True)]
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = float(data.to_numpy(dtype=float)[i, j])
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="#ffffff" if v > 0.55 else INK_SECONDARY,
            )
    fig.colorbar(image, ax=ax, fraction=0.03, label="violation recall")
    ax.set_title("Recall per violation type and detector", loc="left")
    _save(
        fig,
        ctx,
        "per_type_recall_by_layer",
        f"Violation-level recall per type (target layer in brackets) and detector, mean over test replicates. {SRC}.",
    )


def pr_curves(worlds: list[EvalWorld], ctx: Context) -> None:
    fig, ax = new_figure(6.4, 4.6)
    y = np.concatenate([w.y for w in worlds])
    for i, name in enumerate(("xgboost_integrated", "xgboost", "logistic_regression", "isolation_forest", "ecod")):
        s = np.concatenate([w.scores[name] for w in worlds])
        precision, recall, _ = precision_recall_curve(y, s)
        ax.plot(recall, precision, color=CATEGORICAL[i], label=name.replace("_", " "))
    ax.axhline(y.mean(), color="#c3c2b7", linewidth=1)
    ax.text(0.99, y.mean() + 0.01, "prevalence", ha="right", fontsize=7.5, color=INK_SECONDARY)
    ax.set_xlabel("Recall (entries)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right")
    ax.set_title("Precision-recall curves, Layer 3 models", loc="left")
    _save(
        fig,
        ctx,
        "pr_curves",
        f"Entry-level precision-recall curves of the Layer 3 models, pooled test replicates. {SRC}.",
    )


def calibration_curves(diagrams: dict[str, list[dict[str, float]]], ctx: Context) -> None:
    fig, ax = new_figure(5.6, 4.8)
    ax.plot([0, 1], [0, 1], color="#c3c2b7", linewidth=1, label="perfect calibration")
    for i, name in enumerate(("xgboost_integrated", "xgboost", "logistic_regression")):
        d = pd.DataFrame(diagrams[name])
        ax.plot(
            d["mean_predicted"],
            d["observed"],
            color=CATEGORICAL[i],
            marker="o",
            markersize=4,
            label=name.replace("_", " "),
        )
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed share positive")
    ax.legend(loc="upper left")
    ax.set_title("Reliability of calibrated probabilities", loc="left")
    _save(
        fig,
        ctx,
        "calibration",
        f"Reliability diagram (10 equal-width bins), pooled test replicates; calibration fitted "
        f"on validation only. {SRC}.",
    )


def sampling_figure(detail: pd.DataFrame, comparison: pd.DataFrame, ctx: Context) -> None:
    fig, axes = new_figure(10, 3.6, ncols=2, sharey=True)
    for ax, (effort, fw_col, s_col) in zip(
        axes,
        (
            ("sampling effort (59 per BS month)", "framework_recall_at_k", "sampling_at_k"),
            ("framework operating point", "framework_at_operating_point", "sampling_at_operating_point"),
        ),
        strict=True,
    ):
        labels, fw_vals, s_vals = [], [], []
        for d_i, design in enumerate(("attribute", "mus")):
            sub = detail[detail["design"] == design]
            per_rep = sub.groupby("replicate")[[fw_col, s_col]].mean()
            labels.append("attribute" if design == "attribute" else "monetary-unit")
            fw_vals.append(per_rep[fw_col].to_numpy())
            s_vals.append(per_rep[s_col].to_numpy())
            for k, (vals, color) in enumerate(((per_rep[s_col], CATEGORICAL[1]), (per_rep[fw_col], CATEGORICAL[0]))):
                x = d_i * 1.0 + (k - 0.5) * 0.35
                ax.scatter(
                    np.full(len(vals), x) + np.linspace(-0.05, 0.05, len(vals)),
                    vals,
                    s=22,
                    color=color,
                    edgecolor="#fcfcfb",
                    linewidth=1,
                    zorder=3,
                    label=("sampling" if k == 0 else "framework") if d_i == 0 else None,
                )
                ax.hlines(vals.mean(), x - 0.12, x + 0.12, color=INK_SECONDARY, linewidth=1.5)
        ax.axhline(0.70, color=STATUS["critical"], linewidth=1)
        ax.text(1.55, 0.71, "H1: 0.70", fontsize=7.5, color=INK_SECONDARY, ha="right")
        ax.set_xticks([0, 1], labels)
        ax.set_xlim(-0.6, 1.6)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_title(f"At {effort}", loc="left")
    axes[0].set_ylabel("Violation recall per replicate")
    axes[0].legend(loc="center left")
    _save(
        fig,
        ctx,
        "framework_vs_sampling",
        f"Framework vs NSA 530 sampling at equal review effort; dots are replicate recalls, bars their means; sampling "
        f"recall is the mean over 1,000 repetitions and counts every sampled violation as found. {SRC}.",
    )


def recall_at_k_curve(worlds: list[EvalWorld], amounts: list[pd.DataFrame], settings: Settings, ctx: Context) -> None:
    effort = round(float(np.mean([sampling.effort(a, settings.per_month) for a in amounts])))
    ks = sorted({25, 50, 100, effort, 250, 400, 600, 800})
    fw, att = [], []
    for k in ks:
        fw.append(np.mean([recall_at_k(w, k).mean() for w in worlds]))
        att.append(
            np.mean(
                [
                    sampling.sampling_detection(a, w.log, None, k, 200, settings.seed + k, "attribute").mean()
                    for w, a in zip(worlds, amounts, strict=True)
                ]
            )
        )
    fig, ax = new_figure(6.4, 4.0)
    ax.plot(ks, fw, color=CATEGORICAL[0], marker="o", label="framework (ranked review)")
    ax.plot(ks, att, color=CATEGORICAL[1], marker="o", label="attribute sampling")
    ax.axvline(effort, color="#c3c2b7", linewidth=1)
    ax.text(effort + 8, 0.5, f"NSA 530 effort ({effort} per replicate)", fontsize=7.5, color=INK_SECONDARY, va="center")
    ax.set_xlabel("Review effort k (items reviewed per replicate)")
    ax.set_ylabel("Violation recall")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, 1)
    ax.legend(loc="center right")
    ax.set_title("Recall at review effort k", loc="left")
    _save(
        fig,
        ctx,
        "recall_at_k",
        f"Violation recall at review effort k: framework ranking (checkpoint days, then severity, "
        f"then probability) vs attribute sampling (200 repetitions per k). {SRC}.",
    )


def ablation_figure(detection: pd.DataFrame, types: pd.DataFrame, ctx: Context) -> None:
    order = [
        "L1",
        "L2",
        "L1+L2",
        "isolation_forest",
        "ecod",
        "logistic_regression",
        "xgboost",
        "if_xgboost",
        "xgboost_integrated",
        "xgboost_no_kind",
        "framework",
        "framework, secondary rules downgraded",
    ]
    d = detection.set_index("detector").loc[order]
    subtle = types[types["target_layer"] == "L3"]
    fig, (ax1, ax2) = new_figure(10, 4.4, ncols=2, gridspec_kw={"width_ratios": [1.4, 1]})
    y = np.arange(len(order))
    ax1.barh(y, d["violation_recall"], height=0.6, color=CATEGORICAL[0])
    ax1.errorbar(
        d["violation_recall"],
        y,
        xerr=[d["violation_recall"] - d["recall_ci_low"], d["recall_ci_high"] - d["violation_recall"]],
        fmt="none",
        ecolor=INK_SECONDARY,
        elinewidth=1,
        capsize=2,
    )
    ax1.set_yticks(y, [o.replace("_", " ") for o in order])
    ax1.invert_yaxis()
    ax1.grid(axis="y", visible=False)
    ax1.grid(axis="x", visible=True)
    ax1.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax1.set_title("All types: violation recall (95 % CI)", loc="left")
    cols = [c for c in ("L1+L2", "isolation_forest", "xgboost", "xgboost_integrated", "framework") if c in subtle]
    means = subtle[cols].mean()
    ax2.bar(range(len(cols)), means.to_numpy(), width=0.6, color=CATEGORICAL[2])
    ax2.set_xticks(range(len(cols)), [c.replace("_", " ") for c in cols], rotation=30, ha="right")
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2.set_ylim(0, 1)
    ax2.set_title("Subtle types V24-V30: mean recall", loc="left")
    _save(
        fig,
        ctx,
        "ablations",
        f"Ablations: violation recall by detector (left) and mean recall on the subtle types "
        f"designed to evade every rule (right). {SRC}.",
    )


def robustness_figure(table: pd.DataFrame, ctx: Context) -> None:
    fig, ax = new_figure(8, 3.8)
    labels = [f"{a}: {s}" for a, s in zip(table["analysis"], table["setting"], strict=True)]
    y = np.arange(len(table))
    ax.errorbar(
        table["framework_recall"],
        y,
        xerr=[
            table["framework_recall"] - table["recall_ci_low"],
            table["recall_ci_high"] - table["framework_recall"],
        ],
        fmt="o",
        color=CATEGORICAL[0],
        ecolor=INK_SECONDARY,
        elinewidth=1,
        capsize=2,
        markersize=5,
    )
    ax.axvline(0.70, color=STATUS["critical"], linewidth=1)
    ax.text(0.702, len(table) - 0.6, "H1: 0.70", fontsize=7.5, color=INK_SECONDARY, va="bottom")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0%}"))
    ax.set_xlabel("Framework violation recall (95 % CI)")
    ax.set_title("Robustness of framework recall", loc="left")
    _save(
        fig,
        ctx,
        "robustness",
        "Framework recall under changed injection rate, magnitude, training seed and with the "
        "burst days kept. Source: hybrid dataset, robustness worlds.",
    )


def runtime_figure(runtime: pd.DataFrame, ctx: Context) -> None:
    fig, ax = new_figure(6.4, 3.4)
    data = runtime.iloc[::-1]
    ax.barh(data["step"], data["seconds"] / 60, height=0.6, color=CATEGORICAL[0])
    for y, seconds in enumerate(data["seconds"]):
        ax.text(seconds / 60, y, f" {seconds / 60:.1f}", va="center", fontsize=7.5, color=INK_SECONDARY)
    ax.set_xlabel("Minutes")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_title("Runtime per pipeline step", loc="left")
    _save(
        fig,
        ctx,
        "runtime",
        "Wall-clock minutes per pipeline step on one laptop (fixed n_jobs); source: run records in outputs/runs/.",
    )
