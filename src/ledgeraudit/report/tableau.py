"""Tidy CSV extracts for a Tableau dashboard (docs/tableau_dashboard_spec.md describes the sheets)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ledgeraudit.evaluate.detectors import EvalWorld

FINDING_FIELDS = [
    "finding_id",
    "layer",
    "rule_id",
    "verification",
    "severity",
    "category",
    "entity_type",
    "entity_id",
    "entry_id",
    "document_ref",
    "branch_code",
    "business_date",
    "bs_period",
    "amount_npr",
    "probability",
    "split",
    "in_clean_population",
    "status",
]


def findings_extract(findings: pd.DataFrame) -> pd.DataFrame:
    out = findings[FINDING_FIELDS].copy()
    out["amount_npr"] = pd.to_numeric(out["amount_npr"], errors="coerce")
    out["decision_rule"] = out["severity"].isin(["critical", "high"]) | (out["layer"] == 3)
    return out


def _amount_npr(world: EvalWorld) -> np.ndarray:
    if world.amount_paisa is None:
        raise ValueError(f"world {world.name} was loaded without its journal amounts")
    return world.amount_paisa / 100


def entry_scores(worlds: list[EvalWorld], journal: pd.DataFrame) -> pd.DataFrame:
    """One row per entry and world: the framework model's probability, the framework flag and the label."""
    je = journal.set_index("entry_id")
    parts = []
    for w in worlds:
        ids = w.frame.index
        known = ids.isin(je.index)
        parts.append(
            pd.DataFrame(
                {
                    "world": w.name,
                    "replicate": w.replicate,
                    "entry_id": ids,
                    "business_date": pd.Series(je["business_date_ad"].reindex(ids).to_numpy()).dt.strftime("%Y-%m-%d"),
                    "bs_month": je["bs_month"].reindex(ids).to_numpy(),
                    "branch_code": w.frame["branch_code"].to_numpy(),
                    "document_kind": w.frame["document_kind"].to_numpy(),
                    "amount_npr": _amount_npr(w),
                    "probability": w.scores["xgboost_integrated"],
                    "flagged_by_rules": w.flags["L1+L2"],
                    "flagged_by_framework": w.flags["framework"],
                    "injected": w.y.astype(bool),
                    "violation_types": w.frame["violation_types"].fillna("").to_numpy(),
                    "recorded_entry": known,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def monthly_kpis(kpis: pd.DataFrame, findings: pd.DataFrame) -> pd.DataFrame:
    counts = (
        findings.assign(bs_period=findings["bs_period"].astype(str).str[:7])
        .groupby(["bs_period", "branch_code"])
        .agg(findings=("finding_id", "size"), decision_findings=("decision_rule", "sum"))
        .reset_index()
    )
    out = kpis.merge(counts, on=["bs_period", "branch_code"], how="left")
    out[["findings", "decision_findings"]] = out[["findings", "decision_findings"]].fillna(0).astype(int)
    return out


def rule_coverage(registry_table: pd.DataFrame, findings: pd.DataFrame) -> pd.DataFrame:
    counts = findings.groupby("rule_id").agg(
        natural_findings=("finding_id", "size"), natural_findings_clean=("in_clean_population", "sum")
    )
    out = registry_table.merge(counts, left_on="rule_id", right_index=True, how="left")
    out[["natural_findings", "natural_findings_clean"]] = (
        out[["natural_findings", "natural_findings_clean"]].fillna(0).astype(int)
    )
    return out


def sampling_extract(detail: pd.DataFrame) -> pd.DataFrame:
    """Recall per replicate, design and effort level for the framework and the sampling baseline."""
    rows = []
    for (design, replicate), g in detail.groupby(["design", "replicate"]):
        for effort, fw, sm in (
            ("sampling effort (59 per BS month)", "framework_recall_at_k", "sampling_at_k"),
            ("framework operating point", "framework_at_operating_point", "sampling_at_operating_point"),
        ):
            rows.append(
                {
                    "design": design,
                    "replicate": replicate,
                    "effort": effort,
                    "method": "framework",
                    "recall": float(g[fw].mean()),
                }
            )
            rows.append(
                {
                    "design": design,
                    "replicate": replicate,
                    "effort": effort,
                    "method": "sampling",
                    "recall": float(g[sm].mean()),
                }
            )
    return pd.DataFrame(rows)


def recall_by_type(per_type: pd.DataFrame) -> pd.DataFrame:
    detectors = [
        c
        for c in per_type.columns
        if c not in {"violation_type", "target_layer", "instances"} and not c.endswith(("_ci_low", "_ci_high"))
    ]
    return per_type.melt(
        id_vars=["violation_type", "target_layer", "instances"],
        value_vars=detectors,
        var_name="detector",
        value_name="recall",
    )


def shap_local(transparent: pd.DataFrame) -> pd.DataFrame:
    rows = []
    model = transparent[transparent["rule_id"] == "L3-XGB-01"]
    for r in model.itertuples(index=False):
        for rank, item in enumerate(json.loads(str(r.shap_top)), start=1):
            rows.append(
                {
                    "world": r.world,
                    "entry_id": r.entry_id,
                    "probability": r.probability,
                    "rank": rank,
                    "feature": item["feature"],
                    "label": item["label"],
                    "feature_value": item["value"],
                    "shap_log_odds": item["shap"],
                }
            )
    return pd.DataFrame(rows)


def write(out_dir: Path, extracts: dict[str, pd.DataFrame]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in extracts.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False)
