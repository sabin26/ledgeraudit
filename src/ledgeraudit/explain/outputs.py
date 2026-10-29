"""Transparent and opaque outputs built from identical predictions, and the H2 rubric
(docs/analysis_plan.md §9). There are no human participants: H2 is assessed on the artefact."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ledgeraudit.evaluate.metrics import expected_calibration_error
from ledgeraudit.explain.shap_analysis import readable
from ledgeraudit.money import format_npr
from ledgeraudit.registry import FINDING_COLUMNS, STATUS, Rule

PROVENANCE = (
    "Hybrid dataset: a system-generated simulated SME ledger (fictitious business traded through the "
    "accounting system by a load-simulation client) with researcher-injected violations; not real SME data."
)
INTENDED_USE = (
    "Pre-audit decision support only. Not an audit opinion, not evidence of misconduct and not a tax "
    "assessment; corroborate with source documents before any conclusion."
)
NO_PARTICIPANTS = "H2 is assessed on the artefact: no human participants took part."


def l3_findings(
    frame: pd.DataFrame,
    flagged: np.ndarray,
    probability: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    shap_values: np.ndarray,
    columns: list[str],
    tau: float,
    amount_paisa: np.ndarray,
) -> pd.DataFrame:
    """One Layer 3 finding per entry the model flags (probability >= tau), with its interval and top-5 SHAP.
    `amount_paisa` is the entry's debit total from the journal, aligned with `frame`."""
    idx = np.flatnonzero(flagged)
    rows = []
    ids = frame.index.to_numpy()
    for i in idx.tolist():
        top = np.argsort(-np.abs(shap_values[i]), kind="stable")[:5]
        shap_top = [
            {
                "feature": columns[j],
                "label": readable(columns[j]),
                "value": None if pd.isna(frame.iloc[i][columns[j]]) else float(frame.iloc[i][columns[j]]),
                "shap": float(shap_values[i, j]),
            }
            for j in top
        ]
        drivers = "; ".join(f"{s['label']} ({s['shap']:+.2f})" for s in shap_top[:3])
        rows.append(
            {
                "finding_id": f"L3-{str(ids[i])[:12]}",
                "layer": 3,
                "rule_id": "L3-XGB-01",
                "rule_version": 1,
                "verification": "model",
                "severity": "medium",
                "category": "model",
                "entity_type": "journal_entry",
                "entity_id": str(ids[i]),
                "entry_id": str(ids[i]),
                "document_ref": "",
                "branch_code": str(frame.iloc[i]["branch_code"]),
                "business_date": str(frame.iloc[i].get("business_date", ""))[:10],
                "bs_period": "",
                "amount_paisa": int(amount_paisa[i]),
                "amount_npr": format_npr(int(amount_paisa[i])),
                "expected": f"probability below the review threshold {tau:.3f}",
                "observed": f"calibrated probability {probability[i]:.3f} "
                f"(5th-95th percentile over 10 retrains: {low[i]:.3f}-{high[i]:.3f})",
                "evidence": json.dumps(
                    {"probability": float(probability[i]), "interval": [float(low[i]), float(high[i])]}
                ),
                "probability": float(probability[i]),
                "probability_interval": f"{low[i]:.3f}-{high[i]:.3f}",
                "shap_top": json.dumps(shap_top),
                "explanation": (
                    f"Layer 3 model: calibrated probability {probability[i]:.3f} (interval {low[i]:.3f}-{high[i]:.3f}) "
                    f"is at or above the review threshold {tau:.3f}. Largest contributions: {drivers}."
                ),
                "source_citation": "Layer 3 XGBoost model (docs/model_card.md); TreeSHAP contributions in log-odds",
                "source_file": "docs/model_card.md",
                "source_page": "",
                "status": STATUS,
            }
        )
    return pd.DataFrame(rows, columns=list(FINDING_COLUMNS))


def transparent(rule_findings: pd.DataFrame, model_findings: pd.DataFrame, flagged_entries: set[str]) -> pd.DataFrame:
    """Every finding attached to a flagged entry (rules and model), with provenance and intended use."""
    rules = rule_findings[rule_findings["entry_id"].isin(flagged_entries)]
    out = pd.concat([rules, model_findings], ignore_index=True)
    out["provenance"] = PROVENANCE
    out["intended_use"] = INTENDED_USE
    return out


def opaque(entries: pd.Index, raw_score: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"entity_id": entries, "score": raw_score})


def entry_criteria(
    transparent_out: pd.DataFrame,
    flagged_entries: set[str],
    registry: dict[str, Rule],
    sources_dir: Path,
    project_root: Path,
    known_entries: set[str],
) -> pd.DataFrame:
    """The rubric criteria for each transparent output (one per flagged entry)."""
    by_entry = transparent_out.groupby("entry_id")

    def source_ok(row: pd.Series) -> bool:
        if row["rule_id"] == "L3-XGB-01":
            return (project_root / str(row["source_file"])).exists()
        rule = registry.get(str(row["rule_id"]))
        if rule is None:
            return False
        file = str(row["source_file"])
        if not file:  # NSA and NFRS: a named standard and section, no local file
            return bool(row["source_citation"])
        return (sources_dir / file).exists() and bool(str(row["source_page"]))

    t_rows = []
    for entry in sorted(flagged_entries):
        group = by_entry.get_group(entry) if entry in by_entry.groups else transparent_out.iloc[0:0]
        resolvable = entry in known_entries
        sources = [source_ok(r) for _, r in group.iterrows()]
        statuses = sorted(set(group["verification"]))
        explained = bool(len(group)) and bool((group["explanation"].str.len() > 0).all())
        uncertainty = bool(len(group)) and bool(
            ((group["status"] == STATUS) | (group["probability_interval"] != "")).all()
        )
        traceable = resolvable and bool(sources) and all(sources)
        supported = traceable and explained
        t_rows.append(
            {
                "entry": entry,
                "traceable": traceable,
                "has_source": bool(sources) and all(sources),
                "statuses": ",".join(statuses),
                "explained": explained,
                "uncertainty": uncertainty,
                "unsupported_adverse": not supported,
            }
        )
    return pd.DataFrame(
        t_rows,
        columns=["entry", "traceable", "has_source", "statuses", "explained", "uncertainty", "unsupported_adverse"],
    )


def rubric(
    transparent_out: pd.DataFrame,
    opaque_out: pd.DataFrame,
    flagged_entries: set[str],
    registry: dict[str, Rule],
    sources_dir: Path,
    project_root: Path,
    known_entries: set[str],
    y: np.ndarray,
    calibrated: np.ndarray,
    raw: np.ndarray,
    stability: dict[str, float],
    fidelity: pd.DataFrame,
    criteria: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Score both conditions on the pre-registered criteria. Units are flagged entries (one output each);
    `criteria` are the per-output criteria when already computed (`entry_criteria`)."""
    if criteria is None:
        criteria = entry_criteria(transparent_out, flagged_entries, registry, sources_dir, project_root, known_entries)
    t = criteria
    n = max(len(t), 1)
    status_counts = transparent_out["verification"].value_counts(normalize=True).round(4).to_dict()
    ece_calibrated = expected_calibration_error(y, calibrated)
    ece_raw = expected_calibration_error(y, raw)
    top3 = fidelity.loc[fidelity["k"] == 3].iloc[0] if (fidelity["k"] == 3).any() else fidelity.iloc[0]
    rows = [
        (
            "Traceability (share of outputs with valid rule/model, source and entity links)",
            float(t["traceable"].mean()) if len(t) else float("nan"),
            0.0,
            "higher",
        ),
        (
            "Source coverage (share of outputs naming a resolvable source)",
            float(t["has_source"].mean()) if len(t) else float("nan"),
            0.0,
            "higher",
        ),
        (
            "Source status mix in transparent outputs (share of findings)",
            json.dumps(status_counts),
            "none shown",
            "all shown",
        ),
        (
            "Calibration error of the probability shown (ECE, all test entries)",
            ece_calibrated,
            ece_raw,
            "lower",
        ),
        (
            "Explanation availability (share of outputs)",
            float(t["explained"].mean()) if len(t) else float("nan"),
            0.0,
            "higher",
        ),
        (
            "Explanation stability: Kendall tau of global top-10 over retrains (mean of pairs)",
            stability["kendall_tau_mean"],
            "not available",
            "higher",
        ),
        (
            "Explanation stability: local top-5 SHAP sign agreement",
            stability["local_sign_agreement"],
            "not available",
            "higher",
        ),
        (
            "Explanation fidelity: mean log-odds drop, top-3 vs random-3 features",
            f"{top3['mean_drop_top_k']:.3f} vs {top3['mean_drop_random_k']:.3f}",
            "not available",
            "top-k > random-k",
        ),
        (
            "Uncertainty language present (share of outputs)",
            float(t["uncertainty"].mean()) if len(t) else float("nan"),
            0.0,
            "higher",
        ),
        (
            "Outputs that could support an adverse conclusion without traceable evidence (count)",
            int(t["unsupported_adverse"].sum()) if len(t) else 0,
            len(opaque_out),
            "lower",
        ),
        ("Flagged outputs scored", n, len(opaque_out), "same predictions"),
    ]

    def text(value: object) -> str:
        return f"{value:.4f}" if isinstance(value, float) else str(value)

    table = pd.DataFrame(rows, columns=["criterion", "transparent", "opaque", "better"])
    table["transparent"] = table["transparent"].map(text)
    table["opaque"] = table["opaque"].map(text)
    return table
