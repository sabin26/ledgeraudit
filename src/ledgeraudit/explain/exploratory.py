"""Exploratory checks of the explanations (docs/analysis_plan.md §12), added after the pre-registered H2 rubric:

- Mechanism recovery: for each caught subtle violation, whether the top SHAP features of its most probable entry
  name the mechanism its injector used (fixed from the injector code in `inject/types_subtle.py` before the
  check was run), against chance and against the global ranking.
- Rule attribution: for each caught rule-targeted violation, whether the transparent output cites the rule the
  injection violates.
- Intermediate output conditions between opaque and transparent, to isolate what SHAP adds.
"""

from __future__ import annotations

from math import comb

import numpy as np
import pandas as pd

from ledgeraudit.evaluate.detectors import AUDIT_TAMPER, EvalWorld, violation_detected
from ledgeraudit.inject.catalogue import SUBTLE, by_code

LABEL = "Exploratory (post hoc, not pre-registered): "

# Features that encode each subtle injector's mechanism; an entry ending in "_" is a prefix.
MECHANISM: dict[str, tuple[str, ...]] = {
    "V24": ("qty_ratio_max", "qty_ratio_mean"),
    "V25": ("acct_", "unseen_pairs", "min_pair_share_log"),
    "V26": ("discount_ratio_max", "invoice_discount_ratio"),
    "V27": ("round_1000", "round_100", "receipt_share_of_invoice", "first_digit_surprise"),
    "V28": ("days_to_month_end", "cn_days_after_invoice"),
    "V29": (
        "customer_days_since_prev",
        "customer_count_7",
        "customer_count_30",
        "customer_amount_7",
        "customer_amount_30",
        "days_to_month_end",
    ),
    "V30": ("cost_drift_max", "cost_drift_mean"),
}


def mechanism_mask(columns: list[str], vtype: str) -> np.ndarray:
    names = MECHANISM[vtype]
    return np.array([any(c == n or (n.endswith("_") and c.startswith(n)) for n in names) for c in columns])


def chance_of_hit(total: int, relevant: int, k: int) -> float:
    """Probability that k features drawn at random include at least one of `relevant` among `total`."""
    if relevant <= 0:
        return 0.0
    return 1.0 - comb(total - relevant, k) / comb(total, k)


def mechanism_recovery(
    worlds: list[EvalWorld],
    shap_values: list[np.ndarray],
    columns: list[str],
    tau: float,
    global_order: list[str],
    k: int = 3,
) -> pd.DataFrame:
    """Per subtle type: among violations Layer 3 catches, the share whose most probable touched entry has a
    mechanism feature as its largest |SHAP| contribution, among its top k, and among its top k positive ones."""
    rows = []
    for vtype in SUBTLE:
        mask = mechanism_mask(columns, vtype)
        top1, topk, topk_pos, caught, total = [], [], [], 0, 0
        for w, values in zip(worlds, shap_values, strict=True):
            p = w.scores["xgboost_integrated"]
            position = {e: i for i, e in enumerate(w.frame.index)}
            for entries in w.log.loc[w.log["violation_type"] == vtype, "entries"]:
                total += 1
                idx = [position[e] for e in entries if e in position and p[position[e]] >= tau]
                if not idx:
                    continue
                caught += 1
                row = values[max(idx, key=lambda i: p[i])]
                order = np.argsort(-np.abs(row), kind="stable")
                positive = [j for j in np.argsort(-row, kind="stable")[:k] if row[j] > 0]
                top1.append(bool(mask[order[0]]))
                topk.append(bool(mask[order[:k]].any()))
                topk_pos.append(bool(mask[positive].any()) if positive else False)
        global_mask = mechanism_mask(global_order[:k], vtype)
        rows.append(
            {
                "violation_type": vtype,
                "mechanism_features": ", ".join(MECHANISM[vtype]),
                "mechanism_columns": int(mask.sum()),
                "violations": total,
                "caught_by_layer3": caught,
                "top1_is_mechanism": float(np.mean(top1)) if top1 else float("nan"),
                f"top{k}_includes_mechanism": float(np.mean(topk)) if topk else float("nan"),
                f"top{k}_positive_includes_mechanism": float(np.mean(topk_pos)) if topk_pos else float("nan"),
                f"chance_top{k}": chance_of_hit(len(columns), int(mask.sum()), k),
                f"global_top{k}_includes_mechanism": bool(global_mask.any()),
            }
        )
    return pd.DataFrame(rows)


def rule_attribution(worlds: list[EvalWorld], findings: list[pd.DataFrame]) -> pd.DataFrame:
    """Per rule-targeted type: among violations the framework catches, the share whose output cites the rule the
    injection violates (a finding of that rule on a flagged touched entry; for L2-AT-02, a checkpoint day whose
    evidence lists a touched entry) and the share citing any rule the type may trigger."""
    rows = []
    types = sorted(set(pd.concat([w.log["violation_type"] for w in worlds])) - set(SUBTLE))
    for vtype in types:
        spec = by_code(vtype)[0]
        caught, violated, expected = 0, 0, 0
        for w, f in zip(worlds, findings, strict=True):
            hits = violation_detected(w, w.flags["framework"], uses_layer2=True)
            flagged = set(w.frame.index[w.flags["framework"]])
            fired = f[f["entry_id"].isin(flagged)].groupby("entry_id")["rule_id"].agg(set).to_dict()
            for hit, entries, t in zip(hits, w.log["entries"], w.log["violation_type"], strict=True):
                if t != vtype or not hit:
                    continue
                caught += 1
                cited: set[str] = set().union(*(fired.get(e, set()) for e in entries))
                if t in AUDIT_TAMPER and set(entries) & w.segment_entries:
                    cited.add("L2-AT-02")
                violated += spec.rule_id in cited
                expected += bool(cited & spec.expected_rules)
        rows.append(
            {
                "violation_type": vtype,
                "target_layer": spec.target_layer,
                "violated_rule": spec.rule_id,
                "caught_by_framework": caught,
                "output_cites_violated_rule": violated / caught if caught else float("nan"),
                "output_cites_an_expected_rule": expected / caught if caught else float("nan"),
            }
        )
    return pd.DataFrame(rows)


CONDITIONS = (
    ("opaque: entity and raw score (pre-registered)", False, False, False, False),
    ("calibrated probability, interval and review statement", True, False, False, False),
    ("rules with sources and calibrated probability, no SHAP", True, True, True, False),
    ("transparent: rules, sources, probability and SHAP (pre-registered)", True, True, True, True),
)


def condition_rubric(entries: pd.DataFrame) -> pd.DataFrame:
    """The H2 criteria for four output conditions built from the same flagged entries. `entries` has one row per
    flagged output with `traceable` and `uncertainty` (as scored for the transparent output) and `rule_flagged`
    (a decision rule flagged the entry; otherwise Layer 3 alone did). An output's flag is explained by its rule
    finding when a rule flagged it, and only by SHAP contributions when Layer 3 alone did."""
    l3_only = ~entries["rule_flagged"].astype(bool)
    rows = []
    for name, shows_probability, shows_rules, shows_sources, shows_shap in CONDITIONS:
        traceable = entries["traceable"].astype(bool) & shows_sources
        explained = (entries["rule_flagged"].astype(bool) & shows_rules) | (l3_only & shows_shap)
        uncertainty = entries["uncertainty"].astype(bool) & shows_probability
        rows.append(
            {
                "condition": name,
                "outputs": len(entries),
                "traceability": float(traceable.mean()),
                "flag_reason_explained": float(explained.mean()),
                "flag_reason_explained_layer3_only": float(explained[l3_only].mean()) if l3_only.any() else np.nan,
                "uncertainty_stated": float(uncertainty.mean()),
                "unsupported_adverse_outputs": int((~(traceable & explained)).sum()),
            }
        )
    return pd.DataFrame(rows)
