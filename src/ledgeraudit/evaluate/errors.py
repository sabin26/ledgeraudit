"""Error analysis and the false-positive burden on the uninjected clean world."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ledgeraudit.evaluate.detectors import EvalWorld, decision_rules, violation_detected
from ledgeraudit.registry import Rule


def clean_burden(world: EvalWorld, registry: dict[str, Rule], tau: float) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Flags on the uninjected test split: every one is a false positive. Drivers by rule and by Layer 3."""
    n = len(world.frame)
    l1, l2 = decision_rules(registry)
    rows = [
        {"driver": "any (framework flag)", "flags_on_its_own": True, "entries": int(world.flags["framework"].sum())}
    ]
    for rule_id in sorted(registry):
        col = f"flag_{rule_id}"
        if col in world.frame:
            count = int((world.frame[col].fillna(0) > 0).sum())
            if count:
                rows.append({"driver": rule_id, "flags_on_its_own": rule_id in l1 + l2, "entries": count})
    rows.append(
        {
            "driver": "Layer 3 probability >= tau (framework model)",
            "flags_on_its_own": True,
            "entries": int((world.scores["xgboost_integrated"] >= tau).sum()),
        }
    )
    table = pd.DataFrame(rows)
    table["per_1000_entries"] = 1000 * table["entries"] / n
    return table, {
        "entries": n,
        "framework_flags": int(world.flags["framework"].sum()),
        "framework_fp_per_1000": float(1000 * world.flags["framework"].mean()),
        "rule_flags": int(world.flags["L1+L2"].sum()),
        "l3_flags": int((world.scores["xgboost_integrated"] >= tau).sum()),
    }


def error_analysis(
    worlds: list[EvalWorld], train_frame: pd.DataFrame, columns: list[str], top: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The highest-ranked false positives and the lowest-scored missed violations, each with the facts that
    explain it: the rules that fired, the probability, and the features furthest from their train median."""
    med = train_frame[columns].median()
    iqr = (train_frame[columns].quantile(0.75) - train_frame[columns].quantile(0.25)).replace(0, np.nan)

    def deviations(row: pd.Series) -> str:
        # A flag column absent from a world means the flag never fired there.
        values = row.reindex(columns).astype(float)
        values[[c for c in columns if c.startswith("flag_") and c not in row.index]] = 0.0
        # Every test entry lies in fiscal months 10-12, outside the train months, so fy_month says nothing
        # about the entry itself.
        z = ((values - med) / iqr).abs().drop("fy_month", errors="ignore").dropna()
        z = z.sort_values(ascending=False).head(3)
        return "; ".join(f"{c}={values[c]:.4g} (train median {med[c]:.4g})" for c in z.index)

    fps, fns = [], []
    for w in worlds:
        flag_cols = [c for c in w.frame.columns if c.startswith("flag_L")]
        neg = (w.y == 0) & w.flags["framework"]
        for idx in np.flatnonzero(neg):
            row = w.frame.iloc[idx]
            fired = [c[5:] for c in flag_cols if row[c] > 0]
            fps.append(
                {
                    "world": w.name,
                    "entry_id": str(w.frame.index.to_numpy()[idx]),
                    "document_kind": row["document_kind"],
                    "score": float(w.rank_score[idx]) if w.rank_score is not None else float("nan"),
                    "probability": float(w.scores["xgboost_integrated"][idx]),
                    "rules_fired": ", ".join(fired) or "none",
                    "explanation": deviations(row),
                }
            )
        hits = violation_detected(w, w.flags["framework"], uses_layer2=True)
        p_of = dict(zip(w.frame.index, w.scores["xgboost_integrated"], strict=True))
        for i in np.flatnonzero(~hits):
            item = w.log.iloc[i]
            entries = [e for e in item["entries"] if e in p_of]
            best = max(entries, key=lambda e: p_of[e]) if entries else ""
            best_row = w.frame.loc[w.frame.index == best].iloc[0] if best else None
            fns.append(
                {
                    "world": w.name,
                    "injection_id": item["injection_id"],
                    "violation_type": item["violation_type"],
                    "variant": item["variant"],
                    "entry_id": best,
                    "probability": float(p_of[best]) if best else float("nan"),
                    "explanation": deviations(best_row) if best_row is not None else "entry not in the test population",
                }
            )
    # A recorded entry is a false positive in every replicate that flags it: list it once, with the count.
    fp = pd.DataFrame(fps)
    replicates = fp.groupby("entry_id")["world"].transform("nunique")
    fp = fp.assign(replicates_flagged=replicates).sort_values(
        ["score", "world"], ascending=[False, True], kind="stable"
    )
    fp = fp.drop_duplicates("entry_id").head(top)
    fn = pd.DataFrame(fns)
    fn = fn.sort_values("probability", kind="stable").head(top) if len(fn) else fn
    return fp, fn
