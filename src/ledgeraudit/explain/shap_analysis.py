"""SHAP for the framework's Layer 3 model: TreeSHAP from XGBoost's native pred_contribs (checked against
shap.TreeExplainer), stability across bootstrap retrains and fidelity by feature replacement."""

from __future__ import annotations

import itertools
import re
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import kendalltau

from ledgeraudit.features.build import ACCOUNT_PREFIX, FLAG_PREFIX, KIND_PREFIX

READABLE = {
    "log_amount": "entry amount (log NPR)",
    "line_count": "number of journal lines",
    "max_line_share": "largest line / entry total",
    "unbalanced_paisa": "debits minus credits (paisa)",
    "acct_unseen_in_train": "lines on accounts never used in train",
    "manual_entry": "entered by the user (not the posting service)",
    "days_to_month_end": "days to BS month end",
    "fy_month": "fiscal-year month",
    "entry_lag_days": "days between business date and entry date",
    "round_1000": "amount a multiple of NPR 1,000",
    "round_100": "amount a multiple of NPR 100",
    "first_digit_surprise": "first-digit rarity under Benford",
    "min_pair_share_log": "rarity of the rarest debit-credit account pair",
    "unseen_pairs": "account pairs never seen in train",
    "vat_rate_deviation": "invoice VAT / taxable - 13 %",
    "invoice_discount_ratio": "invoice discount ratio",
    "pay_cash": "cash sale",
    "pay_tendered": "card / mobile sale",
    "pay_credit": "credit sale",
    "walk_in": "walk-in customer",
    "registered_buyer": "VAT-registered buyer",
    "due_days": "days from invoice to due date",
    "qty_ratio_max": "largest quantity / item's typical quantity",
    "qty_ratio_mean": "mean quantity / item's typical quantity",
    "discount_ratio_max": "largest line discount ratio",
    "exempt_lines": "number of VAT-exempt lines",
    "cn_vat_rate_deviation": "credit-note VAT / taxable - 13 %",
    "cn_days_after_invoice": "credit note days after its invoice",
    "cost_drift_max": "highest unit cost / item's train cost",
    "cost_drift_mean": "mean unit cost / item's train cost",
    "billed_over_accrued_max": "billed / received value (bill lines)",
    "purchase_tax_rate": "purchase tax / subtotal",
    "supplier_pan_missing": "supplier PAN missing",
    "expense_is_rent": "rent expense",
    "receipt_share_of_invoice": "receipt / invoice total",
    "tds_rate": "TDS / payment amount",
    "payment_allocations": "documents allocated by the payment",
    "payment_near_threshold": "payment just below Rs 50,000",
    "credit_utilisation": "customer exposure / credit limit",
    "credit_utilisation_trend": "change in credit utilisation",
    "account_zscore_30": "amount z-score vs same account and branch, 30 days",
    "account_history_30": "postings to the same account and branch, 30 days",
    "flag_total": "number of Layer 1/2 findings on the entry (all rules)",
    "flag_l1_decision": "Layer 1 critical/high findings on the entry",
    "flag_l2_decision": "Layer 2 integrity/chronology findings on the entry",
    "flag_je_risk_score": "journal-entry risk score (L2-JE-01)",
}


def readable(name: str) -> str:
    if name in READABLE:
        return READABLE[name]
    if name.startswith(ACCOUNT_PREFIX):
        account, side = name[len(ACCOUNT_PREFIX) :].rsplit("_", 1)
        return f"{'debits' if side == 'dr' else 'credits'} account {account}"
    if name.startswith(KIND_PREFIX):
        return f"document kind {name[len(KIND_PREFIX) :].replace('_', ' ').lower()}"
    if name.startswith(FLAG_PREFIX):
        return f"Layer 1/2 finding {name[len(FLAG_PREFIX) :]}"
    if name.startswith("branch_"):
        return f"branch {name[7:]}"
    match = re.match(r"(customer|supplier)_(count|amount)_(\d+)", name)
    if match:
        return f"{match.group(1)} {match.group(2)} in previous {match.group(3)} days"
    match = re.match(r"(customer|supplier)_window_(\d+)_has_burst", name)
    if match:
        return f"{match.group(1)} {match.group(2)}-day window overlaps a removed burst day"
    if name.endswith("days_since_prev"):
        return f"days since the {name.split('_')[0]}'s previous activity"
    return name.replace("_", " ")


def contributions(model: Any, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """SHAP values (log-odds) per feature and the base value, from XGBoost's native TreeSHAP."""
    booster = model.get_booster()
    contrib = booster.predict(xgb.DMatrix(x, feature_names=list(x.columns)), pred_contribs=True)
    return contrib[:, :-1], contrib[:, -1]


def check_against_shap(model: Any, x: pd.DataFrame) -> float:
    """Largest absolute difference between native pred_contribs and shap.TreeExplainer."""
    import shap

    native, _ = contributions(model, x)
    reference = shap.TreeExplainer(model).shap_values(x)
    return float(np.max(np.abs(native - np.asarray(reference))))


def global_importance(values: np.ndarray, columns: list[str]) -> pd.Series:
    return pd.Series(np.abs(values).mean(axis=0), index=columns).sort_values(ascending=False, kind="stable")


def base_estimators(trained: Any) -> list[Any]:
    """The XGBoost models inside the bootstrap retrains (each is calibrated around a FrozenEstimator)."""
    return [b.estimator.estimator for b in trained.bootstrap]


def stability(
    main: Any, retrains: list[Any], x: pd.DataFrame, local_rows: np.ndarray, top_global: int, top_local: int
) -> tuple[dict[str, float], pd.DataFrame]:
    """Kendall tau between the global top-k rankings of every pair of models (the main model and the bootstrap
    retrains), and local top-k sign agreement of each retrain with the main model on the given rows."""
    columns = list(x.columns)
    models = [main, *retrains]
    values = [contributions(m, x)[0] for m in models]
    rankings = [global_importance(v, columns) for v in values]
    union = sorted(set(itertools.chain.from_iterable(r.index[:top_global] for r in rankings)))
    taus = np.eye(len(models))
    for i, j in itertools.combinations(range(len(models)), 2):
        tau = kendalltau(rankings[i].reindex(union).to_numpy(), rankings[j].reindex(union).to_numpy()).statistic
        taus[i, j] = taus[j, i] = tau
    main_vals = values[0][local_rows]
    agreements = []
    for v in values[1:]:
        other = v[local_rows]
        for r in range(len(local_rows)):
            top = np.argsort(-np.abs(main_vals[r]), kind="stable")[:top_local]
            agreements.append(float(np.mean(np.sign(main_vals[r, top]) == np.sign(other[r, top]))))
    pair = taus[np.triu_indices(len(models), 1)]
    labels = ["main"] + [f"retrain {i + 1}" for i in range(len(retrains))]
    return (
        {
            "global_top_k": top_global,
            "kendall_tau_mean": float(np.mean(pair)),
            "kendall_tau_min": float(np.min(pair)),
            "local_top_k": top_local,
            "local_sign_agreement": float(np.mean(agreements)) if agreements else float("nan"),
            "local_rows": len(local_rows),
        },
        pd.DataFrame(taus, index=labels, columns=labels),
    )


def fidelity(model: Any, x: pd.DataFrame, medians: pd.Series, ks: list[int], repeats: int, seed: int) -> pd.DataFrame:
    """Mean drop in the model's log-odds when the top-k SHAP features of each row are set to their train
    medians, against k randomly chosen features (repeated draws)."""
    values, _ = contributions(model, x)
    booster = model.get_booster()
    columns = list(x.columns)

    def margin(frame: pd.DataFrame) -> np.ndarray:
        return booster.predict(xgb.DMatrix(frame, feature_names=columns), output_margin=True)

    original = margin(x)
    rng = np.random.default_rng(seed)
    rows = []
    order = np.argsort(-np.abs(values), axis=1, kind="stable")
    med = medians.reindex(columns).to_numpy()
    for k in ks:
        top = x.to_numpy(copy=True)
        for r in range(len(top)):
            top[r, order[r, :k]] = med[order[r, :k]]
        drop_top = original - margin(pd.DataFrame(top, columns=columns, index=x.index))
        random_drops = []
        for _ in range(repeats):
            rnd = x.to_numpy(copy=True)
            for r in range(len(rnd)):
                pick = rng.choice(len(columns), k, replace=False)
                rnd[r, pick] = med[pick]
            random_drops.append(original - margin(pd.DataFrame(rnd, columns=columns, index=x.index)))
        rows.append(
            {
                "k": k,
                "mean_drop_top_k": float(np.mean(drop_top)),
                "mean_drop_random_k": float(np.mean(random_drops)),
                "share_rows_top_beats_random": float(np.mean(drop_top > np.mean(random_drops, axis=0))),
            }
        )
    return pd.DataFrame(rows)
