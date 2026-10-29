"""Layer 3 models on train and validation only.

- Isolation Forest (Liu, Ting and Zhou 2008) and ECOD (Li et al. 2023): unsupervised, fit on train features.
- L2-regularised logistic regression and XGBoost (Chen and Guestrin 2016): supervised on train injections;
  hyperparameters by expanding-window CV over BS months inside train (Bergmeir and Benitez 2012), scored by
  average precision.
- Calibration on validation, isotonic vs Platt chosen by cross-validated Brier score on validation
  (CalibratedClassifierCV(FrozenEstimator(model))).
- Thresholds on validation: maximise F2 with at most a configured share of entries flagged.
- XGBoost probability interval: 5th-95th percentile over bootstrap retrains.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pyod.models.ecod import ECOD
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ledgeraudit.split import Fold

log = logging.getLogger(__name__)


@dataclass
class Dataset:
    x: pd.DataFrame
    y: np.ndarray
    fy_month: np.ndarray


@dataclass
class Threshold:
    value: float
    f2: float
    flagged_share: float
    recall: float
    precision: float


@dataclass
class Trained:
    name: str
    model: Any
    columns: list[str]
    calibrator: Any = None
    calibration_method: str = ""
    threshold: Threshold | None = None
    params: dict[str, Any] = field(default_factory=dict)
    cv: pd.DataFrame | None = None
    bootstrap: list[Any] = field(default_factory=list)

    def score(self, x: pd.DataFrame) -> np.ndarray:
        """Raw score (higher = more anomalous / more likely a violation)."""
        data = x[self.columns]
        if isinstance(self.model, IsolationForest):
            return -self.model.score_samples(_impute(data))
        if isinstance(self.model, ECOD):
            return np.asarray(self.model.decision_function(_impute(data).to_numpy()))
        return np.asarray(self.model.predict_proba(data)[:, 1])

    def probability(self, x: pd.DataFrame) -> np.ndarray:
        if self.calibrator is None:
            return self.score(x)
        return np.asarray(self.calibrator.predict_proba(x[self.columns])[:, 1])


def _impute(x: pd.DataFrame) -> pd.DataFrame:
    """Unsupervised detectors need complete inputs. A missing feature means 'not applicable to this document
    kind' (e.g. a VAT ratio on a supplier payment) and is set to 0."""
    return x.fillna(0.0)


def f2_threshold(y: np.ndarray, scores: np.ndarray, capacity: float) -> Threshold:
    """The score threshold with the highest F2 among those flagging at most `capacity` of entries."""
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_y = scores[order], y[order]
    tp = np.cumsum(sorted_y)
    k = np.arange(1, len(y) + 1)
    positives = max(int(y.sum()), 1)
    precision, recall = tp / k, tp / positives
    f2 = np.where(precision + recall > 0, 5 * precision * recall / (4 * precision + recall + 1e-12), 0.0)
    # Only cut between distinct scores, and within the review capacity.
    distinct = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    allowed = distinct & (k <= max(1, int(np.floor(capacity * len(y)))))
    if not allowed.any():
        allowed = distinct
    best = int(np.argmax(np.where(allowed, f2, -1)))
    return Threshold(
        float(sorted_scores[best]),
        float(f2[best]),
        float(k[best] / len(y)),
        float(recall[best]),
        float(precision[best]),
    )


def isolation_forest(train: Dataset, columns: list[str], params: dict[str, Any], seed: int, n_jobs: int) -> Trained:
    model = IsolationForest(
        n_estimators=int(params["n_estimators"]),
        max_samples=int(params["max_samples"]),
        max_features=float(params["max_features"]),
        random_state=seed,
        n_jobs=n_jobs,
    )
    model.fit(_impute(train.x[columns]))
    return Trained("isolation_forest", model, columns, params=dict(params))


def ecod(train: Dataset, columns: list[str], n_jobs: int) -> Trained:
    model = ECOD(n_jobs=1)
    model.fit(_impute(train.x[columns]).to_numpy())
    return Trained(
        "ecod",
        model,
        columns,
        params={"n_jobs": 1, "contamination": "default 0.1 (threshold chosen on validation)"},
    )


def _logistic(c: float, seed: int) -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=seed),
    )


def make_xgb(
    params: dict[str, Any], scale_pos_weight: float, seed: int, n_jobs: int, cfg: dict[str, Any]
) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        learning_rate=float(params["learning_rate"]),
        min_child_weight=float(params["min_child_weight"]),
        subsample=float(cfg["subsample"]),
        colsample_bytree=float(cfg["colsample_bytree"]),
        reg_lambda=float(cfg["reg_lambda"]),
        scale_pos_weight=scale_pos_weight,
        tree_method=cfg["tree_method"],
        random_state=seed,
        n_jobs=n_jobs,
        eval_metric="aucpr",
    )


def expanding_cv(
    train: Dataset, columns: list[str], folds: list[Fold], make: Any, grid: list[dict[str, Any]]
) -> pd.DataFrame:
    """Average precision of each grid point over expanding-window folds (train months 1..k, validate k+1)."""
    rows = []
    for params in grid:
        scores = []
        for fold in folds:
            fit = np.isin(train.fy_month, fold.train_fy_months)
            val = train.fy_month == fold.valid_fy_month
            if train.y[val].sum() == 0 or train.y[fit].sum() == 0:
                continue
            model = make(params, train.y[fit])
            model.fit(train.x.loc[fit, columns], train.y[fit])
            scores.append(average_precision_score(train.y[val], model.predict_proba(train.x.loc[val, columns])[:, 1]))
        rows.append(
            params
            | {
                "cv_average_precision": float(np.mean(scores)) if scores else float("nan"),
                "cv_sd": float(np.std(scores)) if scores else float("nan"),
                "folds": len(scores),
            }
        )
    return pd.DataFrame(rows)


def logistic(train: Dataset, columns: list[str], folds: list[Fold], c_grid: list[float], seed: int) -> Trained:
    cv = expanding_cv(train, columns, folds, lambda p, _y: _logistic(float(p["C"]), seed), [{"C": c} for c in c_grid])
    best = cv.sort_values(["cv_average_precision", "C"], ascending=[False, True], kind="stable").iloc[0]
    model = _logistic(float(best["C"]), seed).fit(train.x[columns], train.y)
    return Trained("logistic_regression", model, columns, params={"C": float(best["C"])}, cv=cv)


def xgboost(
    train: Dataset,
    columns: list[str],
    folds: list[Fold],
    cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
    name: str = "xgboost",
) -> Trained:
    grid = [dict(zip(cfg["grid"], values, strict=True)) for values in itertools.product(*cfg["grid"].values())]

    def make(params: dict[str, Any], y: np.ndarray) -> XGBClassifier:
        return make_xgb(params, float((y == 0).sum() / max(y.sum(), 1)), seed, n_jobs, cfg)

    cv = expanding_cv(train, columns, folds, make, grid)
    ranked = cv.sort_values(
        ["cv_average_precision", "n_estimators", "max_depth"], ascending=[False, True, True], kind="stable"
    )
    best = {k: ranked.iloc[0][k] for k in cfg["grid"]}
    model = make(best, train.y).fit(train.x[columns], train.y)
    return Trained(
        name,
        model,
        columns,
        params={k: (float(v) if k == "learning_rate" else int(v)) for k, v in best.items()}
        | {"scale_pos_weight": float((train.y == 0).sum() / max(train.y.sum(), 1))},
        cv=cv,
    )


def calibrate(trained: Trained, valid: Dataset, seed: int) -> pd.DataFrame:
    """Choose isotonic or sigmoid by 5-fold cross-validated Brier score on validation, then fit it on all of
    validation (FrozenEstimator: the model itself is not refitted)."""
    x, y = valid.x[trained.columns], valid.y
    rows = []
    for method in ("isotonic", "sigmoid"):
        briers = []
        for fit, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
            cal = CalibratedClassifierCV(FrozenEstimator(trained.model), method=method)
            cal.fit(x.iloc[fit], y[fit])
            briers.append(brier_score_loss(y[test], cal.predict_proba(x.iloc[test])[:, 1]))
        rows.append({"model": trained.name, "method": method, "cv_brier": float(np.mean(briers))})
    table = pd.DataFrame(rows)
    method = str(table.sort_values("cv_brier", kind="stable").iloc[0]["method"])
    trained.calibrator = CalibratedClassifierCV(FrozenEstimator(trained.model), method=method).fit(x, y)
    trained.calibration_method = method
    raw = brier_score_loss(y, trained.score(valid.x))
    table["uncalibrated_brier_on_validation"] = float(raw)
    return table


def bootstrap_retrains(
    trained: Trained, train: Dataset, valid: Dataset, cfg: dict[str, Any], seeds: list[int], n_jobs: int
) -> None:
    """Retrain XGBoost with the chosen parameters on stratified bootstrap samples of train; each retrain is
    calibrated on validation with the chosen method."""
    y = train.y
    for seed in seeds:
        rng = np.random.default_rng(seed)
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        model = make_xgb(trained.params, float(trained.params["scale_pos_weight"]), seed, n_jobs, cfg)
        model.fit(train.x.iloc[idx][trained.columns], y[idx])
        cal = CalibratedClassifierCV(FrozenEstimator(model), method=trained.calibration_method)
        cal.fit(valid.x[trained.columns], valid.y)
        trained.bootstrap.append(cal)


def probability_interval(trained: Trained, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if not trained.bootstrap:
        p = trained.probability(x)
        return p, p
    draws = np.vstack([b.predict_proba(x[trained.columns])[:, 1] for b in trained.bootstrap])
    return np.percentile(draws, 5, axis=0), np.percentile(draws, 95, axis=0)


def framework_threshold(y: np.ndarray, rules: np.ndarray, probability: np.ndarray, capacity: float) -> Threshold:
    """The L3 threshold for the framework decision rule (rules OR p >= tau): maximise the combined F2 with at
    most `capacity` of entries flagged; tau = 1.0 (L3 adds nothing) if no threshold fits the capacity."""
    rules = rules.astype(bool)
    n, positives = len(y), max(int(y.sum()), 1)
    base_tp, base_k = int(y[rules].sum()), int(rules.sum())
    rest = np.flatnonzero(~rules)
    order = rest[np.argsort(-probability[rest], kind="stable")]
    tp = base_tp + np.cumsum(y[order])
    k = base_k + np.arange(1, len(order) + 1)
    precision, recall = tp / k, tp / positives
    f2 = np.where(precision + recall > 0, 5 * precision * recall / (4 * precision + recall + 1e-12), 0.0)
    p_sorted = probability[order]
    distinct = np.r_[p_sorted[1:] != p_sorted[:-1], True]
    allowed = distinct & (k <= np.floor(capacity * n))
    base_precision = base_tp / max(base_k, 1)
    base_recall = base_tp / positives
    base_f2 = 5 * base_precision * base_recall / (4 * base_precision + base_recall + 1e-12) if base_k else 0.0
    if not allowed.any() or np.max(np.where(allowed, f2, -1)) <= base_f2:
        return Threshold(1.0, float(base_f2), base_k / n, float(base_recall), float(base_precision))
    best = int(np.argmax(np.where(allowed, f2, -1)))
    return Threshold(
        float(p_sorted[best]),
        float(f2[best]),
        float(k[best] / n),
        float(recall[best]),
        float(precision[best]),
    )
