"""Distinguishability test: can a classifier that sees only artefact columns tell injected entries from real
ones? Artefacts are what an injection mechanism could leave behind: identifier format (UUID version and
variant, millisecond prefix against the neighbouring vouchers), voucher_seq gaps, timestamp precision, time to
the neighbouring vouchers, and description vocabulary.

Injections target some document kinds more than others (e.g. purchase bills), which is selection, not an
artefact. The test therefore compares a classifier on document kind alone with one on document kind plus the
artefacts: the artefacts should add nothing (paired bootstrap CI of the AUC difference includes 0). The
artefacts-only AUC is reported as well.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ARTEFACTS = (
    "uuid_version",
    "uuid_variant",
    "uuid_ms_gap_prev",
    "uuid_ms_gap_next",
    "voucher_gap_prev",
    "voucher_gap_next",
    "micro_trailing_zeros",
    "seconds_since_prev",
    "seconds_since_next",
    "share_described_in_vocab",
)


def _uuid_ms(values: pd.Series) -> np.ndarray:
    return np.array([int(v.replace("-", "")[:12], 16) for v in values], dtype="float64")


def artefact_features(world: dict[str, pd.DataFrame], entries: set[str], vocabulary: set[str]) -> pd.DataFrame:
    je = world["journal_entries"].sort_values("voucher_seq", kind="stable").reset_index(drop=True)
    ms = _uuid_ms(je["entry_id"])
    stamps = je["entered_at_utc"]
    lines = world["journal_lines"]
    in_vocab = lines["description"].isin(vocabulary).groupby(lines["entry_id"]).mean()
    frame = pd.DataFrame(
        {
            "entry_id": je["entry_id"],
            "document_kind": je["document_kind"],
            "uuid_version": je["entry_id"].str[14].map(lambda c: int(c, 16)).astype("float64"),
            "uuid_variant": je["entry_id"].str[19].map(lambda c: int(c, 16) >> 2).astype("float64"),
            "uuid_ms_gap_prev": np.concatenate([[0.0], np.diff(ms)]),
            "uuid_ms_gap_next": np.concatenate([np.diff(ms), [0.0]]),
            "voucher_gap_prev": je["voucher_seq"].diff().fillna(1).to_numpy(),
            "voucher_gap_next": (-je["voucher_seq"].diff(-1)).fillna(1).to_numpy(),
            "micro_trailing_zeros": stamps.dt.microsecond.map(
                lambda m: len(str(m)) - len(str(m).rstrip("0")) if m else 6
            ),
            "seconds_since_prev": stamps.diff().dt.total_seconds().fillna(0).to_numpy(),
            "seconds_since_next": (-stamps.diff(-1).dt.total_seconds()).fillna(0).to_numpy(),
            "share_described_in_vocab": je["entry_id"].map(in_vocab).fillna(0).to_numpy(),
        }
    )
    return frame[frame["entry_id"].isin(entries)].reset_index(drop=True)


def _cv_scores(x: np.ndarray, y: np.ndarray, seed: int, folds: int) -> np.ndarray:
    scores = np.zeros(len(y))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, test in cv.split(x, y):
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
        model.fit(x[train], y[train])
        scores[test] = model.predict_proba(x[test])[:, 1]
    return scores


def distinguishability(
    features: pd.DataFrame, positives: set[str], seed: int, folds: int = 5, resamples: int = 2000
) -> dict[str, float]:
    y = features["entry_id"].isin(positives).to_numpy().astype(int)
    if y.sum() < folds or (len(y) - y.sum()) < folds:
        return {"positives": float(y.sum())}
    kinds = pd.get_dummies(features["document_kind"]).to_numpy(dtype="float64")
    artefacts = features[list(ARTEFACTS)].to_numpy(dtype="float64")
    s_kind = _cv_scores(kinds, y, seed, folds)
    s_full = _cv_scores(np.hstack([kinds, artefacts]), y, seed, folds)
    s_art = _cv_scores(artefacts, y, seed, folds)
    rng = np.random.default_rng(seed)
    deltas, arts = [], []
    for _ in range(resamples):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        deltas.append(roc_auc_score(y[idx], s_full[idx]) - roc_auc_score(y[idx], s_kind[idx]))
        arts.append(roc_auc_score(y[idx], s_art[idx]))
    d_low, d_high = np.percentile(deltas, [2.5, 97.5])
    a_low, a_high = np.percentile(arts, [2.5, 97.5])
    full, kind = roc_auc_score(y, s_full), roc_auc_score(y, s_kind)
    return {
        "auc_kind_only": float(kind),
        "auc_kind_plus_artefacts": float(full),
        "delta_auc": float(full - kind),
        "delta_ci_low": float(d_low),
        "delta_ci_high": float(d_high),
        "auc_artefacts_only": float(roc_auc_score(y, s_art)),
        "artefacts_ci_low": float(a_low),
        "artefacts_ci_high": float(a_high),
        "positives": float(y.sum()),
        "negatives": float(len(y) - y.sum()),
    }
