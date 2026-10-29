"""SHAP contributions, stability and fidelity, readable names, and the transparent vs opaque rubric."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from ledgeraudit.explain import shap_analysis as sa
from ledgeraudit.explain.outputs import l3_findings, opaque, rubric, transparent
from ledgeraudit.registry import FINDING_COLUMNS, STATUS, load_registry

REG = load_registry()


def _toy_model(seed: int = 0) -> tuple[xgb.XGBClassifier, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(400, 5)), columns=["log_amount", "b", "c", "d", "e"])
    y = ((x["log_amount"] + 0.3 * x["b"]) > 0.8).astype(int)
    model = xgb.XGBClassifier(n_estimators=40, max_depth=3, tree_method="hist", n_jobs=1, random_state=seed)
    model.fit(x, y)
    return model, x


def test_native_contributions_are_additive_and_match_shap() -> None:
    model, x = _toy_model()
    values, base = sa.contributions(model, x)
    margin = model.get_booster().predict(xgb.DMatrix(x, feature_names=list(x.columns)), output_margin=True)
    assert np.allclose(values.sum(axis=1) + base, margin, atol=1e-4)
    assert sa.check_against_shap(model, x.head(50)) < 1e-3
    assert sa.global_importance(values, list(x.columns)).index[0] == "log_amount"


def test_stability_is_perfect_for_identical_models_and_fidelity_beats_random() -> None:
    model, x = _toy_model()
    stats, taus = sa.stability(model, [model, model], x, np.arange(20), top_global=5, top_local=3)
    assert stats["kendall_tau_mean"] == 1.0 and stats["local_sign_agreement"] == 1.0
    assert taus.shape == (3, 3)
    p = model.predict_proba(x)[:, 1]
    rows = x.iloc[np.flatnonzero(p > 0.5)]
    fid = sa.fidelity(model, rows, x.median(), [1, 2], repeats=10, seed=1)
    assert (fid["mean_drop_top_k"] > fid["mean_drop_random_k"]).all()


def test_readable_names() -> None:
    assert sa.readable("flag_L1-VAT-01") == "Layer 1/2 finding L1-VAT-01"
    assert sa.readable("customer_count_30") == "customer count in previous 30 days"


def _rule_finding(entry: str, source_file: str) -> dict[str, object]:
    row: dict[str, object] = dict.fromkeys(FINDING_COLUMNS, "")
    row.update(
        {
            "rule_id": "L1-VAT-01",
            "entry_id": entry,
            "verification": "verified",
            "explanation": "VAT on the invoice is not 13 % of the taxable amount.",
            "source_citation": "VAT Act 2052 s.7",
            "source_file": source_file,
            "source_page": "4",
            "status": STATUS,
        }
    )
    return row


def test_transparent_outputs_are_traceable_and_opaque_ones_are_not(tmp_path: Path) -> None:
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "vat_act.pdf").write_bytes(b"%PDF")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "model_card.md").write_text("card")
    model, x = _toy_model()
    frame = x.head(3).assign(branch_code="BR1")
    frame.index = pd.Index(["e1", "e2", "e3"])
    values, _ = sa.contributions(model, x.head(3))
    p = np.array([0.9, 0.2, 0.7])
    model_f = l3_findings(frame, p >= 0.5, p, p - 0.1, p + 0.05, values, list(x.columns), 0.5)
    assert model_f["entry_id"].tolist() == ["e1", "e3"]
    assert model_f["probability_interval"].tolist() == ["0.800-0.950", "0.600-0.750"]
    rules_f = pd.DataFrame([_rule_finding("e2", "vat_act.pdf"), _rule_finding("e9", "vat_act.pdf")])
    flagged = {"e1", "e2", "e3"}
    t_out = transparent(rules_f, model_f, flagged)
    assert set(t_out["entry_id"]) == flagged  # e9 is not flagged
    o_out = opaque(pd.Index(sorted(flagged)), np.array([0.9, 0.2, 0.7]))
    stab = {"kendall_tau_mean": 1.0, "local_sign_agreement": 1.0}
    fid = pd.DataFrame({"k": [3], "mean_drop_top_k": [1.0], "mean_drop_random_k": [0.1]})
    scores = rubric(
        t_out, o_out, flagged, REG, sources, tmp_path, flagged, np.array([1, 0, 1]), p, p, stab, fid
    ).set_index("criterion")
    traceability = scores.filter(like="Traceability", axis=0).iloc[0]
    assert float(traceability["transparent"]) == 1.0 and float(traceability["opaque"]) == 0.0
    unsupported = scores.filter(like="adverse", axis=0).iloc[0]
    assert unsupported["transparent"] == "0" and unsupported["opaque"] == "3"
    # A missing source file makes the output untraceable.
    (sources / "vat_act.pdf").unlink()
    scores = rubric(
        t_out, o_out, flagged, REG, sources, tmp_path, flagged, np.array([1, 0, 1]), p, p, stab, fid
    ).set_index("criterion")
    assert float(scores.filter(like="Traceability", axis=0).iloc[0]["transparent"]) < 1.0
