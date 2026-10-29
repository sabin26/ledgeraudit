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
    model_f = l3_findings(
        frame, p >= 0.5, p, p - 0.1, p + 0.05, values, list(x.columns), 0.5, np.array([123456, 1, 700])
    )
    assert model_f["entry_id"].tolist() == ["e1", "e3"]
    # Amounts come from the journal's integer paisa, never from the log-amount feature.
    assert model_f["amount_paisa"].tolist() == [123456, 700]
    assert model_f["amount_npr"].tolist() == ["1234.56", "7.00"]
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


def test_clean_false_positives_name_what_flagged_each_entry() -> None:
    from ledgeraudit.evaluate.detectors import EvalWorld
    from ledgeraudit.explain.main import _clean_false_positives
    from ledgeraudit.models.train import Threshold

    model, x = _toy_model()
    frame = x.head(6).copy()
    frame.index = pd.Index([f"e{i}" for i in range(6)])
    frame["document_kind"] = "SUPPLIER_PAYMENT_ALLOCATION"
    frame["flag_L1-DE-01"] = [1.0, 0, 0, 0, 0, 0]  # decision rule
    frame["flag_L1-TDS-03"] = [0, 1.0, 0, 1.0, 0, 0]  # interpretive: reported, never flags
    world = EvalWorld("clean", 0, frame, pd.DataFrame(), set(), 0)
    p = np.array([0.1, 0.9, 0.2, 0.05, 0.6, 0.0])
    world.scores["xgboost_integrated"] = p
    world.flags["framework"] = np.array([True, True, False, False, True, False])

    from ledgeraudit.models.bundle import ModelBundle
    from ledgeraudit.models.train import Trained

    t = Threshold(0.5, 0, 0, 0, 0)
    bundle = ModelBundle(
        {"xgboost_integrated": Trained("xgboost_integrated", model, list(x.columns))}, t, {}, list(x.columns)
    )
    table, feats = _clean_false_positives(world, bundle, list(x.columns), t.value, REG)
    rows = table.set_index("entry_id")
    assert list(rows.index) == ["e0", "e1", "e4"]
    assert rows.loc["e0", "flagged_by"] == "L1-DE-01"
    assert rows.loc["e1", "flagged_by"] == "Layer 3" and rows.loc["e1", "other_findings"] == "L1-TDS-03"
    assert rows.loc["e4", "other_findings"] == "none"
    # Drivers are counted over Layer 3 flags only, from positive contributions.
    assert (feats["times_in_top5_positive"] <= 2).all()
    assert (feats["share_of_layer3_flags"] <= 1).all()
