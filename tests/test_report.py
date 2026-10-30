"""The HTML violation report, Tableau extracts and the results-summary helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ledgeraudit.registry import FINDING_COLUMNS, STATUS, load_registry
from ledgeraudit.report import findings_report, summary, tableau
from ledgeraudit.report.findings_report import violation_report

REG = load_registry()


def _tables() -> dict[str, pd.DataFrame]:
    return {
        "journal_entries": pd.DataFrame(
            {
                "entry_id": ["e1", "e2"],
                "business_date_ad": pd.to_datetime(["2026-07-17", "2026-07-18"]),
                "branch_code": ["HO", "BTL"],
                "document_kind": ["INVOICE", "PURCHASE_BILL"],
                "voucher_seq": [1, 2],
            }
        ),
        "journal_lines": pd.DataFrame(
            {
                "entry_id": ["e1", "e1", "e2", "e2"],
                "line_no": [1, 2, 1, 2],
                "account_code": ["1000", "4000", "5000", "2000"],
                "debit": [11300, 0, 5000, 0],
                "credit": [0, 11300, 0, 5000],
            }
        ),
        "accounts": pd.DataFrame({"account_code": ["1000", "2000", "4000", "5000"], "account_name": list("ABCD")}),
    }


def _finding(rule: str, severity: str, entry: str, observed: str) -> dict[str, object]:
    row: dict[str, object] = dict.fromkeys(FINDING_COLUMNS, "")
    row.update(
        {
            "finding_id": f"{rule}-{entry}",
            "rule_id": rule,
            "severity": severity,
            "verification": "verified",
            "entry_id": entry,
            "business_date": "2026-07-17",
            "observed": observed,
            "source_citation": "VAT Act 2052 s.7",
            "status": STATUS,
            "in_clean_population": True,
        }
    )
    return row


def test_violation_report_groups_by_severity_links_entries_and_escapes() -> None:
    findings = pd.DataFrame(
        [
            _finding("L1-VAT-01", "high", "e1", "VAT <13 %>"),
            _finding("L2-MAT-01", "info", "", "population-level"),
        ]
    )
    html = violation_report(findings, _tables(), REG)
    assert html.index("Severity: high") < html.index("Severity: info")
    assert "href='#e-e1'" in html and "id='e-e1'" in html
    assert "id='e-e2'" not in html  # only entries a finding points to
    assert "VAT &lt;13 %&gt;" in html and "<13 %>" not in html
    assert "113.00" in html  # journal lines in NPR from paisa
    assert "requires professional review" in html


def test_tableau_sampling_and_type_extracts_are_tidy() -> None:
    detail = pd.DataFrame(
        {
            "design": ["attribute"] * 2,
            "replicate": [1, 1],
            "framework_at_operating_point": [1.0, 0.0],
            "sampling_at_operating_point": [0.1, 0.0],
            "framework_recall_at_k": [1.0, 1.0],
            "sampling_at_k": [0.0, 0.2],
        }
    )
    out = tableau.sampling_extract(detail)
    assert len(out) == 4
    fw_op = out[(out["method"] == "framework") & (out["effort"] == "framework operating point")]
    assert fw_op["recall"].iloc[0] == 0.5
    types = pd.DataFrame(
        {
            "violation_type": ["V01"],
            "target_layer": ["L1"],
            "instances": [8],
            "L1": [1.0],
            "framework": [1.0],
            "framework_ci_low": [1.0],
            "framework_ci_high": [1.0],
        }
    )
    melted = tableau.recall_by_type(types)
    assert set(melted["detector"]) == {"L1", "framework"}


def _run(root: Path, run_id: str, steps: tuple[str, ...], commit: str, dirty: bool) -> None:
    (root / "runs" / run_id / "metrics").mkdir(parents=True)
    for step in steps:
        (root / "runs" / run_id / "metrics" / f"{step}.json").write_text("{}")
    (root / "runs" / run_id / "metrics" / "runtime.json").write_text(json.dumps({"seconds": {"inject": 5.0}}))
    (root / "runs" / run_id / "run.json").write_text(json.dumps({"git": {"short_hash": commit, "dirty": dirty}}))


def test_summary_helpers(tmp_path: Path) -> None:
    _run(tmp_path, "20260101T000000Z_a", ("evaluate",), "a", False)
    _run(tmp_path, "20260102T000000Z_b", ("evaluate",), "b", False)
    assert summary.latest_run(tmp_path, "evaluate") == "20260102T000000Z_b"
    assert summary.latest_run(tmp_path, "explain") == "not run"
    timings = summary.step_timings(tmp_path, {"train": 2.0})
    assert timings == {"inject": 5.0, "train": 2.0}
    table = summary._md(pd.DataFrame({"a": [889.0, 0.1234, float("nan")]}))
    assert "| 889 |" in table and "| 0.123 |" in table and "| n/a |" in table


def test_run_provenance_refuses_mixed_code_versions(tmp_path: Path) -> None:
    _run(tmp_path, "20260101T000000Z_a", ("inject",), "a", False)
    _run(tmp_path, "20260102T000000Z_a", ("evaluate",), "a", False)
    _run(tmp_path, "20260103T000000Z_b", ("explain",), "b", False)
    same = {"inject": "20260101T000000Z_a", "evaluate": "20260102T000000Z_a", "explain": "not run"}
    table = summary.run_provenance(tmp_path, same)
    assert table["commit"].tolist() == ["a", "a", "n/a"]
    assert table["uncommitted_changes"].tolist() == [False, False, "n/a"]
    with pytest.raises(summary.MixedRunsError, match="different commits"):
        summary.run_provenance(tmp_path, {**same, "explain": "20260103T000000Z_b"})
    _run(tmp_path, "20260104T000000Z_a", ("explain",), "a", True)
    with pytest.raises(summary.MixedRunsError, match="uncommitted"):
        summary.run_provenance(tmp_path, {**same, "explain": "20260104T000000Z_a"})
    # One invocation with uncommitted changes is consistent with itself.
    assert len(summary.run_provenance(tmp_path, {"explain": "20260104T000000Z_a"})) == 1


def test_collect_dates_layer3_findings_and_orders_by_severity(tmp_path: Path) -> None:
    l1 = pd.DataFrame([_finding("L1-VAT-01", "high", "e2", "x") | {"bs_period": "2083-05", "layer": 1}])
    l2 = pd.DataFrame([_finding("L2-MAT-01", "info", "", "y") | {"bs_period": "2083-05", "layer": 2}])
    l3 = pd.DataFrame([_finding("L3-XGB-01", "medium", "e1", "z") | {"business_date": "", "layer": 3}])
    l1.to_parquet(tmp_path / "layer1_natural.parquet")
    l2.to_parquet(tmp_path / "layer2_natural.parquet")
    l3.to_parquet(tmp_path / "clean_test_layer3.parquet")
    journal = _tables()["journal_entries"].assign(bs_year=2084, bs_month=[1, 2])
    out = findings_report.collect(tmp_path, journal)
    assert out["severity"].tolist() == ["high", "medium", "info"]
    layer3 = out[out["rule_id"] == "L3-XGB-01"].iloc[0]
    assert layer3["bs_period"] == "2084-01" and layer3["business_date"] == "2026-07-17"


def test_entry_scores_take_amounts_from_the_journal() -> None:
    import numpy as np

    from ledgeraudit.evaluate.detectors import EvalWorld

    frame = pd.DataFrame(
        {
            "label": [1, 0],
            "branch_code": ["HO", "BTL"],
            "document_kind": ["INVOICE", "PURCHASE_BILL"],
            "violation_types": ["V24", ""],
            "log_amount": [0.0, 0.0],  # deliberately inconsistent: never used for money
        },
        index=pd.Index(["e1", "new-entry"], name="entry_id"),
    )
    world = EvalWorld("test-r01", 1, frame, pd.DataFrame(), set(), 0, amount_paisa=np.array([11300, 5]))
    world.scores["xgboost_integrated"] = np.array([0.9, 0.1])
    world.flags.update({"L1+L2": np.array([False, False]), "framework": np.array([True, False])})
    out = tableau.entry_scores([world], _tables()["journal_entries"].assign(bs_month=[1, 2]))
    assert out["amount_npr"].tolist() == [113.0, 0.05]
    assert out["recorded_entry"].tolist() == [True, False]
    assert out["injected"].tolist() == [True, False]
    world.amount_paisa = None
    with pytest.raises(ValueError, match="journal amounts"):
        tableau.entry_scores([world], _tables()["journal_entries"].assign(bs_month=[1, 2]))
