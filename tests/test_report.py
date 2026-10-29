"""The HTML violation report, Tableau extracts and the results-summary helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ledgeraudit.registry import FINDING_COLUMNS, STATUS, load_registry
from ledgeraudit.report import summary, tableau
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


def test_summary_helpers(tmp_path: Path) -> None:
    for run, step in (("20260101T000000Z_a", "evaluate"), ("20260102T000000Z_b", "evaluate")):
        (tmp_path / "runs" / run / "metrics").mkdir(parents=True)
        (tmp_path / "runs" / run / "metrics" / f"{step}.json").write_text("{}")
        (tmp_path / "runs" / run / "metrics" / "runtime.json").write_text(json.dumps({"seconds": {"inject": 5.0}}))
    assert summary.latest_run(tmp_path, "evaluate") == "20260102T000000Z_b"
    assert summary.latest_run(tmp_path, "explain") == "not run"
    timings = summary.step_timings(tmp_path, {"train": 2.0})
    assert timings == {"inject": 5.0, "train": 2.0}
    table = summary._md(pd.DataFrame({"a": [889.0, 0.1234, float("nan")]}))
    assert "| 889 |" in table and "| 0.123 |" in table and "| n/a |" in table
