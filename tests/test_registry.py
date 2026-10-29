import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from ledgeraudit.config import load_config
from ledgeraudit.registry import (
    FINDING_COLUMNS,
    STATUS,
    VERIFICATION,
    concat_findings,
    load_registry,
    make_findings,
    registry_table,
)


@pytest.fixture(scope="module")
def rules():  # type: ignore[no-untyped-def]
    return load_registry()


def test_every_rule_names_its_source(rules) -> None:  # type: ignore[no-untyped-def]
    for rule in rules.values():
        for v in rule.versions:
            assert v.source_citation
            assert v.edition_or_effective_from
            assert v.verification in VERIFICATION
            if v.source_file and v.source_file.startswith("official/"):
                assert v.source_page, rule.rule_id


def test_cited_local_files_exist(rules) -> None:  # type: ignore[no-untyped-def]
    sources = load_config().sources_dir
    if not sources.exists():
        pytest.skip("sources directory not available")
    for rule in rules.values():
        for v in rule.versions:
            if v.source_file and v.source_file.startswith("official/"):
                assert (sources / v.source_file).exists(), v.source_file
            if v.source_file and v.source_file.startswith("../dataset/"):
                assert (sources / v.source_file).exists(), v.source_file


def test_status_of_secondary_and_interpretive_sources_is_kept(rules) -> None:  # type: ignore[no-untyped-def]
    assert rules["L1-VAT-07"].current.verification == "secondary"
    assert rules["L1-TDS-03"].current.verification == "interpretive"
    assert rules["L1-TDS-03"].severity == "low"
    assert not rules["L1-VAT-07"].testable_on_dataset
    assert not rules["L1-TDS-04"].testable_on_dataset
    assert not rules["L1-FA-01"].testable_on_dataset


def test_rent_tds_versions_resolve_by_date(rules) -> None:  # type: ignore[no-untyped-def]
    rule = rules["L1-TDS-01"]
    current, status = rule.resolve(dt.date(2027, 1, 15))
    assert current is not None and current.version == 2 and status == "applicable"
    assert current.parameters["rate_bp"] == 1000
    historic, status = rule.resolve(dt.date(2005, 1, 1))
    assert historic is not None and historic.version == 1
    assert historic.parameters["rate_bp"] == 1500 and historic.parameters["deposit_days"] == 15
    assert status == "unverified"  # the amendment date between the two wordings is not verified
    nothing, status = rule.resolve(dt.date(2001, 12, 31))
    assert nothing is None and status == "not_applicable"


def test_resolve_series_is_vectorised(rules) -> None:  # type: ignore[no-untyped-def]
    dates = pd.Series(pd.to_datetime(["2027-01-15", "2005-01-01", "2001-01-01"]))
    out = rules["L1-TDS-01"].resolve_series(dates)
    assert out["rule_version"].tolist() == [2, 1, 0]
    assert out["applicability"].tolist() == ["applicable", "unverified", "not_applicable"]


def test_current_rules_apply_to_the_data_period_only(rules) -> None:  # type: ignore[no-untyped-def]
    _, status = rules["L1-VAT-01"].resolve(dt.date(2026, 7, 16))
    assert status == "not_applicable"
    _, status = rules["L1-VAT-01"].resolve(dt.date(2026, 7, 17))
    assert status == "applicable"


def test_make_findings_fills_the_schema(rules) -> None:  # type: ignore[no-untyped-def]
    rows = pd.DataFrame(
        {
            "entity_id": ["INV-1"],
            "entry_id": ["e1"],
            "expected": ["51272"],
            "observed": ["51000"],
            "evidence": [{"taxable": 394400}],
            "amount_paisa": [445672],
            "business_date": [pd.Timestamp("2026-07-17")],
        }
    )
    out = make_findings(rules["L1-VAT-01"], rows)
    assert tuple(out.columns) == FINDING_COLUMNS
    row = out.iloc[0]
    assert row["status"] == STATUS
    assert row["amount_npr"] == "4456.72"
    assert "VAT Act 2052 s.7(1)" in row["explanation"] and "(source status: verified)" in row["explanation"]
    assert row["business_date"] == "2026-07-17"
    assert len(row["finding_id"]) == 16
    assert concat_findings([out, out.iloc[0:0]]).shape[0] == 1


def test_registry_table_lists_both_tds_versions(rules) -> None:  # type: ignore[no-untyped-def]
    table = registry_table(rules)
    tds = table[table["rule_id"] == "L1-TDS-01"]
    assert tds["version"].tolist() == [1, 2]
    assert Path("config/rules/layer1.yaml").exists()
