from pathlib import Path

import pandas as pd

from ledgeraudit import baseline, clean
from ledgeraudit.report import eda
from tests.fixtures.builder import standard_ledger


def test_eda_runs_on_fixture_and_writes_outputs(tmp_path: Path) -> None:
    tagged = clean.tag_burst(standard_ledger(seed=2, burst=True))
    cleaned = clean.clean_tables(tagged)
    out = eda.EdaOutputs(tmp_path / "tables", tmp_path / "figures", None)
    metrics = eda.run_eda(cleaned, tagged, baseline.credit_exposure(tagged), out)
    assert (tmp_path / "figures" / "eda_benford.png").exists()
    assert (tmp_path / "figures" / "eda_benford.svg").exists()
    assert (tmp_path / "tables" / "eda_monthly_kpis.tex").exists()
    assert sum(metrics["document_kind_mix"].values()) == len(cleaned["journal_entries"])


def test_monthly_kpis_divide_by_clean_days() -> None:
    tables = clean.clean_tables(clean.tag_burst(standard_ledger(seed=0)))
    kpi = eda.monthly_kpis(tables)
    inv = tables["sales_invoices"]
    assert kpi["invoices"].sum() == len(inv)
    row = kpi.iloc[0]
    assert row["invoices_per_day"] == row["invoices"] / row["clean_days"]
    assert set(kpi["branch_code"]) <= {"HO", "PKR", "BTL"}
    assert isinstance(eda.document_mix(tables), pd.DataFrame)
