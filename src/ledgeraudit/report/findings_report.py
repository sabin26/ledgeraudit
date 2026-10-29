"""The framework's findings on the recorded export (Layers 1-2 on the full ledger, Layer 3 on the uninjected test
split) as one table, and a static HTML report grouped by severity and rule with links back to the entries."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

from ledgeraudit.explain.outputs import INTENDED_USE, PROVENANCE
from ledgeraudit.money import format_npr
from ledgeraudit.registry import Rule

SEVERITY_ORDER = ("critical", "high", "medium", "low", "info")
LAYER3_RULE = "L3-XGB-01"


def collect(findings_dir: Path, journal: pd.DataFrame) -> pd.DataFrame:
    parts = [
        pd.read_parquet(findings_dir / "layer1_natural.parquet"),
        pd.read_parquet(findings_dir / "layer2_natural.parquet"),
        pd.read_parquet(findings_dir / "clean_test_layer3.parquet"),
    ]
    out = pd.concat(parts, ignore_index=True)
    # Layer 3 findings carry the entry only: take its date and BS period from the journal.
    je = journal.set_index("entry_id")
    period = je["bs_year"].astype(str) + "-" + je["bs_month"].astype(int).map("{:02d}".format)
    missing = out["bs_period"].astype(str).eq("") & out["entry_id"].isin(je.index)
    out.loc[missing, "bs_period"] = out.loc[missing, "entry_id"].map(period)
    out.loc[missing, "business_date"] = out.loc[missing, "entry_id"].map(je["business_date_ad"].dt.strftime("%Y-%m-%d"))
    order = {s: i for i, s in enumerate(SEVERITY_ORDER)}
    out = out.assign(_sev=out["severity"].map(order)).sort_values(
        ["_sev", "rule_id", "business_date", "finding_id"], kind="stable"
    )
    return out.drop(columns="_sev").reset_index(drop=True)


def _rule_header(rule_id: str, group: pd.DataFrame, registry: dict[str, Rule]) -> str:
    rule = registry.get(rule_id)
    title = rule.current.title if rule else "Layer 3 model (XGBoost with Layer 1/2 flags)"
    first = group.iloc[0]
    page = f", p. {escape(str(first['source_page']))}" if str(first["source_page"]) else ""
    clean = int(group["in_clean_population"].astype(bool).sum())
    return (
        f"<summary><span class='rid'>{escape(rule_id)}</span> {escape(title)} "
        f"<span class='count'>{len(group):,} findings ({clean:,} in the clean population)</span></summary>"
        f"<p class='src'>Source: {escape(str(first['source_citation']))}{page}. "
        f"Status: <span class='status {escape(str(first['verification']))}'>{escape(str(first['verification']))}"
        f"</span>.</p>"
    )


def _finding_rows(group: pd.DataFrame, entries: set[str]) -> str:
    rows = []
    for f in group.itertuples(index=False):
        entry = str(f.entry_id)
        link = f"<a href='#e-{escape(entry)}'>{escape(entry[:13])}</a>" if entry in entries else ""
        rows.append(
            f"<tr><td>{escape(str(f.business_date))}</td><td>{escape(str(f.branch_code))}</td>"
            f"<td>{escape(str(f.document_ref))}</td><td class='num'>{escape(str(f.amount_npr))}</td>"
            f"<td>{escape(str(f.observed))}</td><td>{escape(str(f.expected))}</td><td>{link}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Date</th><th>Branch</th><th>Document</th><th>Amount NPR</th><th>Observed</th>"
        "<th>Expected</th><th>Entry</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def _entry_appendix(entry_ids: list[str], tables: dict[str, pd.DataFrame]) -> str:
    je = tables["journal_entries"].set_index("entry_id")
    names = tables["accounts"].set_index("account_code")["account_name"]
    lines = tables["journal_lines"]
    lines = lines[lines["entry_id"].isin(entry_ids)].sort_values(["entry_id", "line_no"], kind="stable")
    by_entry: dict[str, list[dict[Any, Any]]] = {}
    for line in lines[["entry_id", "account_code", "debit", "credit"]].to_dict("records"):
        by_entry.setdefault(str(line["entry_id"]), []).append(line)
    heads: dict[Any, dict[Any, Any]] = je.loc[entry_ids].to_dict("index")
    blocks = []
    for entry in entry_ids:
        head = heads[entry]
        body = "".join(
            f"<tr><td>{escape(str(r['account_code']))}</td><td>{escape(str(names.get(r['account_code'], '')))}</td>"
            f"<td class='num'>{format_npr(int(r['debit'])) if r['debit'] else ''}</td>"
            f"<td class='num'>{format_npr(int(r['credit'])) if r['credit'] else ''}</td></tr>"
            for r in by_entry[entry]
        )
        blocks.append(
            f"<div class='entry' id='e-{escape(entry)}'><h4>{escape(entry)}</h4>"
            f"<p>{escape(str(head['business_date_ad'])[:10])} · {escape(str(head['branch_code']))} · "
            f"{escape(str(head['document_kind']))} · voucher {int(head['voucher_seq'])}</p>"
            f"<table><thead><tr><th>Account</th><th>Name</th><th>Debit</th><th>Credit</th></tr></thead>"
            f"<tbody>{body}</tbody></table></div>"
        )
    return "".join(blocks)


CSS = """
:root { --bg:#fbfbfa; --ink:#1f1f1c; --muted:#5f5e58; --rule:#dddcd5; --accent:#2a6fbe; --warn:#a15c00; }
@media (prefers-color-scheme: dark) { :root { --bg:#1b1b19; --ink:#ecebe6; --muted:#a8a69d; --rule:#3a3935;
  --accent:#7fb0ea; --warn:#e3a95a; } }
body { background:var(--bg); color:var(--ink); font:14px/1.5 -apple-system, "Segoe UI", Helvetica, Arial,
  sans-serif; margin:0 auto; max-width:1180px; padding:24px 16px 64px; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:18px; margin:32px 0 8px; border-bottom:1px solid var(--rule); }
h4 { margin:0; font:600 12px ui-monospace, Menlo, monospace; }
.note { color:var(--muted); max-width:860px; } .notice { border-left:3px solid var(--warn); padding:4px 12px; }
summary { cursor:pointer; padding:6px 0; } .rid { font:600 13px ui-monospace, Menlo, monospace; }
.count, .src { color:var(--muted); } .src { margin:0 0 8px; font-size:13px; }
.status { font-weight:600; } .status.interpretive, .status.secondary, .status.unverified { color:var(--warn); }
table { border-collapse:collapse; width:100%; font-size:12.5px; margin:4px 0 16px; }
th, td { border-bottom:1px solid var(--rule); padding:3px 6px; text-align:left; vertical-align:top; }
th { color:var(--muted); font-weight:600; } td.num { text-align:right; font-variant-numeric:tabular-nums; }
a { color:var(--accent); } .entry { margin:12px 0; padding-top:4px; } .scroll { overflow-x:auto; }
"""


def violation_report(findings: pd.DataFrame, tables: dict[str, pd.DataFrame], registry: dict[str, Rule]) -> str:
    known = set(tables["journal_entries"]["entry_id"])
    entries = sorted({e for e in findings["entry_id"] if e in known})
    summary = (
        findings.groupby(["severity", "rule_id", "verification"], sort=False)
        .agg(findings=("finding_id", "size"), clean=("in_clean_population", "sum"))
        .reset_index()
    )
    summary_rows = "".join(
        f"<tr><td>{escape(str(r['severity']))}</td>"
        f"<td><a href='#r-{escape(str(r['rule_id']))}'>{escape(str(r['rule_id']))}</a></td>"
        f"<td>{escape(str(r['verification']))}</td><td class='num'>{int(r['findings']):,}</td>"
        f"<td class='num'>{int(r['clean']):,}</td></tr>"
        for r in summary.to_dict("records")
    )
    sections = []
    for severity in SEVERITY_ORDER:
        part = findings[findings["severity"] == severity]
        if part.empty:
            continue
        groups = []
        for rule_id, group in part.groupby("rule_id", sort=False):
            groups.append(
                f"<details id='r-{escape(str(rule_id))}'>{_rule_header(str(rule_id), group, registry)}"
                f"<div class='scroll'>{_finding_rows(group, set(entries))}</div></details>"
            )
        sections.append(f"<h2>Severity: {escape(severity)}</h2>" + "".join(groups))
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Ledger verification findings</title><style>{CSS}</style></head><body>"
        "<h1>Ledger verification findings</h1>"
        "<p class='note'>Layers 1 and 2 on the full recorded export; Layer 3 on the uninjected test split (BS months "
        "1-3). Interpretive and secondary rules, control exceptions and population analytics are reported but do "
        "not flag an entry on their own.</p>"
        f"<p class='note notice'>{escape(PROVENANCE)} {escape(INTENDED_USE)} Every finding requires professional "
        "review.</p>"
        "<h2>Summary</h2><div class='scroll'><table><thead><tr><th>Severity</th><th>Rule</th><th>Status</th>"
        f"<th>Findings</th><th>In clean population</th></tr></thead><tbody>{summary_rows}</tbody></table></div>"
        + "".join(sections)
        + "<h2>Entries referenced</h2><p class='note'>Journal lines of every entry a finding points to.</p>"
        + _entry_appendix(entries, tables)
        + "</body></html>\n"
    )
