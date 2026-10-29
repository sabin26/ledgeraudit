"""Rule registry (config/rules/*.yaml), effective-date logic and the finding schema shared by all layers.

A rule has one or more versions, each with its own source, parameters and effective period. A record dated
outside every version's period is `not_applicable` (never a pass). When the boundary between two versions is
not verified, a date before the later version's verified start resolves to the earlier version with status
`unverified`, and its findings are excluded from compliance claims.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ledgeraudit.config import PROJECT_ROOT
from ledgeraudit.money import npr_series

VERIFICATION = ("verified", "secondary", "interpretive", "unverified")
SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
STATUS = "requires professional review"
RULES_DIR = PROJECT_ROOT / "config" / "rules"


@dataclass(frozen=True)
class RuleVersion:
    version: int
    title: str
    description: str
    source_citation: str
    source_file: str | None
    source_page: str | None
    edition_or_effective_from: str
    effective_from: dt.date | None
    effective_until: dt.date | None
    effective_from_verified: bool
    verification: str
    verification_note: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class Rule:
    rule_id: str
    layer: int
    standard: str
    basis: str
    severity: str
    entity: str
    category: str
    testable_on_dataset: bool
    testable_reason: str
    versions: tuple[RuleVersion, ...] = field(default_factory=tuple)

    @property
    def current(self) -> RuleVersion:
        return self.versions[-1]

    @property
    def title(self) -> str:
        return self.current.title

    def params(self) -> dict[str, Any]:
        return self.current.parameters

    def resolve(self, when: dt.date) -> tuple[RuleVersion | None, str]:
        """The version in force on `when` and its status: applicable, unverified or not_applicable."""
        chosen: RuleVersion | None = None
        index = -1
        for i, version in enumerate(self.versions):
            starts = version.effective_from is None or version.effective_from <= when
            ends = version.effective_until is None or when <= version.effective_until
            if starts and ends:
                chosen, index = version, i
        if chosen is None:
            return None, "not_applicable"
        if index + 1 < len(self.versions) and not self.versions[index + 1].effective_from_verified:
            return chosen, "unverified"
        return chosen, "applicable"

    def resolve_series(self, dates: pd.Series) -> pd.DataFrame:
        """Vectorised `resolve` over a date column: version number (0 if none) and status."""
        days = pd.to_datetime(dates).dt.date
        numbers: dict[dt.date, int] = {}
        statuses: dict[dt.date, str] = {}
        for day in days.dropna().unique():
            version_found, state = self.resolve(day)
            numbers[day] = version_found.version if version_found is not None else 0
            statuses[day] = state
        version = days.map(lambda d: numbers.get(d, 0))
        status = days.map(lambda d: statuses.get(d, "not_applicable"))
        return pd.DataFrame({"rule_version": version.astype("int64"), "applicability": status.astype("str")})


def _date(value: object) -> dt.date | None:
    if value is None:
        return None
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value))


def load_registry(directory: Path = RULES_DIR) -> dict[str, Rule]:
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("layer*.yaml")):
        with open(path, encoding="utf-8") as handle:
            records.extend(yaml.safe_load(handle)["rules"])
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["rule_id"], []).append(record)
    rules: dict[str, Rule] = {}
    for rule_id, items in grouped.items():
        items.sort(key=lambda r: int(r["version"]))
        last = items[-1]
        versions = []
        for r in items:
            if r["verification"] not in VERIFICATION:
                raise ValueError(f"{rule_id} v{r['version']}: unknown verification {r['verification']}")
            versions.append(
                RuleVersion(
                    version=int(r["version"]),
                    title=r["title"],
                    description=r["description"],
                    source_citation=r["source_citation"],
                    source_file=r.get("source_file"),
                    source_page=str(r["source_page"]) if r.get("source_page") is not None else None,
                    edition_or_effective_from=r["edition_or_effective_from"],
                    effective_from=_date(r.get("effective_from")),
                    effective_until=_date(r.get("effective_until")),
                    effective_from_verified=bool(r.get("effective_from_verified", True)),
                    verification=r["verification"],
                    verification_note=r.get("verification_note", ""),
                    parameters=dict(r.get("parameters") or {}),
                )
            )
        if last["severity"] not in SEVERITY_ORDER:
            raise ValueError(f"{rule_id}: unknown severity {last['severity']}")
        rules[rule_id] = Rule(
            rule_id=rule_id,
            layer=int(last["layer"]),
            standard=last["standard"],
            basis=last.get("basis", ""),
            severity=last["severity"],
            entity=last["entity"],
            category=last.get("category", "rule"),
            testable_on_dataset=bool(last["testable_on_dataset"]["value"]),
            testable_reason=last["testable_on_dataset"]["reason"],
            versions=tuple(versions),
        )
    return rules


def registry_table(rules: dict[str, Rule]) -> pd.DataFrame:
    rows = []
    for rule in rules.values():
        for v in rule.versions:
            rows.append(
                {
                    "rule_id": rule.rule_id,
                    "version": v.version,
                    "layer": rule.layer,
                    "title": v.title,
                    "standard": rule.standard,
                    "basis": rule.basis,
                    "category": rule.category,
                    "severity": rule.severity,
                    "verification": v.verification,
                    "source_citation": v.source_citation,
                    "source_file": v.source_file or "",
                    "source_page": v.source_page or "",
                    "effective_from": v.effective_from.isoformat() if v.effective_from else "",
                    "effective_until": v.effective_until.isoformat() if v.effective_until else "",
                    "testable_on_dataset": rule.testable_on_dataset if v is rule.current else False,
                    "testable_reason": rule.testable_reason if v is rule.current else "superseded version",
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- findings

FINDING_COLUMNS: tuple[str, ...] = (
    "finding_id",
    "layer",
    "rule_id",
    "rule_version",
    "verification",
    "severity",
    "category",
    "entity_type",
    "entity_id",
    "entry_id",
    "document_ref",
    "branch_code",
    "business_date",
    "bs_period",
    "amount_paisa",
    "amount_npr",
    "expected",
    "observed",
    "evidence",
    "probability",
    "probability_interval",
    "shap_top",
    "explanation",
    "source_citation",
    "source_file",
    "source_page",
    "status",
)


@dataclass(frozen=True)
class Finding:
    """One output record; every layer emits rows with exactly these fields (see FINDING_COLUMNS)."""

    finding_id: str
    layer: int
    rule_id: str
    rule_version: int
    verification: str
    severity: str
    category: str
    entity_type: str
    entity_id: str
    entry_id: str
    document_ref: str
    branch_code: str
    business_date: str
    bs_period: str
    amount_paisa: int
    amount_npr: str
    expected: str
    observed: str
    evidence: str
    probability: float | None
    probability_interval: str
    shap_top: str
    explanation: str
    source_citation: str
    source_file: str
    source_page: str
    status: str = STATUS


def _finding_id(parts: pd.DataFrame) -> pd.Series:
    joined = parts.astype("str").fillna("").agg("|".join, axis=1)
    return joined.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]).astype("str")


def make_findings(rule: Rule, rows: pd.DataFrame, *, version: RuleVersion | None = None) -> pd.DataFrame:
    """Turn a rule's violation rows into findings.

    `rows` needs entity_id, expected, observed and evidence (dict or JSON) and may carry entry_id,
    document_ref, branch_code, business_date, bs_period and amount_paisa. Explanations are templated
    from these facts only.
    """
    if rows.empty:
        return empty_findings()
    v = version or rule.current
    out = pd.DataFrame(index=rows.index)
    out["layer"] = rule.layer
    out["rule_id"] = rule.rule_id
    out["rule_version"] = rows.get("rule_version", v.version)
    out["verification"] = rows.get("verification", v.verification)
    out["severity"] = rule.severity
    out["category"] = rule.category
    out["entity_type"] = rows.get("entity_type", rule.entity)
    for col in ("entity_id", "entry_id", "document_ref", "branch_code", "bs_period"):
        out[col] = rows[col].astype("str").fillna("") if col in rows else ""
    if "business_date" in rows:
        out["business_date"] = pd.to_datetime(rows["business_date"]).dt.strftime("%Y-%m-%d").fillna("")
    else:
        out["business_date"] = ""
    amount = (
        rows["amount_paisa"].fillna(0).astype("int64")
        if "amount_paisa" in rows
        else pd.Series(0, index=rows.index)
    )
    out["amount_paisa"] = amount.astype("int64")
    out["amount_npr"] = npr_series(out["amount_paisa"])
    out["expected"] = rows["expected"].astype("str").fillna("")
    out["observed"] = rows["observed"].astype("str").fillna("")
    evidence = rows["evidence"]
    out["evidence"] = evidence.map(
        lambda e: e if isinstance(e, str) else json.dumps(e, sort_keys=True, default=str)
    )
    out["probability"] = np.nan
    out["probability_interval"] = ""
    out["shap_top"] = ""
    out["source_citation"] = v.source_citation
    out["source_file"] = v.source_file or ""
    out["source_page"] = v.source_page or ""
    out["status"] = STATUS
    out["explanation"] = (
        rule.rule_id
        + " "
        + v.title
        + ": expected "
        + out["expected"]
        + ", observed "
        + out["observed"]
        + " for "
        + out["entity_type"]
        + " "
        + out["entity_id"]
        + ". Source: "
        + v.source_citation
        + " (source status: "
        + out["verification"]
        + ")."
    )
    out["finding_id"] = _finding_id(
        out[["rule_id", "rule_version", "entity_type", "entity_id", "expected", "observed"]]
    )
    return out[list(FINDING_COLUMNS)].reset_index(drop=True)


def empty_findings() -> pd.DataFrame:
    frame = pd.DataFrame({c: pd.Series(dtype="str") for c in FINDING_COLUMNS})
    frame["layer"] = frame["layer"].astype("int64")
    frame["rule_version"] = frame["rule_version"].astype("int64")
    frame["amount_paisa"] = frame["amount_paisa"].astype("int64")
    frame["probability"] = frame["probability"].astype("float64")
    return frame


def concat_findings(frames: list[pd.DataFrame]) -> pd.DataFrame:
    kept = [f for f in frames if not f.empty]
    if not kept:
        return empty_findings()
    out = pd.concat(kept, ignore_index=True)
    order = out["severity"].map(SEVERITY_ORDER)
    return (
        out.assign(_o=order)
        .sort_values(["_o", "rule_id", "entity_id"], kind="stable")
        .drop(columns="_o")
        .reset_index(drop=True)
    )
