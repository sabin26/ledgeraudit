"""Generate the Tableau workbook of the three dashboards from the pipeline's Tableau extracts (`make dashboard`).

The workbook connects to the CSV extracts in `outputs/tableau/` (written by `make tableau`) as text-file data
sources and lays out the sheets and dashboards of `docs/tableau_dashboard_spec.md`. Field types are inferred from
the extracts, every field a sheet uses is checked against its extract's header, and identifiers are derived from
names, so the same extracts always give the same file. The file uses the 18.1 format of Tableau Desktop 2025.3.

Each connection carries the column metadata that Tableau caches, so that a server can check the sheets' fields
without reading the data. A packaged copy (`.twbx`) next to the workbook holds the extracts it reads, for Tableau
Cloud or another computer, where the paths of `outputs/tableau/` do not exist.

Usage: uv run python scripts/build_tableau_workbook.py [--outputs outputs] [--out <file.twb>]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import uuid
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from ledgeraudit.report.figures import CATEGORICAL, DIVERGING_HIGH, DIVERGING_LOW, INK_MUTED, INK_SECONDARY, STATUS

FORMAT_VERSION = "18.1"
SOURCE_BUILD = "2025.3.2 (20253.26.0109.0333)"
MANIFEST = [
    "AccessibleZoneTabOrder",
    "AnimationOnByDefault",
    "AutoCreateAndUpdateDSDPhoneLayouts",
    "IntuitiveSorting",
    "IntuitiveSorting_SP2",
    "MarkAnimation",
    "ObjectModelEncapsulateLegacy",
    "ObjectModelExtractV2",
    "ObjectModelTableType",
    "SchemaViewerObjectModel",
    "SetMembershipControl",
    "SheetIdentifierTracking",
    "WindowsPersistSimpleIdentifiers",
    "WorksheetBackgroundTransparency",
]
PROVENANCE = (
    "Hybrid dataset: simulated SME ledger with injected violations; not real SME data. "
    "Pre-audit decision support only; every flag requires professional review."
)
ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "ledgeraudit/tableau-workbook")

# Integer fields that are categories, not quantities.
DIMENSION_NUMBERS = {"layer", "version", "replicate", "fy_month", "rank", "bs_month"}
MISSING = {"", "nan", "NaN"}
INTEGER = re.compile(r"-?\d+")
REAL = re.compile(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
CAPTION_WORDS = {"id": "ID", "npr": "NPR", "bs": "BS", "vat": "VAT", "shap": "SHAP", "fy": "FY", "k": "k", "m": "m"}

# Readable labels for the boolean fields, and the colours of src/ledgeraudit/report/figures.py.
ALIASES = {
    "decision_rule": {"True": "rule flags on its own", "False": "context only (never flags alone)"},
    "injected": {"True": "injected violation", "False": "no injected violation"},
    "testable_on_dataset": {"True": "testable", "False": "not testable"},
    # The detectors under the names of the results tables (Table 6.1) and Figure 6.1.
    "detector": {
        "isolation_forest": "Isolation Forest",
        "ecod": "ECOD",
        "logistic_regression": "Logistic regression",
        "xgboost": "XGBoost, ledger features",
        "xgboost_integrated": "XGBoost, integrated",
        "L3 (framework model at tau)": "L3 at tau",
        "framework": "Framework",
    },
}
PALETTES = {
    "severity": {
        "critical": STATUS["critical"],
        "high": STATUS["serious"],
        "medium": STATUS["warning"],
        "low": STATUS["good"],
        "info": INK_MUTED,
    },
    "branch_code": {"HO": CATEGORICAL[0], "BTL": CATEGORICAL[1], "PKR": CATEGORICAL[2]},
    "method": {"framework": CATEGORICAL[0], "sampling": CATEGORICAL[1]},
    "injected": {"True": DIVERGING_HIGH, "False": DIVERGING_LOW},
}
DETECTOR_ORDER = (
    "L1",
    "L2",
    "L1+L2",
    "isolation_forest",
    "ecod",
    "logistic_regression",
    "xgboost",
    "xgboost_integrated",
    "L3 (framework model at tau)",
    "framework",
)
DERIVATIONS = {"none": "None", "sum": "Sum", "avg": "Avg", "cnt": "Count"}
# How Tableau describes a text file's columns in its metadata records: type code and default aggregation.
REMOTE_TYPES = {"string": ("129", "Count"), "integer": ("20", "Sum"), "real": ("5", "Sum"), "date": ("133", "Year")}
# The text-file properties Tableau records for a comma-separated file with a header row.
TEXT_ATTRIBUTES = (
    ("character-set", "UTF-8"),
    ("collation", "en_GB"),
    ("currency", "¤"),
    ("field-delimiter", ","),
    ("header-row", "true"),
    ("locale", "en"),
    ("single-char", ""),
)
# Where the packaged copy keeps the extracts, relative to the workbook inside the package.
PACKAGE_DATA = "Data/tableau"


@dataclass(frozen=True)
class Field:
    name: str
    datatype: str
    ordinal: int

    @property
    def role(self) -> str:
        numeric = self.datatype in {"integer", "real"}
        return "measure" if numeric and self.name not in DIMENSION_NUMBERS else "dimension"

    @property
    def kind(self) -> str:
        if self.role == "measure":
            return "quantitative"
        return "nominal" if self.datatype == "string" else "ordinal"

    @property
    def caption(self) -> str:
        words = self.name.split("_")
        words = [CAPTION_WORDS.get(w, w) for w in words]
        return " ".join([words[0][:1].upper() + words[0][1:], *words[1:]])


@dataclass(frozen=True)
class Extract:
    stem: str
    fields: dict[str, Field]

    @property
    def filename(self) -> str:
        return f"{self.stem}.csv"

    @property
    def datasource(self) -> str:
        return f"federated.{token('datasource', self.stem)}"

    @property
    def connection(self) -> str:
        return f"textscan.{token('connection', self.stem)}"

    @property
    def object_id(self) -> str:
        return f"{self.filename}_{hashlib.sha256(self.stem.encode()).hexdigest()[:32].upper()}"


@dataclass(frozen=True)
class Sheet:
    name: str
    extract: str
    rows: tuple[str, ...]
    cols: tuple[str, ...]
    mark: str
    color: str | None = None
    text: str | None = None
    sort: tuple[str, str] | None = None
    order: tuple[str, tuple[str, ...]] | None = None
    disaggregate: bool = False
    labels: bool = False
    widths: dict[str, int] = field(default_factory=dict)
    fit: str = "entire-view"


@dataclass(frozen=True)
class Dashboard:
    name: str
    title: str
    rows: tuple[tuple[tuple[str, int], ...], ...]
    heights: tuple[int, ...]
    legends: tuple[tuple[str, str], ...]


SHEETS = (
    Sheet(
        "Findings by rule",
        "findings",
        rows=("none:decision_rule", "none:rule_id"),
        cols=("cnt:finding_id",),
        mark="Bar",
        color="none:severity",
        sort=("none:rule_id", "cnt:finding_id"),
        labels=True,
        widths={"none:decision_rule": 150},
    ),
    Sheet(
        "Rule coverage",
        "rule_coverage",
        rows=(
            "none:rule_id",
            "none:version",
            "none:title",
            "none:verification",
            "none:severity",
            "none:testable_on_dataset",
        ),
        cols=(),
        mark="Text",
        text="sum:natural_findings",
        widths={"none:title": 260, "none:testable_on_dataset": 130},
        fit="fit-width",
    ),
    Sheet(
        "Findings by month",
        "monthly_kpis_by_branch",
        rows=("sum:findings",),
        cols=("none:bs_period",),
        mark="Line",
        color="none:branch_code",
    ),
    Sheet(
        "Net sales by month",
        "monthly_kpis_by_branch",
        rows=("sum:net_sales_npr_m",),
        cols=("none:bs_period",),
        mark="Line",
        color="none:branch_code",
    ),
    Sheet(
        "Detection by type",
        "recall_by_type",
        rows=("none:target_layer", "none:violation_type"),
        cols=("none:detector",),
        mark="Square",
        color="avg:recall",
        text="avg:recall",
        order=("none:detector", DETECTOR_ORDER),
        labels=True,
        widths={"none:detector": 95},
    ),
    Sheet(
        "Framework vs sampling",
        "sampling_comparison",
        rows=("none:design", "none:effort", "none:method"),
        cols=("sum:recall",),
        mark="Circle",
        color="none:method",
        disaggregate=True,
        widths={"none:effort": 220},
    ),
    Sheet(
        "Global drivers",
        "shap_global",
        rows=("none:label",),
        cols=("sum:mean_abs_shap",),
        mark="Bar",
        sort=("none:label", "sum:mean_abs_shap"),
        labels=True,
        widths={"none:label": 300},
    ),
    Sheet(
        "Entry risk by document kind",
        "entry_risk_scores",
        rows=("none:document_kind", "none:injected"),
        cols=("avg:probability",),
        mark="Bar",
        color="none:injected",
        labels=True,
        widths={"none:document_kind": 220, "none:injected": 160},
    ),
)
DASHBOARDS = (
    Dashboard(
        "Findings",
        "Findings on the recorded ledger",
        rows=(
            (("Findings by rule", 60), ("Rule coverage", 40)),
            (("Findings by month", 50), ("Net sales by month", 50)),
        ),
        heights=(58, 42),
        legends=(("Findings by rule", "none:severity"), ("Findings by month", "none:branch_code")),
    ),
    Dashboard(
        "Model evaluation",
        "Detection on the test replicates and comparison with statutory sampling",
        rows=((("Detection by type", 60), ("Framework vs sampling", 40)),),
        heights=(100,),
        legends=(("Detection by type", "avg:recall"), ("Framework vs sampling", "none:method")),
    ),
    Dashboard(
        "Entry risk and drivers",
        "Entry risk by document kind and the model's global drivers",
        rows=((("Entry risk by document kind", 50), ("Global drivers", 50)),),
        heights=(100,),
        legends=(("Entry risk by document kind", "none:injected"),),
    ),
)


def token(*parts: str, length: int = 28) -> str:
    """A stable lower-case identifier in the style of Tableau's generated names."""
    number = int.from_bytes(hashlib.sha256("/".join(parts).encode()).digest(), "big")
    chars = []
    for _ in range(length):
        number, rest = divmod(number, 36)
        chars.append("0123456789abcdefghijklmnopqrstuvwxyz"[rest])
    return "".join(chars)


def simple_id(*parts: str) -> str:
    return "{" + str(uuid.uuid5(ID_NAMESPACE, "/".join(parts))).upper() + "}"


def infer_type(values: list[str]) -> str:
    present = [v for v in values if v not in MISSING]
    if not present:
        return "string"
    if all(INTEGER.fullmatch(v) for v in present):
        return "integer"
    if all(REAL.fullmatch(v) for v in present):
        return "real"
    if all(DATE.fullmatch(v) for v in present):
        return "date"
    return "string"


def read_extract(directory: Path, stem: str) -> Extract:
    path = directory / f"{stem}.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing; run `make tableau` first")
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        columns: list[list[str]] = [[] for _ in header]
        for row in reader:
            for i, value in enumerate(row):
                columns[i].append(value)
    fields = {name: Field(name, infer_type(columns[i]), i) for i, name in enumerate(header)}
    return Extract(stem, fields)


def sub(parent: ET.Element, tag: str, attrib: dict[str, str] | None = None, text: str | None = None) -> ET.Element:
    child = ET.SubElement(parent, tag, attrib or {})
    if text is not None:
        child.text = text
    return child


def instance(extract: Extract, key: str) -> tuple[str, str, Field]:
    """`sum:recall` -> the column instance's name `[sum:recall:qk]`, its type and its field."""
    prefix, name = key.split(":", 1)
    if name not in extract.fields:
        raise SystemExit(f"{extract.filename} has no field {name!r}; regenerate the extracts or fix the sheet")
    column = extract.fields[name]
    kind = column.kind if prefix == "none" else "quantitative"
    suffix = {"nominal": "nk", "ordinal": "ok", "quantitative": "qk"}[kind]
    return f"[{prefix}:{name}:{suffix}]", kind, column


def ref(extract: Extract, key: str) -> str:
    return f"[{extract.datasource}].{instance(extract, key)[0]}"


def shelf(extract: Extract, keys: tuple[str, ...]) -> str:
    refs = [ref(extract, k) for k in keys]
    return refs[0] if len(refs) == 1 else "(" + " / ".join(refs) + ")"


def column_element(parent: ET.Element, column: Field) -> None:
    attrib = {
        "caption": column.caption,
        "datatype": column.datatype,
        "name": f"[{column.name}]",
        "role": column.role,
        "type": column.kind,
    }
    element = sub(parent, "column", attrib)
    if column.name in ALIASES:
        aliases = sub(element, "aliases")
        for key, value in ALIASES[column.name].items():
            sub(aliases, "alias", {"key": f'"{key}"', "value": value})


def relation(parent: ET.Element, extract: Extract) -> None:
    element = sub(
        parent,
        "relation",
        {
            "connection": extract.connection,
            "name": extract.filename,
            "table": f"[{extract.stem}#csv]",
            "type": "table",
        },
    )
    columns = sub(element, "columns", {"character-set": "UTF-8", "header": "yes", "locale": "en", "separator": ","})
    for column in extract.fields.values():
        sub(columns, "column", {"datatype": column.datatype, "name": column.name, "ordinal": str(column.ordinal)})


def metadata_records(parent: ET.Element, extract: Extract) -> None:
    """The schema Tableau caches for a connection: the file's properties, then one record per column."""
    records = sub(parent, "metadata-records")
    table = f"[{extract.filename}]"
    capability = sub(records, "metadata-record", {"class": "capability"})
    for tag, text in (("remote-name", None), ("remote-type", "0"), ("parent-name", table), ("remote-alias", None)):
        sub(capability, tag, text=text)
    sub(capability, "aggregation", text="Count")
    sub(capability, "contains-null", text="true")
    attributes = sub(capability, "attributes")
    for name, value in TEXT_ATTRIBUTES:
        sub(attributes, "attribute", {"datatype": "string", "name": name}, f'"{value}"')
    for column in extract.fields.values():
        remote_type, aggregation = REMOTE_TYPES[column.datatype]
        record = sub(records, "metadata-record", {"class": "column"})
        for tag, text in (
            ("remote-name", column.name),
            ("remote-type", remote_type),
            ("local-name", f"[{column.name}]"),
            ("parent-name", table),
            ("remote-alias", column.name),
            ("ordinal", str(column.ordinal)),
            ("local-type", column.datatype),
            ("aggregation", aggregation),
        ):
            sub(record, tag, text=text)
        if column.datatype == "string":
            sub(record, "scale", text="1")
            sub(record, "width", text="1073741823")
        sub(record, "contains-null", text="true")
        if column.datatype == "string":
            sub(record, "collation", {"flag": "0", "name": "LEN_RGB"})
        sub(record, "object-id", text=f"[{extract.object_id}]")


def datasource(parent: ET.Element, extract: Extract, directory: str) -> None:
    element = sub(parent, "datasource", {"caption": extract.stem, "inline": "true", "name": extract.datasource})
    element.set("version", FORMAT_VERSION)
    connection = sub(element, "connection", {"class": "federated"})
    named = sub(sub(connection, "named-connections"), "named-connection", {"caption": extract.stem})
    named.set("name", extract.connection)
    sub(
        named,
        "connection",
        {"class": "textscan", "directory": directory, "filename": extract.filename, "password": "", "server": ""},
    )
    relation(connection, extract)
    metadata_records(connection, extract)
    sub(element, "aliases", {"enabled": "yes"})
    for column in sorted(extract.fields.values(), key=lambda c: c.name):
        column_element(element, column)
    sub(
        element,
        "column",
        {
            "caption": extract.filename,
            "datatype": "table",
            "name": f"[__tableau_internal_object_id__].[{extract.object_id}]",
            "role": "measure",
            "type": "quantitative",
        },
    )
    # Workbooks saved by Tableau declare on the data source each field instance that a colour map refers to;
    # without these declarations Tableau Cloud showed its default colours.
    palettes = {name: colours for name, colours in PALETTES.items() if name in extract.fields}
    for name in palettes:
        key, kind, _ = instance(extract, f"none:{name}")
        sub(
            element,
            "column-instance",
            {"column": f"[{name}]", "derivation": "None", "name": key, "pivot": "key", "type": kind},
        )
    sub(
        element,
        "layout",
        {
            "dim-ordering": "alphabetic",
            "measure-ordering": "alphabetic",
            "show-aliased-fields": "true",
            "show-structure": "true",
        },
    )
    if palettes:
        rule = sub(sub(element, "style"), "style-rule", {"element": "mark"})
        for name, colours in palettes.items():
            key = instance(extract, f"none:{name}")[0]
            encoding = sub(rule, "encoding", {"attr": "color", "field": key, "type": "palette"})
            for value, colour in colours.items():
                sub(sub(encoding, "map", {"to": colour}), "bucket", text=f'"{value}"')
    objects = sub(sub(element, "object-graph"), "objects")
    item = sub(objects, "object", {"caption": extract.filename, "id": extract.object_id})
    relation(sub(item, "properties", {"context": ""}), extract)


def worksheet(parent: ET.Element, sheet: Sheet, extract: Extract) -> None:
    element = sub(parent, "worksheet", {"name": sheet.name})
    table = sub(element, "table")
    view = sub(table, "view")
    sub(sub(view, "datasources"), "datasource", {"caption": extract.stem, "name": extract.datasource})
    dependencies = sub(view, "datasource-dependencies", {"datasource": extract.datasource})
    keys = [*sheet.rows, *sheet.cols, *(k for k in (sheet.color, sheet.text) if k)]
    used = {instance(extract, k)[0]: (k, *instance(extract, k)[1:]) for k in keys}
    for column in sorted({entry[2] for entry in used.values()}, key=lambda c: c.name):
        column_element(dependencies, column)
    for name, (key, kind, column) in sorted(used.items()):
        sub(
            dependencies,
            "column-instance",
            {
                "column": f"[{column.name}]",
                "derivation": DERIVATIONS[key.split(":", 1)[0]],
                "name": name,
                "pivot": "key",
                "type": kind,
            },
        )
    if sheet.order:
        key, values = sheet.order
        manual = sub(view, "manual-sort", {"column": ref(extract, key), "direction": "ASC"})
        dictionary = sub(manual, "dictionary")
        for value in values:
            sub(dictionary, "bucket", text=f'"{value}"')
    if sheet.sort:
        dimension, measure = sheet.sort
        shelf_name = "rows" if dimension in sheet.rows else "columns"
        sub(
            sub(view, "shelf-sorts"),
            "shelf-sort-v2",
            {
                "dimension-to-sort": ref(extract, dimension),
                "direction": "DESC",
                "is-on-innermost-dimension": "true",
                "measure-to-sort-by": ref(extract, measure),
                "shelf": shelf_name,
            },
        )
    sub(view, "aggregation", {"value": "false" if sheet.disaggregate else "true"})
    style = sub(table, "style")
    if sheet.widths:
        rule = sub(style, "style-rule", {"element": "header"})
        for key, width in sheet.widths.items():
            sub(rule, "format", {"attr": "width", "field": ref(extract, key), "value": str(width)})
    pane = sub(sub(table, "panes"), "pane", {"selection-relaxation-option": "selection-relaxation-allow"})
    sub(sub(pane, "view"), "breakdown", {"value": "auto"})
    sub(pane, "mark", {"class": sheet.mark})
    if sheet.color or sheet.text:
        encodings = sub(pane, "encodings")
        if sheet.color:
            sub(encodings, "color", {"column": ref(extract, sheet.color)})
        if sheet.text:
            sub(encodings, "text", {"column": ref(extract, sheet.text)})
    rule = sub(sub(pane, "style"), "style-rule", {"element": "mark"})
    sub(rule, "format", {"attr": "mark-labels-cull", "value": "true"})
    sub(rule, "format", {"attr": "mark-labels-show", "value": "true" if sheet.labels else "false"})
    sub(table, "rows", text=shelf(extract, sheet.rows) if sheet.rows else None)
    sub(table, "cols", text=shelf(extract, sheet.cols) if sheet.cols else None)
    sub(element, "simple-id", {"uuid": simple_id("worksheet", sheet.name)})


class Zones:
    """Zone ids and positions of one dashboard, in Tableau's units (100000 = the dashboard's width or height)."""

    def __init__(self) -> None:
        self.next_id = 1

    def add(self, parent: ET.Element, box: tuple[int, int, int, int], attrib: dict[str, str]) -> ET.Element:
        x, y, w, h = box
        zone = sub(parent, "zone", {"h": str(h), "id": str(self.next_id)})
        self.next_id += 1
        for key, value in attrib.items():
            zone.set(key, value)
        zone.set("w", str(w))
        zone.set("x", str(x))
        zone.set("y", str(y))
        return zone


def dashboard(parent: ET.Element, board: Dashboard, sheets: dict[str, Sheet], extracts: dict[str, Extract]) -> None:
    element = sub(parent, "dashboard", {"enable-sort-zone-taborder": "true", "name": board.name})
    title = sub(sub(sub(element, "layout-options"), "title"), "formatted-text")
    sub(title, "run", {"bold": "true", "fontcolor": "#0b0b0b", "fontsize": "13"}, board.title)
    sub(element, "style")
    sub(element, "size", {"sizing-mode": "automatic"})
    zones, ids = sub(element, "zones"), Zones()
    left, top, width = 800, 1000, 98400
    outer = ids.add(zones, (0, 0, 100000, 100000), {"type-v2": "layout-basic"})
    column = ids.add(outer, (left, top, width, 98000), {"param": "vert", "type-v2": "layout-flow"})
    ids.add(column, (left, top, width, 4000), {"type-v2": "title"})
    note = ids.add(column, (left, top + 4000, width, 2600), {"type-v2": "text"})
    sub(sub(note, "formatted-text"), "run", {"fontcolor": INK_SECONDARY, "fontsize": "9", "italic": "true"}, PROVENANCE)
    y = top + 6600
    legend_row = ids.add(column, (left, y, width, 5400), {"param": "horz", "type-v2": "layout-flow"})
    share = width // len(board.legends)
    for i, (sheet_name, key) in enumerate(board.legends):
        extract = extracts[sheets[sheet_name].extract]
        ids.add(
            legend_row,
            (left + i * share, y, share, 5400),
            {
                "name": sheet_name,
                "pane-specification-id": "0",
                "param": ref(extract, key),
                "type-v2": "color",
            },
        )
    y += 5400
    available = top + 98000 - y
    for heights, row in zip(board.heights, board.rows, strict=True):
        height = available * heights // 100
        flow = ids.add(column, (left, y, width, height), {"param": "horz", "type-v2": "layout-flow"})
        x = left
        for sheet_name, percent in row:
            zone_width = width * percent // 100
            ids.add(flow, (x, y, zone_width, height), {"name": sheet_name})
            x += zone_width
        y += height
    sub(element, "simple-id", {"uuid": simple_id("dashboard", board.name)})


def cards(window: ET.Element, color: str | None) -> None:
    edges = sub(window, "cards")
    strip = sub(sub(edges, "edge", {"name": "left"}), "strip", {"size": "160"})
    for kind in ("pages", "filters", "marks"):
        sub(strip, "card", {"type": kind})
    top = sub(edges, "edge", {"name": "top"})
    for kind, size in (("columns", "2147483647"), ("rows", "2147483647"), ("title", "31")):
        sub(sub(top, "strip", {"size": size}), "card", {"type": kind})
    if color:
        right = sub(sub(edges, "edge", {"name": "right"}), "strip", {"size": "160"})
        sub(right, "card", {"pane-specification-id": "0", "param": color, "type": "color"})


def windows(parent: ET.Element, sheets: dict[str, Sheet], extracts: dict[str, Extract]) -> None:
    element = sub(parent, "windows", {"source-height": "51"})
    for i, board in enumerate(DASHBOARDS):
        window = sub(element, "window", {"class": "dashboard", "name": board.name})
        if i == 0:
            window.set("maximized", "true")
        viewpoints = sub(window, "viewpoints")
        for name in sorted({sheet for row in board.rows for sheet, _ in row}):
            sub(sub(viewpoints, "viewpoint", {"name": name}), "zoom", {"type": sheets[name].fit})
        sub(window, "active", {"id": "-1"})
        sub(window, "simple-id", {"uuid": simple_id("window", board.name)})
    for sheet in sheets.values():
        window = sub(element, "window", {"class": "worksheet", "name": sheet.name})
        color = ref(extracts[sheet.extract], sheet.color) if sheet.color else None
        cards(window, color)
        sub(sub(window, "viewpoint"), "zoom", {"type": sheet.fit})
        sub(window, "simple-id", {"uuid": simple_id("window", sheet.name)})


def check(sheets: dict[str, Sheet]) -> None:
    if len(sheets) != len(SHEETS):
        raise SystemExit("sheet names must be unique")
    for board in DASHBOARDS:
        if len(board.heights) != len(board.rows):
            raise SystemExit(f"dashboard {board.name!r}: one height per row")
        named = [name for row in board.rows for name, _ in row] + [name for name, _ in board.legends]
        missing = [name for name in named if name not in sheets]
        if missing:
            raise SystemExit(f"dashboard {board.name!r} names unknown sheets: {missing}")
        for row in board.rows:
            if sum(percent for _, percent in row) != 100:
                raise SystemExit(f"dashboard {board.name!r}: widths in a row must sum to 100")


def build(directory: Path, connect: str) -> ET.Element:
    """The workbook for the extracts in `directory`, connecting to them at the path `connect`."""
    sheets = {sheet.name: sheet for sheet in SHEETS}
    check(sheets)
    extracts = {stem: read_extract(directory, stem) for stem in dict.fromkeys(s.extract for s in SHEETS)}
    root = ET.Element(
        "workbook",
        {
            "original-version": FORMAT_VERSION,
            "source-build": SOURCE_BUILD,
            "source-platform": "mac",
            "version": FORMAT_VERSION,
            "xmlns:user": "http://www.tableausoftware.com/xml/user",
        },
    )
    manifest = sub(root, "document-format-change-manifest")
    for feature in MANIFEST:
        sub(manifest, feature)
    preferences = sub(root, "preferences")
    sub(preferences, "preference", {"name": "ui.encoding.shelf.height", "value": "24"})
    sub(preferences, "preference", {"name": "ui.shelf.height", "value": "26"})
    sources = sub(root, "datasources")
    for extract in extracts.values():
        datasource(sources, extract, connect)
    worksheets = sub(root, "worksheets")
    for sheet in SHEETS:
        worksheet(worksheets, sheet, extracts[sheet.extract])
    boards = sub(root, "dashboards")
    for board in DASHBOARDS:
        dashboard(boards, board, sheets, extracts)
    windows(root, sheets, extracts)
    return root


def serialise(root: ET.Element) -> str:
    ET.indent(root, space="  ")
    build_number = SOURCE_BUILD.split("(")[1].rstrip(")")
    text = ET.tostring(root, encoding="unicode")
    return f"<?xml version='1.0' encoding='utf-8' ?>\n\n<!-- build {build_number} -->\n{text}\n"


def package(path: Path, workbook: str, text: str, directory: Path) -> None:
    """A packaged workbook: the workbook at the top of a zip archive and the extracts it reads under PACKAGE_DATA,
    with fixed timestamps, so that the same extracts always give the same file."""
    entries = [(workbook, text.encode("utf-8"))]
    for stem in dict.fromkeys(s.extract for s in SHEETS):
        entries.append((f"{PACKAGE_DATA}/{stem}.csv", (directory / f"{stem}.csv").read_bytes()))
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=Path("outputs"), help="pipeline outputs directory")
    parser.add_argument("--out", type=Path, default=None, help="workbook path (default: <outputs>/dashboards/)")
    args = parser.parse_args()
    directory = (args.outputs / "tableau").resolve()
    out = args.out or args.outputs / "dashboards" / "ledgeraudit_dashboards.twb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(serialise(build(directory, str(directory))), "utf-8")
    packaged = out.with_suffix(".twbx")
    package(packaged, out.name, serialise(build(directory, PACKAGE_DATA)), directory)
    print(f"wrote {out}: {len(SHEETS)} sheets, {len(DASHBOARDS)} dashboards, data from {directory}", file=sys.stderr)
    print(f"wrote {packaged}: the same workbook with its extracts under {PACKAGE_DATA}/", file=sys.stderr)


if __name__ == "__main__":
    main()
