# Tableau dashboard specification

The `tableau` step writes tidy CSV extracts to `outputs/tableau/` (one row per observation, one column per field,
UTF-8, comma-separated, ISO dates). Connect each as a text-file data source; relationships are listed under each
extract. Every sheet carries the provenance line: *Hybrid dataset: simulated SME ledger with injected violations;
not real SME data. Pre-audit decision support only; every flag requires professional review.*

## Extracts

| File | Grain | Fields (type) |
|---|---|---|
| `findings.csv` | one finding on the recorded export (Layers 1-2 on the full ledger, Layer 3 on the uninjected test split) | `finding_id`, `layer` (int), `rule_id`, `verification` (verified / secondary / interpretive / model), `severity`, `category`, `entity_type`, `entity_id`, `entry_id`, `document_ref`, `branch_code`, `business_date` (date), `bs_period` (YYYY-MM), `amount_npr` (decimal), `probability` (Layer 3 only), `split`, `in_clean_population` (bool), `status`, `decision_rule` (bool: flags on its own) |
| `entry_risk_scores.csv` | one entry in one world (the uninjected clean world and the 10 test replicates) | `world`, `replicate` (int; 0 = clean), `entry_id`, `business_date` (date), `bs_month` (int), `branch_code`, `document_kind`, `amount_npr`, `probability` (calibrated, framework model), `flagged_by_rules`, `flagged_by_framework`, `injected` (bool), `violation_types`, `recorded_entry` (bool: false for entries an injector created) |
| `monthly_kpis_by_branch.csv` | BS month x branch | `bs_period`, `fy_month`, `branch_code`, `invoices`, `credit_invoices`, `entries`, `clean_days`, `net_sales_npr_m`, `vat_npr_m`, per-day rates, `findings`, `decision_findings` |
| `rule_coverage.csv` | rule version | registry fields (`rule_id`, `version`, `layer`, `title`, `standard`, `category`, `severity`, `verification`, `source_citation`, `source_file`, `source_page`, `effective_from`, `effective_until`, `testable_on_dataset`, `testable_reason`) plus `natural_findings`, `natural_findings_clean` |
| `sampling_comparison.csv` | design x replicate x effort x method | `design` (attribute / mus), `replicate`, `effort` (sampling effort / framework operating point), `method` (framework / sampling), `recall` |
| `recall_by_type.csv` | violation type x detector | `violation_type`, `target_layer`, `instances`, `detector`, `recall` |
| `shap_global.csv` | feature | `feature`, `mean_abs_shap`, `label` |
| `shap_local.csv` | flagged entry x rank (top 5) | `world`, `entry_id`, `probability`, `rank`, `feature`, `label`, `feature_value`, `shap_log_odds` |

Relationships: `findings.entry_id` = `entry_risk_scores.entry_id` (filter `world = clean`);
`findings.rule_id` = `rule_coverage.rule_id`; `shap_local.(world, entry_id)` = `entry_risk_scores.(world, entry_id)`;
`shap_local.feature` = `shap_global.feature`.

## Sheets

1. **Findings overview** (`findings`). Bar: count of `finding_id` by `rule_id`, coloured by `severity`
   (critical, high, medium, low, info in that order; status colours with the severity name as a label), split by
   `decision_rule`. Tooltip: rule title, `verification`, source citation, clean-population count.
2. **Findings over time** (`findings` + `monthly_kpis_by_branch`). Lines: findings per BS month by branch; a
   second sheet (not a second axis) shows net sales per month by branch for context.
3. **Rule coverage** (`rule_coverage`). Table: rule, layer, verification, severity, testable on the dataset (with
   reason), natural findings. Highlight `verification` in {secondary, interpretive} and `testable_on_dataset` =
   false.
4. **Entry risk** (`entry_risk_scores`, `world = clean`). Strip plot or histogram of `probability` by
   `document_kind`; reference line at the framework threshold tau (parameter, default from
   `outputs/tables/validation_metrics.csv`); colour `flagged_by_framework`.
5. **Detection by type** (`recall_by_type`). Heatmap: `violation_type` (rows, grouped by `target_layer`) x
   `detector` (columns), single-hue sequential colour on `recall`, value labels.
6. **Framework vs sampling** (`sampling_comparison`). Dot plot of `recall` per replicate by `method`, faceted by
   `design` and `effort`; median marks.
7. **Why an entry was flagged** (`shap_local` + `entry_risk_scores`). Select an entry: diverging bar of
   `shap_log_odds` for its top-5 features (`label`, with `feature_value`), blue away from / red towards a
   violation; show `probability` and its rule findings from `findings`.
8. **Global drivers** (`shap_global`). Bar: top 15 `label` by `mean_abs_shap`.

## Filters (one row above the charts, applied to all sheets that share the field)

- `branch_code` (HO, BTL, PKR); `bs_period` / `bs_month` range; `document_kind`.
- `severity`, `verification`, `decision_rule`, `layer` (findings sheets).
- `world` (entry sheets; default `clean`), `violation_type` and `target_layer` (detection sheets).

## Layout

- **Dashboard 1, Findings:** sheet 1 (left, two-thirds width) and sheet 3 (right); sheet 2 below at full width.
- **Dashboard 2, Model evaluation:** sheet 5 (left) and sheet 6 (right); sheet 8 below.
- **Dashboard 3, Entry review:** sheet 4 (top) with an action filter on click to sheet 7 (bottom) and the
  entry's findings table.
- Colour: the categorical order and the sequential and diverging palettes of `src/ledgeraudit/report/figures.py`
  (colour-blind-safe); text in neutral ink, never in a series colour; one y-axis per chart.

## Generated workbook

`make dashboard` (`scripts/build_tableau_workbook.py`) writes `outputs/dashboards/ledgeraudit_dashboards.twb` from
the extracts, in the 18.1 format of Tableau Desktop 2025.3, and a packaged copy, `ledgeraudit_dashboards.twbx`, that
holds the seven extracts it reads under `Data/tableau/` (for Tableau Cloud or another computer, where the paths of
`outputs/tableau/` do not exist). Each connection carries Tableau's column metadata. It contains three dashboards
and eight sheets:

- **Findings:** *Findings by rule* (sheet 1, rules grouped by whether they flag on their own), *Rule coverage*
  (sheet 3), and *Findings by month* and *Net sales by month* (sheet 2 as two sheets).
- **Model evaluation:** *Detection by type* (sheet 5, detectors in the order and under the names of the results
  tables) and *Framework vs sampling* (sheet 6, one mark per replicate).
- **Entry risk and drivers:** *Entry risk by document kind* (mean calibrated probability for entries with and without
  an injected violation, over the clean world and the test replicates) and *Global drivers* (sheet 8, all 20
  features).

Not generated, to be added in Tableau if needed: dashboard 3 as specified (sheet 7 with its action filter from
sheet 4, and the `shap_local` extract it reads), the shared filter row, the tau reference line and the strip plot of
sheet 4, custom tooltips, the median marks of sheet 6, and the layer, testability reason and highlighting of sheet 3.
Sheet 8 shows all features rather than the top 15, on the third dashboard rather than under sheets 5 and 6. The
provenance line appears once on each dashboard. The file passes Tableau's published workbook schema (2026.1) with
the `explain-data` element treated as optional, as a workbook saved by Tableau Desktop 2025.3 also omits it.

The packaged copy was published to Tableau Cloud on 31 October 2026 (screenshots in the report: Figure 5.2 and
Figures G.1 and G.2). Two faults showed only there: the unpackaged workbook was refused because Tableau Cloud could
not resolve the fields of two sorts, and the colour maps were ignored until each data source declared the field
instances they refer to, as workbooks saved by Tableau do.
