# Data provenance: deviation from the submitted proposal

## What the submitted proposal said

The proposal as submitted (`SABIN_NEUPANE_250136.docx`, §10 "Data Collection Strategy") planned:

> Completely anonymised flat-file ledger exports (trial balances and journal entries in CSV) will be
> acquired from a cooperating SME or auditing firm in Nepal, supplying realistic distributions of
> transactional values, account types, and temporal patterns.

It also named "reliance on a single cooperating data source" as a project constraint (§9).

## What was used instead

A **system-generated simulated SME ledger**, combined with controlled synthetic violations into a
**hybrid** dataset (`../dataset/DATASET.md`):

- **Source.** A read-only SQL extraction (server in `super-read-only` mode) from a local installation of
  the candidate's accounting system (not yet verified by IRD), database `ird_perf`. No feature or module was added
  to the system to produce the export.
- **How the records came to exist.** During the system's performance testing (October 2026), a
  load-simulation client traded one fictitious VAT-registered hardware trader (three branches, 8,000
  items, 1,200 named customers, 80 suppliers) day by day through the system's public HTTP API under a
  faked clock. Every document passed through the system's real validation, VAT, TDS, posting, numbering,
  stock valuation, e-billing (mock CBMS register) and audit-trail code. The *business behaviour* (what
  was sold, when, to whom, for how much) came from the simulation client's random generators, not from
  people.
- **Period.** 2026-07-17 to 2027-06-20 AD (2083-04-01 to 2084-03-05 BS), 339 days of FY 2083/84.
- **Size.** 32 files; 54,726 journal entries and 49,062 tax invoices in the raw export; 36,231 entries
  after the 8 harness burst days are removed (`outputs/tables/cleaning_log.*`).
- **Pseudonymisation.** No party name is exported; PANs are irreversible keyed-HMAC tokens; the single
  user is `USER-01`. The simulated PANs were never real.
- **Violations.** The source system's controls prevent most rule violations, so the export is a clean
  negative class (all 39 baseline checks pass: `outputs/tables/baseline_checks.*`), and every labelled
  violation is injected by this project's generator (`src/ledgeraudit/inject/`).
- **Second ledger (exploratory replication only).** On 2026-10-30, after the test evaluation, the same
  simulation client traded a second fictitious hardware trader through a second installation of the system
  over the same dates (seed 2; 6,000 items, 1,000 customers, 60 suppliers; no stress-test days), extracted and
  checked in the same way (`../dataset-replication/DATASET.md`; 37,648 entries, 39/39 checks). The client was
  changed only in its seed, the business's identity, its data directory and a subscription-activation script.
  Nothing in the main analysis uses it; the `replicate` step scores it with the frozen framework.

The corrected proposal (`SABIN_NEUPANE_250136_corrected.docx`, §9–§10) already describes this source.
The aim, objectives, research questions and hypotheses are unchanged.

## Why

1. **No real business is onboarded.** The accounting system has no cooperating SME using it in
   production, so there is no genuine operational ledger to export. No other cooperating SME or audit
   firm provided data.
2. **Generating source data is out of scope.** The proposal's scope note confines the study to
   verification algorithms, anomaly detection and visualisation; building the accounting system,
   generating its data and designing its database are explicitly not contributions. Using the system's
   existing performance-test data respects that boundary: the main dataset was not generated *for* this study,
   and the simulation client was not modified for it. The one exception is the exploratory replication ledger
   below, which was generated for this study by the same client with the changes listed there.
3. **Reproducibility.** The export is pinned by `MANIFEST.sha256`, documented row by row, and can be
   re-extracted read-only, which a third-party SME export could not guarantee.

## What it changes for validity

| Aspect | Effect | How the project handles it |
|---|---|---|
| External validity | Distributions (volumes, baskets, prices, customer mix, seasonality) are the simulator's design. Detectors learn the simulator's notion of "normal", not a real SME's. | Results are stated as evidence about this simulated business and this violation catalogue only; never generalised to Nepalese SMEs. `docs/threats_to_validity.md`. |
| Realism of "normal" | No discounts, every line at list price, all documents of a day entered within two hours, one human user, no year-end. Some injected anomalies (e.g. any discount) are trivially separable here and would not be in a real ledger. | Reported per violation type; the subtle types (V24–V30) are analysed separately; the distinguishability test checks that injected rows are not separable on artefact columns. |
| Clean negative class | The system's controls make the export internally consistent (39/39 checks), so false positives measured on the clean test split reflect rule interpretation and model behaviour, not data errors. | Clean-test-split false-positive burden is reported; natural screening findings (credit limits, s.89 interpretation, self-approved POs) are reported as findings, never as labels. |
| Label validity | All labels come from researcher-designed injections. Recall is recall on *this catalogue*. | The catalogue, magnitudes and parameters are logged per injection (`injection_log.parquet`); leave-one-type-out and magnitude robustness are reported. |
| Scale | About NPR 1.6 bn annualised turnover reads as a medium-sized trader, larger than a typical "small" enterprise. | Stated in the datasheet; materiality is computed from the data, not assumed. |
| Stress-test artefacts | 8 harness burst days (38 % of invoices) are not business behaviour. | Removed from the analysed population; deterministic reconciliations read the complete recorded ledger so that removal creates no artificial breaks (`docs/decisions.md`, D-04). Sensitivity with the days kept is reported. |
| Ethics | No personal data, no human participants, no real business can be harmed by a finding. | The datasheet and model card state that the dataset must never be described as real SME data. |
