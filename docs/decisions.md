# Decision log

Each entry: the decision, the alternatives considered, the reason, and evidence where there is any.
Numbers quoted as evidence come from the pipeline outputs named in the entry.

## Phase 1: data, cleaning, splits

### D-01 Environment and pinning
- **Decision.** Python 3.14.7 via uv; every runtime and development dependency pinned to an exact version
  in `pyproject.toml` and locked in `uv.lock`; `make` targets run `uv run --frozen`.
- **Alternatives.** Ranges with a lock file only; conda.
- **Reason.** Exact pins plus a frozen lock make `make all` reproducible on this machine; the versions are
  the ones that passed the 2026-10-29 smoke test.

### D-02 Money as integer paisa, parsed from text
- **Decision.** Every money column is parsed from its exported decimal string into int64 paisa by string
  arithmetic (`money.to_paisa`); floats are never used for money. Tax is computed in integer arithmetic,
  rounding half away from zero (`money.apply_rate`).
- **Alternatives.** `float * 100` then round (as `verify.py` does).
- **Reason.** Exactness end to end; a malformed amount raises instead of being silently rounded.
- **Evidence.** All 32 files parse; the 39 baseline checks pass on the typed tables.

### D-03 Quantities stay float64
- **Decision.** Quantities are float64 (15,612 invoice lines carry fractional quantities in M or KG);
  stock comparisons use a 1e-9 tolerance.
- **Alternatives.** Integer milli-units.
- **Reason.** Quantities are not money; the export has at most three decimals, so float64 sums are exact
  to far below the tolerance, and keeping native units keeps tables readable.

### D-04 Burst days: analysed population vs the recorded ledger
- **Decision.** The 8 harness burst days are removed from every entry-level and document-level table for
  the *analysed population* (findings reported, labels, features, models, metrics: 36,231 entries).
  The deterministic layers (Layer 1 rules and the Layer 2 integrity checks) read the *complete recorded
  ledger*, with burst-day documents acting as read-only context that is never injected and never
  evaluated; their findings are then restricted to the clean population.
- **Alternatives.** (a) Run every rule on the cleaned tables only. (b) Keep the burst days everywhere.
- **Reason.** The burst-day documents are real postings of the system; removing them from the books
  breaks cross-document reconciliations at the seams and would create false findings that are artefacts
  of cleaning, not of the data. The same reasoning is the prescribed audit-chain decision (the chain
  interleaves burst-day events), and it applies equally to the trial-balance rollup (which includes
  burst-day entries) and to the gapless invoice series (burst-day invoices sit inside each series).
- **Evidence.** `outputs/tables/seam_links.*`: 35 payments on clean days settle burst-day invoices,
  29 burst-day payments settle clean invoices, 7 clean credit notes return burst-day invoices and 8
  burst-day credit notes return clean invoices. Removing 18,451 burst-day invoices would open thousands
  of numbering gaps in the three series.
- **Consequence.** Natural findings are reported for the clean population and, where DATASET.md quotes a
  full-export figure, for the full export as well.

### D-05 Audit chain verified in full
- **Decision.** The hash chain is recomputed over all 451,386 events, including burst-day events;
  injected audit tampering touches only events of clean entries.
- **Reason.** Prescribed (the chain interleaves burst-day events); consistent with D-04.
- **Evidence.** `baseline_checks` B36–B39 pass; recomputation takes about 2 s.

### D-06 Credit exposure ordering
- **Decision.** The credit-limit exposure (open credit invoices − payments − credit notes, in time order)
  places each credit sale at the invoice's creation time, when the system reserves credit
  (`sales.order.reserve-credit`), and counts named customers only; the walk-in credit sale INV-2 is
  reported separately.
- **Alternatives.** Issue time of the invoice.
- **Reason and evidence.** Creation-time ordering reproduces DATASET.md's figure exactly (1,380 of 5,286
  credit sales to named customers); issue-time ordering gives 1,381 because one sale's issue time falls
  after a same-customer payment. `outputs/tables/screening_facts.*`.

### D-07 Receivable sentinel date
- **Decision.** `receivable_balances.last_settled_on = 1000-01-01` (never settled) is loaded as missing.
- **Reason.** It is a sentinel, not a date.

### D-08 Expanding-window cross-validation inside train
- **Decision.** Four folds over the seven train BS months (Shrawan–Magh): train on months 1–3 and
  validate on 4, then 1–4 → 5, 1–5 → 6, 1–6 → 7.
- **Alternatives.** Three folds starting from four months; a rolling (fixed-length) window.
- **Reason.** Bergmeir and Benítez (2012): with temporal dependence, use only past data to validate the
  future; four folds satisfy "at least 3" while keeping at least three months (about 8,000 entries) in
  the first training window.

### D-09 Test fixtures mirror the export format
- **Decision.** Unit tests run on a hand-built mini-ledger (`tests/fixtures/builder.py`) that mirrors the
  system's posting patterns and emits rows as export text, typed through the same loader as the real data.
- **Alternatives.** Testing on a slice of the real export.
- **Reason.** Tests stay independent of the dataset (which is never copied into the repository), every
  rule can be exercised with positive and negative cases, and all 39 baseline checks pass on the fixture.

### D-10 Run records
- **Decision.** Every CLI invocation writes `outputs/runs/<UTC timestamp>_<git short hash>/` with the
  resolved config, package versions, every derived seed, the manifest digest and per-file hashes, metrics
  JSON, runtime and figures. `make all` writes one run for the whole pipeline.
- **Reason.** Prescribed; each number in `outputs/results_summary.md` cites the run that produced it.

## Phase 3: rule registry

### D-11 NFRS for SMEs citations stay `secondary`
- **Decision.** Rules citing NFRS for SMEs 2017 sections (s.2, 11, 13, 17, 23) carry `verification: secondary`.
- **Alternatives.** Mark them verified on the strength of IFRS for SMEs numbering.
- **Reason.** SOURCES.md takes the numbers from IFRS for SMEs 2015 and asks for confirmation against the Nepal
  edition; on 2026-10-29 the ASB Nepal site again timed out and no copy of the Nepal edition was found
  (`docs/rule_sources.md`, "Attempted but not verified").

### D-12 Severity rests on the check's basis; the source status is always disclosed
- **Decision.** The framework decision rule flags critical and high Layer 1 rules. A rule whose *requirement*
  rests on a `secondary` or `interpretive` source (L1-VAT-07, L1-VAT-08, L1-TDS-03) is low severity and
  reported separately. A rule whose check is an accounting identity of the records (ledger = subledger,
  debits = credits, stock never negative) keeps its severity even when its NFRS *section number* is
  `secondary`; the status is shown on every finding it produces.
- **Alternatives.** Downgrade every rule with any `secondary` citation to low severity.
- **Reason.** Whether the books balance does not depend on which NFRS section number is cited; downgrading
  these checks would hide broken records for a citation-format reason. The uncertainty is disclosed rather
  than used to suppress the finding.
- **Evidence planned.** A sensitivity analysis re-runs the framework with every `secondary`-cited rule
  downgraded (pre-registered in `docs/analysis_plan.md`).

### D-13 The historic rent-TDS version and its unverified boundary
- **Decision.** L1-TDS-01 has two versions: v1 (original 2058 wording: 15 %, deposit within 15 days), in force
  from 18 April 2002 (Law Commission p.1); v2 (10 %, individual house-rent exception), evidenced from
  2026-07-17. The amendment date between them is not verified, so a date between the two resolves to v1
  with status `unverified`, and a date before 18 April 2002 is `not_applicable`.
- **Alternatives.** Guess the Finance Act year; drop the historic version.
- **Reason.** Never fabricate a date; the versioned registry is still demonstrated and tested.

### D-14 One rule added beyond the prescribed table: L1-VAT-08
- **Decision.** Add an interpretive, low-severity rule flagging electricity bills taxed at 13 % where VAT Act
  s.7(1B) (p.5) sets 5 % for electrical service to the final consumer.
- **Reason.** The text is in the local official consolidation and the data contains such bills; whether a
  VAT-registered trader is a "final consumer" is genuinely interpretive, which makes it a second RQ2 case of
  rule-interpretation risk next to s.89. It never contributes to recall (no injection targets it).

### D-15 L1-NUM-01 and L1-VAT-06 rest on the Electronic Billing Procedure 2082
- **Decision.** Cite cl. 6.2(ख)–(ग) (p.5) for gapless per-outlet numbering and Schedule 6 (p.19, p.21) for the
  buyer's registration number, both official Nepali text, with working translations.
- **Reason.** The VAT Rules (which prescribe invoice contents) are not in the local sources; the procedure is
  official, in force before FY 2083/84, and states both requirements.

## Phase 4: Layer 1

### D-16 Findings name the journal entry they implicate
- **Decision.** Every rule drills down to the entity that breaks it and, where one exists, to its journal entry
  (e.g. L1-VAT-04 compares each invoice or credit-note entry's 2100 posting with its register VAT before the
  per-period total; L1-AR-01 and L1-STK-01 compare each entry's 1100 / 1200 / 5000 posting with the documents
  it posts). Period-, cell- and control-account-level findings are kept but carry no entry.
- **Reason.** The unit of analysis is the journal entry (§3.4); a period-level mismatch alone cannot say which
  entry to review.

### D-17 L1-PRC-01 accepts either list price in force
- **Decision.** A line passes if its unit price equals the retail or the wholesale price in force at issue.
- **Alternatives.** Require retail for the walk-in customer and wholesale for named customers.
- **Reason.** The prescribed wording is "(retail or wholesale)"; in the export the stricter reading also holds
  for every line, so the choice changes no natural finding, and the lenient reading cannot create a false
  positive from a legitimate price-list choice.

### D-18 L1-TDS-03 reads "contract" as the purchase order
- **Decision.** Goods payments are aggregated per purchase order over the past 10 days (s.89(2)); the
  per-supplier reading is reported as a sensitivity (`outputs/tables/tds03_interpretation_sensitivity.*`).
- **Evidence.** 493 payments exceed Rs 50,000 on their own and per purchase order; 520 under the per-supplier
  reading. All are `interpretive`, low severity, and never labels.

### D-19 L1-NUM-01 starts every series at 1
- **Decision.** Each invoice and credit-note series must run 1, 2, 3 ... in the fiscal year; a missing first
  number counts as a gap.
- **Reason.** Procedure cl. 6.2(ख)–(ग) requires numbering from 1 each fiscal year per billing outlet; the export
  starts every series at 1.

### D-20 Pandas 3 empty-frame assignment
- **Decision.** Never `assign` a full-length Series to a filtered frame; assign the filtered Series.
- **Evidence.** Under pandas 3.1, `frame[empty_mask].assign(col=full_series)` adopts the Series' index and
  invents rows; this produced 50,583 spurious L1-ACC-01 findings during development before the fix and a test.

## Phase 5: Layer 2

### D-21 Threat model for the audit trail and its checkpoints
- **Decision.** Non-audit violations are recorded contemporaneously: the injector writes plausible audit events
  and re-hashes the chain from the edit point, as an insider with database access would at the time. The
  auditor's daily checkpoints are then taken from that chain. Only the audit-tamper types (V18 naive edit,
  V19 deleted `journal.commit`, V20 full re-hash) alter an already-checkpointed day.
- **Alternatives.** Checkpoints taken from the clean chain before any injection.
- **Reason.** With pre-injection checkpoints every re-chained non-audit injection would also break an anchor, so
  Layer 2 would catch everything and inflate recall, contradicting the requirement that only the audit-tamper
  types leave a broken or unanchored chain.

### D-22 Checkpoints localise a full re-hash to the day, not the entry
- **Decision.** L2-AT-02 re-hashes each day's current events from the previous day's *anchored* head, using the
  anchored sequence numbers, and compares the result with that day's anchor. A day whose content changed
  (edit, insertion, deletion) fails; days that were only re-chained or renumbered after an earlier edit pass.
  The finding is an audit-trail segment (one review item: compare the day with the off-system log), listing
  the entries in the segment as evidence, but it does not flag those entries individually.
- **Alternatives.** Compare chain heads only (after the first edit every later day mismatches, so later
  tampering cannot be localised); flag every entry of the day.
- **Consequence for evaluation (pre-registered).** A V20 violation counts as detected at violation level when
  its day is flagged. At entry level the segment flags no entry. A sensitivity analysis counts each segment as
  every entry in it.

### D-23 L2-DUP-01 keys on supplier and branch
- **Decision.** Duplicate payments: same supplier, same branch, same amount within 7 days under a different
  reference, or a document whose allocations exceed its payable total. Splits: at least two items for the same
  supplier and branch within 10 days, each 85-100 % of Rs 50,000, together above it.
- **Evidence.** Keyed on supplier only, rent of NPR 45,000 paid on the same day to the same landlord for Pokhara
  and Butwal would be a duplicate and a split; with the branch key the only natural hit is two different bills
  of NPR 8,350.46 from S0004 paid at Butwal two days apart, a genuine false positive of the classic test that
  is kept and reported.

### D-24 Statistical analytics use the clean population
- **Decision.** L2-AN-01 expectations and L2-BEN-01 profiles are computed on the clean population only; the
  integrity and chronology checks read the complete recorded ledger (D-04).
- **Evidence.** With burst days included, cash in Falgun 2083 (two burst days) exceeded its expectation by a
  factor of five and 9 Benford groups failed; on the clean population, 18 NSA 520 cells and 3 Benford groups are
  flagged, mostly in Asar 2084, which has only 3 clean days.

### D-25 Materiality benchmark
- **Decision.** Overall materiality is 0.5 % of revenue annualised from the clean train days (the lower end of
  the 0.5-1 % range, for a profit-oriented trader with thin data); performance materiality 60 %; clearly
  trivial 5 % of overall. Entries above performance materiality are a risk indicator only.
- **Evidence.** `outputs/tables/materiality.*`: overall NPR 7.12 m, performance NPR 4.27 m, clearly trivial
  NPR 0.36 m. All 892 entries above performance materiality are train-period stock purchases and payments.
