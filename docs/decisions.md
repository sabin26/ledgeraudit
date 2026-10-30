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

## Phase 6: violation injection

### D-26 Worlds: one copy of the recorded ledger per split and replicate
- **Decision.** A world is the complete recorded ledger in which only the clean entries of one split are
  injected (train; validation; ten test replicates), plus an uninjected clean world. Deterministic layers read
  the whole world; evaluation uses the split's entries (and the entries injectors create in it).
- **Reason.** Balance-type reconciliations (receivables, stock, VAT per period) need the whole year; injecting
  one split per world keeps every other split clean, and replicates are independent draws.
- **Evidence.** `outputs/tables/world_timings.*`: about 36 s per test world, 93 s for train.

### D-27 Injected documents are looked up by entry at injection time
- **Decision.** Carrier pools are built once per world, but invoice, credit-note and receipt numbers are
  re-read from the world by entry id when an injector takes a carrier (`inject.base.current_numbers`).
- **Evidence.** V07 (numbering gaps) and V28/V29 (new invoices) renumber series tails; with numbers taken from
  the pool, later injectors edited the wrong invoice, which caused misses (V12, V13 detection 0.43 in a trial
  replicate) and spill-over findings on clean entries. After the fix, every deterministic type is detected in
  that replicate and no decision rule fires on a clean test entry.

### D-28 Recomputed invoices allocate VAT rounding across lines
- **Decision.** When an injector recomputes an invoice at the correct rate, line VAT is allocated by largest
  remainder so that the lines sum exactly to 13 % of the invoice's taxable value.
- **Reason.** The export satisfies both a per-line and a per-invoice ±1 paisa tolerance; recomputing each line
  independently broke the per-invoice tolerance on multi-line invoices and made L1-VAT-01 fire on injections
  meant to be silent (e.g. V26 discounts).

### D-29 Injected entries are placed between real neighbours
- **Decision.** A new entry's time and UUID millisecond prefix are interpolated between the template voucher
  and the next one (`inject.ops.slot_after`).
- **Evidence.** First version: new entries sat 0.05-4 s after their neighbour (real consecutive vouchers:
  median 0.04-0.15 s) and their UUID prefix 0-40 ms after it (real: median 73-148 ms); an artefact-only
  classifier separated new entries with AUC 0.72. After the fix: `outputs/tables/distinguishability.*`.

### D-30 The distinguishability test controls for document kind
- **Decision.** The test is the paired-bootstrap CI of AUC(document kind + artefact columns) - AUC(document kind
  only); artefact columns must add nothing. The artefacts-only AUC is reported alongside. Posting principal and
  the number of distinct line descriptions are not artefacts: they encode the document kind.
- **Reason.** Injections target some document kinds more than their natural share (purchase bills, supplier
  payments, expenses), so document kind separates injected from real entries by *selection* (kind-only AUC
  0.63 in a test replicate). That is a property of the catalogue, not a trace of the mechanism. It is also a
  route by which a supervised model could learn the injection design rather than the violations; it is
  listed in `docs/threats_to_validity.md` and tested by an ablation without document-kind features.

### D-31 Carrier restrictions that keep the violation the only signal
- **Decision.** V03, V05, V13 and V24 use counter sales (walk-in customers): on a credit sale a larger total
  can push the customer over the credit limit and make L1-CL-01 fire. V26 discounts only open credit invoices
  (a discount on a paid invoice over-settles it). V12 skips invoices with credit notes (a later invoice date
  could precede its credit note). V08's "predates its invoice" variant uses credit notes dated 0-2 days after
  their invoice, so the back-dated credit note stays within the 3-day back-dating tolerance of L2-CHR-01.
  V17 uses entries with a prior VAT period at least 15 days back. V27 rejects roundings that would push a later
  credit sale over its limit.

### D-32 Catalogue deviations
- **V07** injects gaps (one number, or a block of 2-5) but not duplicates: the export joins invoice lines,
  payments, receivables, credit notes and stock movements by invoice *number*, so a duplicate number corrupts
  every number-keyed reconciliation and could never leave the violation as the only signal. L1-NUM-01 still
  detects duplicates (unit test).
- **V25** reclassifies within documented entries (an expense posted to 6300 Transport; a receipt banked in
  another branch's account; a counter sale settled to an account that does not match its payment method).
  The prescribed example, a manual journal Dr Rent / Cr Inventory, would trip L1-STK-01 (inventory credit with
  no stock movement) and L2-AT-03 (a manual journal with no document) in this system, so it could not be a
  type that no deterministic rule detects.
- **V22** has two variants: a goods payment of NPR 85,000-300,000 split into two or three parts just below
  Rs 50,000 plus a remainder (the s.89 threshold), and a head-office rent bill of NPR 90,000 split into two of
  NPR 45,000.
- **V02**'s non-posting variant closes account 1500 (unused in the export) for posting in that world and posts
  to it; the other variant posts to a code not in the chart.

### D-33 Magnitudes
- **Decision.** Amounts come from lognormals fitted on clean train lines (per account: V01 imbalance; counter
  revenue: V23) or from the carrier itself (duplicates copy the payment). Where the brief gives a range, it is
  used as given: V13 price x1.1-3, V17 15-60 days, V24 5-20x the item's typical walk-in quantity. Other ranges
  are researcher-specified and logged per injection: V03 rates 10-15 % or 2-99 paisa; V04 10-90 % of the VAT;
  V09 TDS omitted or at 1.5 / 5 / 15 %; V14 5-50 % more quantity; V16 5-50 %; V26 discounts 3-12 %; V30 cost
  +15-60 %. The robustness magnitude scale multiplies the deviation from normal (for multipliers: 1 + (m-1)s).
- **Limitation.** After V30 raises a receipt's cost, later issues of that item keep their recorded weighted-
  average cost; no rule checks issue cost against the running average, so this leaves no signal, but the stock
  value is internally inconsistent with a full weighted-average recomputation.

## Phase 7: features and models (train and validation only)

### D-34 Reference statistics come from the recorded train months
- **Decision.** Item medians, historical unit costs and account-pair rarities for the features, and the Layer 2
  reference (materiality, NSA 520 expectations, pair rarity), are computed once from the recorded ledger's train
  months, before any injection, and applied unchanged to every world.
- **Alternatives.** Compute them from the injected train world.
- **Evidence.** With the injected train world as reference, the invented account codes of V02 (4100, 4010,
  6400, 1400) became feature columns of their own, so the model could learn the injector's code list rather
  than "posting to an account never used before"; with the recorded months they fall into
  `acct_unseen_in_train`.

### D-35 Feature set
- **Decision.** Entry-level, point-in-time features (`features/build.py`): amount and structure; account
  presence by side; document kind, branch and payment method; VAT and discount ratios; quantity and unit-cost
  deviations against the train reference; account-pair rarity; customer and supplier 7- and 30-day activity,
  credit-limit utilisation and its trend, days since the previous activity; days to the BS month end, BS month,
  entry lag; round-amount and first-digit features; a 30-day z-score per account and branch. Burst days are
  missing: windows are computed over the clean population and carry a `window_has_burst` indicator. Hour of day
  and every injection artefact (identifiers, voucher gaps, new-entry markers) are excluded. Layer 1 / Layer 2
  flag counts (`flag_*`) are used only by the integrated model.

### D-36 The framework's Layer 3 model and its threshold
- **Decision.** The framework uses the integrated XGBoost (ledger features plus Layer 1 / Layer 2 flags).
  tau is chosen on validation to maximise the F2 of the whole decision rule (rules OR p >= tau) with at most
  10 % of entries flagged; each standalone model has its own F2-optimal threshold for comparisons.
- **Evidence.** `outputs/tables/validation_metrics.*`: integrated XGBoost average precision 0.908 on validation,
  ledger-only XGBoost 0.663, logistic regression 0.607, ECOD 0.182, Isolation Forest 0.140; framework tau 0.25
  flags 3.6 % of validation entries.

### D-37 Calibration choice without reusing the same data
- **Decision.** Isotonic vs Platt is chosen by 5-fold cross-validated Brier score *within* validation, then the
  chosen calibrator is fitted on all of validation around a `FrozenEstimator` (scikit-learn 1.9 removed
  `cv="prefit"`).
- **Reason.** Scoring a calibrator on the data it was fitted on favours isotonic regression, which overfits small
  calibration sets more readily than Platt scaling (Niculescu-Mizil and Caruana 2005).

### D-38 Hyperparameter search
- **Decision.** XGBoost: a 16-point grid (depth 3/5, learning rate 0.05/0.1, 200/400 trees, min child weight
  1/5), subsample and column sample 0.8, `tree_method="hist"`, `scale_pos_weight` = negatives / positives in
  the fitting data, fixed `n_jobs` and seed. Logistic regression: C in {0.01, 0.1, 1, 10}. Selection by mean
  average precision over the four expanding-window folds (D-08); ties go to the smaller model.

### D-39 Unsupervised detectors
- **Decision.** Isolation Forest (300 trees, 512 samples) and ECOD are fitted on the train world's train
  entries without labels; missing features (not applicable to a document kind) are set to 0; thresholds are
  chosen on validation (F2 within capacity). ECOD needs no parameters (Li et al. 2023). IF + XGBoost adds the
  Isolation Forest score as an XGBoost feature (cf. Carcillo et al. 2021).
- **Benchmarks.** ADBench (Han et al. 2022) found no unsupervised detector best across datasets, which is why
  Isolation Forest is compared with a parameter-free one (ECOD); Grinsztajn et al. (2022) support tree
  ensembles over deep models on tabular data, and logistic regression is the linear supervised reference.
- **Not built.** A deep autoencoder (Schreyer et al. 2017) stays in the discussion and future work, to keep the
  stack small and reproducible on a laptop.

### D-40 Probability intervals
- **Decision.** Ten XGBoost retrains on stratified bootstrap samples of train (chosen hyperparameters), each
  calibrated on validation with the chosen method; the interval is the 5th-95th percentile of their calibrated
  probabilities. The same retrains feed the SHAP stability analysis.

### D-41 Line length
- **Decision.** Ruff line length 120 (was 110), applied to the whole code base in one formatting change.
- **Reason.** Figure and table captions name their source and split and are long; wrapping them mid-sentence
  hurt readability.

## Phase 8: test evaluation (after `docs/analysis_plan.md` was committed)

### D-42 Implementation of the pre-registered evaluation
- **Decision.** Violation-level detection and entry-level metrics as in the plan (§3, §5). For recall@k the
  framework reviews flagged checkpoint days first (each day counts as one review unit and credits the V18-V20
  injections whose entries it lists), then entries by severity and probability. Per-type comparisons with
  sampling (Holm over 30 types) use attribute sampling at the framework's operating point, the plan's main
  comparison. Bootstrap p-values are (count of resampled differences <= 0 + 1) / (B + 1), so their resolution is
  1 / 2,001.
- **Not changed.** No model, feature, rule, calibration or threshold was changed after the plan was committed.

### D-43 Error-analysis presentation
- **Decision.** The 20 highest-ranked false positives are listed as distinct recorded entries with the number of
  replicates that flag them; the "features furthest from the train median" explanation leaves out the fiscal
  month.
- **Reason.** The same recorded entry is a false positive in every replicate that flags it, so a pooled top-20
  repeated a few entries; every test entry lies in fiscal months 10-12, outside the train months, so the fiscal
  month is always "far" and says nothing about the entry. Listed as a deviation in `docs/analysis_plan.md` §11.

## Phase 9: explanations, H2 rubric and false-positive analysis

### D-44 SHAP computation
- **Decision.** TreeSHAP contributions from XGBoost's native `pred_contribs` (log-odds), checked against
  `shap.TreeExplainer` on 300 test entries (largest difference in `outputs/runs/<run>/metrics/explain.json`).
  Global importance and the beeswarm pool the 10 test replicates; stability uses test replicate 1 (global
  top-10 Kendall tau over the main model and 10 bootstrap retrains; local top-5 sign agreement on up to 200
  Layer 3-flagged entries); fidelity uses up to 500 Layer 3-flagged entries with train medians as the
  replacement values.
- **Reason.** SHAP explains the uncalibrated booster; calibration is monotone, so rankings and signs are
  unaffected, and the log-odds scale is additive.

### D-45 Rubric operationalisation
- **Decision.** The unit is a flagged entry (one output per entry per replicate). An output is traceable when its
  entry resolves in the world, every attached finding names a rule that resolves in the registry (or the model
  card for Layer 3), and every cited local source file exists with a page (NSA and NFRS citations name the
  standard and section and have no local file). The opaque output shows the raw model score, the transparent one
  the calibrated probability with its interval.
- **Consequence.** Traceability, source coverage, explanation availability and uncertainty language are zero for
  the opaque output by its definition; the informative comparisons are calibration error, stability, fidelity
  and the share of transparent outputs resting on interpretive or secondary sources, which the opaque output
  hides.

### D-46 False-positive drivers
- **Decision.** For each Layer 3 false positive on the uninjected clean world, the features counted are the five
  largest *positive* SHAP contributions (what pushed the entry over tau). Fiscal month, days to the BS month end,
  branch, document kind, burst-window indicators and the manual-entry marker are classed as simulator or
  injection-design artefacts. The waterfall example of a false positive is the highest-probability false
  positive flagged by Layer 3 alone (a rule-flagged false positive is explained by its rule).
- **Reason.** Counting |SHAP| mixed in features that pushed *against* the flag. Listed as a deviation in
  `docs/analysis_plan.md` §11.

### D-47 Interpretive findings reach Layer 3 through the flag count
- **Observation.** The integrated model's `flag_total` feature counts every Layer 1 / Layer 2 finding on an
  entry, including the interpretive s.89 rule (L1-TDS-03). On the uninjected test split, most Layer 3 false
  positives are supplier payments on which only L1-TDS-03 fired (`outputs/tables/clean_fp_cases.*`). An
  interpretive reading therefore raises Layer 3 flags although the decision rule never lets it flag on its own.
- **Decision.** Kept as pre-registered and reported; the model is not changed after seeing test results.
  Restricting flag features to verified decision rules is listed as future work.

## Phase 10: deliverables

### D-48 Findings deliverable
- **Decision.** `outputs/findings/findings.parquet` / `.csv` and `violation_report.html` hold Layers 1-2 on the
  full recorded export and Layer 3 on the uninjected test split (the only split the model was not fitted or
  calibrated on). The HTML report is static, grouped by severity and rule, and links each finding to the
  journal lines of its entry.

### D-49 Results summary generated by code
- **Decision.** `outputs/results_summary.md` is written by the `report` step from the step outputs and run
  records, so every number in it is the computed one and `make all` regenerates it.

### D-50 Tableau extracts
- **Decision.** Eight tidy CSV extracts (`docs/tableau_dashboard_spec.md`): findings, entry risk scores for the
  clean world and the 10 test replicates, monthly KPIs by branch, rule coverage, sampling comparison per
  replicate, recall by type and detector, global and local SHAP. CSV rather than `.hyper` so that the extracts
  need no Tableau software to build and stay diffable.

### D-51 Bibliography fields from the registries
- **Decision.** `docs/references.bib` takes every DOI entry's fields from its Crossref record and every arXiv
  entry's from the arXiv API (2026-10-29); Huang et al. (2025), cited in the corrected proposal but not in
  `SOURCES.md`, was added after its DOI resolved (`docs/reference_check.md`).

## Review fixes (after Phase 10)

Changes made after a code and method review. None changes a pre-registered model, feature, rule, calibration,
threshold or metric; analyses added after the test evaluation are labelled exploratory wherever they appear
(`docs/analysis_plan.md` §12).

### D-52 Ledger amounts in Layer 3 outputs
- **Decision.** Layer 3 findings and the Tableau entry extract take the entry amount from the world's journal
  (`debit_total`, integer paisa) instead of reversing the `log_amount` feature with `expm1`.
- **Reason.** Money is integer paisa end to end (D-02); the float round trip was exact on every output checked,
  but only by accident of precision. Outputs are byte-identical before and after the change.

### D-53 Run provenance in the results summary
- **Decision.** The results summary lists the commit and uncommitted-changes status of the run behind each output
  and refuses to build when the outputs come from different commits, or from several runs while any had
  uncommitted changes. The CLI runs several steps in one invocation (one run record).
- **Reason.** `latest_run` picked the newest run per output, which could silently mix code versions.

### D-54 Reproducibility check and smoke configuration
- **Decision.** `scripts/compare_runs.py` and `make reproduce-check` re-run the pipeline into a second directory
  and require every table, metrics file, finding, injection log, Tableau extract and figure to be identical apart
  from runtimes and run ids. `config/fast.yaml` (`make smoke`) extends the default config with reduced settings
  and its own outputs directory; configs may `extend` another. Seed retrains, leave-one-type-out types and the
  burst-days-kept sensitivity became config keys with the pre-registered values as defaults.
- **Reason.** The determinism evidence was a script outside the repository; an examiner can now repeat it.
  `PYTHONHASHSEED=0` stays in the Makefile as a safeguard: metrics on the test ledger were identical under two
  different hash seeds.

### D-55 Exploratory analyses after the test evaluation
- **Decision.** The review's methodological points are answered by analyses added beside the pre-registered ones
  (`docs/analysis_plan.md` §12), never by changing the reported model, features, rules, calibration or thresholds.
  Every such table says "Exploratory (post hoc, not pre-registered)" in its caption, and the results summary
  keeps them in a section of their own.
- **Reason.** Changing the pre-registered model after seeing test results (for example restricting `flag_total` to
  decision rules, D-47) would be tuning on test. A variant shows the effect of the change without becoming the
  result.

### D-56 Journal-entry testing baseline
- **Decision.** Entries flagged by L2-JE-01 first, then by its risk score (0-5 attributes), the remaining ties in
  random order. Expected recall over the sampling repetitions, at both pre-registered effort levels. Unlike the
  framework at sampling's effort, it gets no credit for checkpoint days.
- **Alternatives.** Rank every entry by the full NSA 240 attribute score (L2-JE-01 records it only for the entries
  it flags) or add the entry amount as a tie-break. Rejected: the first needs a new analytic run on every world;
  the second favours large entries, which only some violation types are.

### D-57 Two-way cluster bootstrap
- **Decision.** Each resample draws the replicates with replacement and the test-split business days with
  replacement. A drawn day brings its injections in every drawn replicate, and recall is recomputed as the mean
  over drawn replicates. An injection's day is the earliest business date among its touched entries.
- **Reason.** All replicates inject into the same 7,085 recorded entries, so the days that make up that ledger are
  a shared source of variation that the pre-registered interval cannot show. Other businesses and periods remain
  outside both intervals.

### D-58 Variants of the framework model
- **Decision.** Variants are refitted on the train world with the main model's hyperparameters, calibrated with the
  main method (except the Platt variant) and their tau is chosen on validation for their own decision rule. When a
  variant restricts the rule flags, the decision counts and `flag_total` are recomputed from the per-rule columns
  it keeps (the counts `flag_features` makes from findings).
- **Reason.** No re-tuning, so a difference comes from the inputs, not from a new search.

### D-59 Explanation checks
- **Decision.** Mechanism features per subtle type, fixed from `inject/types_subtle.py`:
  - V24: quantity ratios;
  - V25: account-presence and pair-rarity features;
  - V26: discount ratios;
  - V27: roundness and receipt share;
  - V28: days to month end and credit-note lag;
  - V29: customer activity windows and days to month end;
  - V30: cost drift.

  A catch is the touched entry with the highest probability at or above tau. Chance is the probability that k
  random features include a mechanism feature. Rule attribution counts a finding of the violated rule on a
  flagged touched entry, or, for V18-V20, a checkpoint day listing a touched entry. In the intermediate
  conditions, a flag is explained by its rule finding when a rule flagged the entry, and only by SHAP when Layer 3
  alone did.

### D-60 Checkpoint-day sensitivity
- **Decision.** Implemented as pre-registered (§3): every entry in a flagged L2-AT-02 segment counts as flagged,
  for L2, Layers 1 + 2 and the framework, with the same bootstrap.


### D-61 Model bundle
- **Decision.** The `train` step saves a typed `ModelBundle` (models, framework threshold, column sets, train
  columns) instead of a `dict[str, Any]`, with `bundle.json` beside it: format, SHA-256 of the pickle, the versions
  of the packages whose objects it holds, and the run that wrote it. Every XGBoost booster (each model and each
  bootstrap retrain) is also saved in XGBoost's JSON format under `outputs/work/models/xgboost/`. `load_bundle`
  refuses a file whose SHA-256 or package versions differ from the record and asks for `make train`.
- **Alternatives.** `skops` for safe loading of scikit-learn objects (a new dependency, and pyod's ECOD and the
  XGBoost wrapper are not on its trusted list); re-implementing the calibrators from their fitted parameters
  (risks changing probabilities in the last bits). Isolation Forest, ECOD, the logistic pipeline and the
  calibrators therefore stay pickled; the record guards against a changed or foreign file and a changed
  environment, not against someone who rewrites both the file and its record.

### D-62 Module layout
- **Decision.** `steps.py` became the package `ledgeraudit/steps/` with one module per stage; artefact paths live
  in `ledgeraudit/paths.py`; `evaluate/loading.py` is the public way to load scored evaluation worlds (used by
  `evaluate`, `explain`, `tableau` and the robustness analyses); clean-world burden and error analysis moved to
  `evaluate/errors.py` and the robustness orchestration to `evaluate/robustness.py`. No module imports a private
  name of another, and `evaluate` no longer imports `steps`. `evaluate` stores each world's scores and flags in
  `outputs/work/scored/` with the bundle's SHA-256; `explain` and `tableau` reuse them only for the same bundle.

### D-63 Parallel world building and bootstraps
- **Decision.** The `inject` step and the robustness analyses build worlds in `n_jobs` spawned worker processes
  (`ledgeraudit/parallel.py`), and the main evaluation runs its bootstrap CIs in the same way. While robustness
  worlds are built, the training-seed and leave-one-type-out refits run in the main process. Progress is logged per
  phase.
- **Reason.** Every world depends only on the recorded ledger and its own derived seed, and every bootstrap on its
  own seed, so the schedule cannot change a result. Checked: outputs identical, apart from runtimes and run ids, to
  the run before the change and between two runs (`make reproduce-check`). `make all` took 13 minutes with
  `n_jobs: 4`, against 40 before (inject 168 s against 603 s, evaluate 446 s against 1,584 s).

### D-65 Faster world building and bootstraps with identical outputs
- **Decision.** After profiling one test world and the `evaluate` step (cProfile), only what dominated changed:
  - Document-number series are read with string kernels (prefix followed by digits) instead of a regex over six
    tables on every renumbering (`inject.ops.series_numbers`; non-ASCII text and line breaks still go through
    `SERIES_RE`).
  - Audit-trail rows are located without filtering all 23 columns (`new_events` templates, `branch_ids`).
  - `attach_entry_facts` looks entries up in the view's index instead of `Series.isin`, which in pandas 3 converts
    every lookup value to an Arrow scalar on each call.
  - `current_numbers` maps entries to their current document numbers through indexed Series instead of dicts
    rebuilt value by value from the Arrow-backed columns on every call (79 ms to 15 ms per call, 34 calls per test
    world; an entry listed twice still takes its last row's number).
  - Hash-chain payloads are built column-wise with Arrow and numpy (`chain.payloads`). The row-by-row
    implementation stays as the reference (`chain.payloads_by_row`) and builds any chunk with a value outside the
    handled shapes (non-canonical UUID, timestamp not in strict RFC 3339 UTC form, missing value).
  - Bootstrap statistics of the same units share one pass over the same resamples
    (`metrics.replicate_bootstrap_many`): the entry-level metrics of every detector from integer counts, PR-AUC
    from dense score ranks (a stable sort of the ranks orders units as a stable sort of the scores does), hit rates
    as column means of 0/1 values. Used by the main detection table, per-type recall, per-group metrics and the
    checkpoint-day sensitivity.
  - `entry_features` returns a consolidated frame, so adding columns no longer fragments it (201 pandas
    `PerformanceWarning`s per run before, none after).
  - `statsmodels` is removed: nothing imports it. The lock also drops formulaic, interface-meta, patsy and wrapt,
    which only it needed; no other version changed.
- **Alternatives.** DuckDB, DataFusion or Polars for the rules: each rule takes at most about 1 s per world, and a
  rewrite of validated rules risks the findings. Polars was measured on the remaining operation kinds (3.5-7.7x
  faster on 2-14 ms operations, but 10-13 ms per pandas/Polars conversion of the audit trail). Lance: no vector or
  random-access workload. `pyarrow.compute.extract_regex` for the series: identical but no faster. `n_jobs: 5`:
  543 s against 548 s with peak memory 8.8 GB against 7.7 GB; the pickled models store `n_jobs`, so the bundle's
  SHA-256 in `metrics/train.json` changes although every booster and prediction is identical. `n_jobs` stays 4.
- **Evidence.** `make all` on this laptop with `n_jobs: 4`: 847 s before (commit e58502d), 548 s after (measured
  before the `current_numbers` change; `outputs/tables/runtime.*` holds the run of the final code). By step:
  inject 169 s to 99 s, evaluate 454 s to 272 s (robustness 322 s to 208 s, pre-registered bootstraps 54 s to
  18 s), baseline 6.0 s to 2.5 s, analytics 6.3 s to 4.7 s; features, train and explain unchanged. A test world
  builds in 22 s instead of 39 s and the train world in 53 s instead of 104 s. `scripts/compare_runs.py` between
  the two runs: identical apart from runtimes and run ids (184 tables, 10 findings, 2 injection files, 8 Tableau
  extracts, 49 figures, metrics, H1 verdict). Equivalence tests: `tests/test_chain.py` (payload bytes),
  `tests/test_inject.py` (hypothesis property test of `series_numbers` against `SERIES_RE`),
  `tests/test_sampling_metrics.py` (batched against one-at-a-time bootstraps, with ties, NaN statistics and empty
  replicates). On the full audit trail the column-wise payloads equal the row-by-row ones byte for byte.

## Exploratory alternatives (after the test evaluation; `docs/analysis_plan.md` §12 item 9)

### D-66 Implement the alternatives rather than only discuss them
- **Decision.** Supervisor feedback (2026-10-30) asked for model optimisation techniques, uncertainty handling, a
  fuzzy-logic / genetic-algorithm hybrid and the computational-complexity argument behind Bayesian graphical
  models. Each is implemented as an alternative in a separate `alternatives` step, so the comparison with rules +
  XGBoost rests on results rather than on argument alone. The step reuses the pre-registered machinery: the same
  features, folds, calibration choice (`calibrate`), F2 threshold within the review capacity, the framework rule
  and `evaluate_refit`.
- **Alternatives.** Discuss them in the literature review only; or replace the pre-registered design.
- **Reason.** A literature-only treatment would leave "why not fuzzy logic or a GA?" answered by assertion;
  replacing the design after the test results were known would break the pre-registration. The criterion for
  preferring an alternative was committed before any alternative's test result was read (commit 0360e8c).
- **Evidence.** `outputs/tables/alternatives_validation.*`, `alternatives_test.*`, `search_comparison.*`.

### D-67 Hyperparameter search strategies
- **Decision.** Random search, a real-coded genetic algorithm (population 8, tournament 2, BLX-0.3 crossover,
  Gaussian mutation, one elite) and GP-EI Bayesian optimisation (Matern 5/2, 2,000 random candidates plus local
  perturbations), 32 proposals each, over a 7-parameter box that also frees the three parameters the grid held
  fixed (subsample, column sample, L2 penalty). The GA and Bayesian optimisation start from the first 8
  random-search points, so the strategies differ only in how they continue. Objective: the grid's own (mean AP
  over the four expanding-window folds); the model seed is the grid's.
- **Alternatives.** Optuna/TPE (a new dependency); a larger budget.
- **Evidence.** Every strategy beat the grid's best CV AP within 4-18 proposals, by 0.002-0.014. On validation
  the gains shrink or reverse: Bayesian optimisation, the best by CV for both models, is the worst on validation
  (0.662 vs grid 0.663 ledger-only; 0.905 vs 0.908 integrated): selecting the maximum of a noisy objective
  over-fits the folds. For the integrated model, random search gives the same recall (0.941 vs 0.940) and the
  same recall on the violations the rules miss (0.742 vs 0.740) with fewer false positives (2.7 vs 6.3 per 1,000
  negatives; 21 vs 47 clean-world flags). It meets the pre-specified criterion; the AP and recall differences are
  within noise, the false-positive difference is not. The pre-registered model stays the reported one; the
  wider search is the configuration to prefer in future use, alongside D-47's flag restriction.

### D-68 Genetic fuzzy system
- **Decision.** A Pittsburgh-style genetic fuzzy system (Cordón et al. 2001; Ishibuchi et al. 1995): inputs on
  their train-percentile scale; three terms per input in a Ruspini partition whose peaks the GA learns; 15 rules
  of "IF ... THEN violation (weight)", each antecedent don't care / low / medium / high; product t-norm, max
  aggregation; fitness = train AP minus 0.01 x the share of active antecedents. Population 80, 200 generations,
  tournament 3, two elites. Inputs: the 12 ledger features with the largest total gain in the pre-registered
  ledger-only XGBoost (train-only information).
- **Alternatives.** A hand-written fuzzy rule base (researcher bias, no learning); a complete rule grid (3^12 =
  531,441 rules; `search_space_complexity`); all 96 features (3^96 rules).
- **Reason for the size.** In development, 8 inputs / 10 rules / 50 generations was still improving (train AP
  0.31); at 200 generations 8 inputs levelled off at 0.36 (validation AP 0.39) and 12 inputs / 15 rules at 0.42
  (0.44). The larger setting was kept so the comparison does not rest on an under-trained fuzzy system. Only
  train and validation were looked at.
- **Evidence.** Validation AP 0.441 vs 0.663 for ledger-only XGBoost; as Layer 3, recall on the violations the
  rules miss 0.352 vs 0.660, with fewer false positives (2.4 vs 6.4 per 1,000). Its rules are readable but long
  (up to 11 antecedents), so the interpretability gain over XGBoost + SHAP is partial.

### D-69 Naive Bayes as the tractable Bayesian network
- **Decision.** Gaussian naive Bayes on normal-scored ledger features (missing = 0, as for the unsupervised
  detectors). Exact inference in a Bayesian network of free structure is NP-hard (Cooper 1990) and structure
  learning NP-complete (Chickering 1996); there are about 10^1537 DAGs over the 97 variables
  (`search_space_complexity`). Naive Bayes fixes the structure, so inference is linear.
- **Evidence.** Validation AP 0.195; as Layer 3, 40 false positives per 1,000 and 314 clean-world flags. The
  independence assumption does not hold for ledger features (amount, VAT and lines move together).

### D-70 Conformal prediction on the framework model's score
- **Decision.** Conformal outlier p-values (Bates et al. 2023) with the clean validation entries as reference,
  flagged at alpha 0.01 / 0.05 / 0.10 or by Benjamini-Hochberg at q 0.05 / 0.10 / 0.20; label-conditional
  prediction sets (Vovk et al. 2005) at alpha 0.05 / 0.10. The uncalibrated score is used: the model was fitted
  on train only, so validation is a proper calibration set.
- **Evidence.** Realised false-positive rates sit just above alpha (0.016 / 0.056 / 0.105 on the test
  replicates; the same on the clean world) because the guarantee needs exchangeability and the test months follow
  the validation months. Benjamini-Hochberg flags nothing on the clean world at any q, but its realised FDR on the
  test replicates exceeds q (0.18 at q = 0.10). At alpha 0.05, 29 % of entries get the uncertain set {clean,
  violation}; 0.4 % of them are violations.

### D-71 Fuzzy linguistic risk grades
- **Decision.** The framework model's calibrated probability expressed as memberships in unlikely / possible /
  likely / very likely: trapezoids from breakpoints 0.10, 0.25, 0.40, 0.60, 0.75, 0.90, which sum to 1
  (Zadeh 1975). The breakpoints are researcher-set and configurable; they are a presentation layer and change no
  flag.
- **Evidence.** Observed violation rates per grade: 0.4 % (unlikely), 26 % (possible), 98 % (very likely);
  "likely" holds 0.6 entries per replicate because isotonic calibration leaves few probabilities in 0.6-0.75.
  For 99.8 % of "possible" entries the bootstrap interval ends fall in different grades, against 13 % for
  "very likely": the grade itself carries the uncertainty.

## Replication on a second simulated business (after the test evaluation; `docs/analysis_plan.md` §12 item 10)

### D-72 A second business from the same system and simulation client
- **Decision.** Generate a second ledger with the accounting system's own load-simulation client, the one that
  produced the first: a fictitious VAT-registered hardware trader with the same three branch codes (the injectors
  and features name them), traded day by day under a faked clock from 2026-07-17 to 2027-06-20. It differs in its
  random seed (seed 2 for the catalogue, the parties and every trading day), its catalogue (6,000 items), its
  customers (1,000) and suppliers (60), and it has no stress-test days. Same extraction and the same 39 checks.
- **Alternatives.** A different period of the first ledger (not independent: the same items, parties and model
  references); a public journal-entry dataset (different schema, no VAT/TDS documents, so Layer 1 could not run);
  changing the simulation client's behaviour (a different simulator, not a second business of the same kind).
- **What it tests.** Whether the frozen framework holds on another business generated the same way. It does not
  test real SMEs, other software or other trading behaviour: both ledgers share the simulation client's design.

### D-73 The second ledger's fiscal-year label comes from the official calendar
- **Decision.** The second database holds only the install's starter calendar (`DEMO-2026`, no year-start/end flags
  in the window). Its AD -> BS mapping equals the official FY 2083/84 calendar on all 365 days, so the extractor
  takes the fiscal-year label and flags from the official calendar exported with the first dataset and stops if
  any day's or any posted entry's BS date differs. `calendar.csv` is byte-identical to the first dataset's, and
  `journal_entries.fiscal_year` is `2083/84` as in the first.
- **Alternatives.** Export `DEMO-2026` as found: no rule or feature reads the label, but the injector writes
  `2083/84` on new entries, so the second ledger would carry a column that differs between natural and injected
  rows; importing the official calendar into the source database: writes to the source after the trading.
- **Effect.** None on any result: no rule or feature reads the label.
- **Note.** The first-ledger intervals in `replication_comparison` come from the between-ledger bootstrap, so they
  can differ from `main_metrics` and `layer3_increment` in the third decimal (e.g. 0.700 against 0.703).

### D-74 The second ledger's distinguishability signal is the slot rule's timing, kept as it is
- **Finding.** On the second ledger, artefact columns beside document kind add 0.027 ROC-AUC (95 % CI 0.003-0.055)
  on new injected entries. Dropping any one artefact column leaves 0.025-0.027, so no single column carries it.
  Per document kind, new invoices and credit notes sit about half as far from their neighbouring vouchers as
  recorded ones, in both ledgers, as do the identifier gaps of new customer receipts on the first ledger
  (`replication_neighbour_gaps`): splitting one recorded gap at 20-80 % (D-29)
  gives the new entry two shorter gaps by construction. On the first ledger the pre-registered logistic test did
  not register it (delta -0.006); on the second it did.
- **Decision.** Keep the injector and the pre-registered test unchanged, report the signal and its cause.
- **Reason.** No feature, rule or analytic reads the distance to a neighbouring voucher (features are date-level;
  the audit-trail analytics look only for regressions of 60 s or more), so the signal cannot raise any reported
  recall. Re-drawing the slots would change every injected world after the results are known.
- **Future work.** Draw the new entry's gaps from the recorded gap distribution and shift the later vouchers,
  instead of splitting one gap.

### D-75 Exploratory check: new entries matched to recorded gaps
- **Question.** Does the slot rule's timing (D-74) change any result, and does a better rule remove it?
- **Correction to D-74.** One channel does reach a feature. When the template is the day's last voucher, the
  pre-registered rule can place the new entry past midnight (Nepal time), so its `entry_lag_days` is 1; recorded
  entries have a non-zero lag only when deliberately back-dated. This happened to 4 of 528 new entries on the
  first ledger and 3 of 543 on the second over the ten test replicates (V21, V22, V23, V28).
- **Check.** The matched rule (`inject.ops.MatchedSlots`): a new entry takes the previous and next gaps of a
  recorded entry of its kind from the months before the split, goes into the recorded gap of its business day
  closest in log length to their sum, anchored on the shorter side, and stays on its business day. Its draws come
  from its own generator, so every injector draw, and so every injection, is that of the main worlds. The ten test
  replicates of both ledgers are rebuilt with it and scored by the frozen framework (`replicate` step,
  `slot_check`). The default stays the pre-registered rule; with it every world is unchanged.
- **Result.** Framework and subtle-type recall are identical under both rules on both ledgers (difference 0.000);
  the lagged new entries go from 4 and 3 to 0. On the second ledger the distinguishability delta for new entries
  drops from 0.027 (CI 0.003-0.055) to 0.002 (CI -0.035 to 0.024). On the first ledger it rises from -0.006 to
  0.043 (CI -0.008 to 0.104): new entries now sit farther from their neighbours, because that ledger's recording
  pace roughly doubled from BS month 11 (`slot_check_pace`: median invoice gap 0.29-0.47 s in months 4-10,
  0.13-0.16 s from month 11), consistent with the performance work on the system while it traded. The second
  ledger, built from one commit, keeps one pace (0.13-0.14 s).
- **Decision.** Report the check; keep the pre-registered rule and results. The rule is not tuned further on these
  results (for example by drawing from later months), which would fit an exploratory check to its outcome.
- **Implication for future work.** Draw the gaps from the same month (or the same day) as the insertion point.

