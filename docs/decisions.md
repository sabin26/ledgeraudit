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
