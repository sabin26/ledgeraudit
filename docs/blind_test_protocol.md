# Blind-injection test protocol (not yet run)

**Status: harness implemented and tested; not run.** It needs violation types designed by a second person. Until it
runs, every recall figure in `outputs/` is on violation types designed by the author of the rules, the analytics
and the features (`docs/threats_to_validity.md`, "Rules and checks share an author with the injections").

## Purpose

Layers 1 and 2 catch every rule-targeted type (V01-V23) because each injector was written to break a rule of
the same author. A blind test measures recall on violations designed by someone who has not seen the rules,
the features or the models. It is the strongest available check of whether the framework finds irregularities
it was not built around.

## Roles

- **Designer**: a peer with accounting or audit knowledge (for example, another MSc student or an
  accountant), who has not seen `config/rules/`, `src/ledgeraudit/layer1/`, `src/ledgeraudit/layer2/`,
  `src/ledgeraudit/features/` or any output table.
- **Author**: registers the designer's types, runs the pipeline and reports the result. The author does not
  change any rule, feature, model, calibration, threshold or the designer's code after seeing the designer's
  violations, and does not run the test before the designer has finished.

## What the designer reads

- `../dataset/DATASET.md`: the export's tables and columns, and the business's document types (invoices, credit
  notes, purchase bills, stock receipts, supplier payments, customer receipts, expenses, manual journals).
- The injection interface: `src/ledgeraudit/inject/base.py` (`Plan`, `Record`, `record`, `take`,
  `carrier_rows`), `src/ledgeraudit/inject/ops.py` (helpers that keep a world consistent) and
  `src/ledgeraudit/inject/carriers.py` (the carrier pools).
- One worked example, a type the designer will not reuse (a duplicate supplier payment): the functions
  `v21_duplicate_payment`, `new_supplier_payment`, `_template_on` and `_clean_days` in
  `src/ledgeraudit/inject/types_l2.py`, and nothing else in that file.
- This protocol.

Nothing else in the repository: in particular not `config/`, `src/ledgeraudit/inject/catalogue.py`, the other
`inject/types_*.py` code, `layer1/`, `layer2/`, `features/`, `models/`, `evaluate/`, `explain/`, `docs/` (other
than this file) or `outputs/`. The designer does not run `make blind` or `make all`.

## What the designer writes

5 to 10 violation types, each:

1. A one-paragraph description: what a dishonest or careless bookkeeper would do and why, written before any
   code.
2. An injector function in a new module `src/ledgeraudit/inject/types_blind.py`, with this signature, that edits
   a copy of the world consistently and logs every touched entry, document and line:

   ```python
   def b01_short_name(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
       w = world.copy()
       log: list[Record] = []
       for row in carrier_rows(take(w, plan, rng)):
           ...  # edit w with the helpers in ops.py
           log.append(record(plan, "what was done", entries=[...], documents=[...], magnitude=...))
       return w, log
   ```

   The plan's carriers are clean entities of the test months. An injection that logs no entry can never be found
   and counts as a miss.
3. A carrier pool, if a new one is needed, added in `inject/carriers.py`.
4. For each type, its phase: `contemporaneous` (the edit happens when the business records the transaction), or,
   for an edit of the audit trail after the fact, `tamper_rehash` (the hash chain is recomputed after the edit)
   or `tamper_naive` (it is not).

While writing, the designer runs `make blind-check` (once the author has registered the types). It injects the
types into one test-split world, with a seed no test world uses, and prints per type the injections asked for
and made, the entries touched and created, and logged entries missing from the journal. It runs no rule,
analytic or model and saves nothing.

## How the author runs it

1. Register each type in `BLIND` in `src/ledgeraudit/inject/catalogue.py`, with code `B01`, `B02`, ..., the
   designer's name for it, target layer `blind`, no violated rule, no expected rules, its pool and phase:

   ```python
   from ledgeraudit.inject import types_blind as blind

   BLIND: tuple[ViolationType, ...] = (
       ViolationType("B01", "designer's name", "blind", "", frozenset(), "pool", blind.b01_short_name),
   )
   ```

   Blind codes are never in the main catalogue, so the main analysis's worlds, models and results do not change
   (`tests/test_blind.py`).
2. When the designer has finished and `make blind-check` reports every type made, with no injection missing its
   entries: commit the designer's module and pools unchanged, the registration, and the designer's descriptions
   below under "Designed types", before running the test.
3. Run `make all` on that commit (the `blind` step is part of it; on its own, `make blind`). Optionally,
   `uv run python scripts/compare_runs.py <previous outputs> outputs` shows that the earlier outputs are
   unchanged: only the blind outputs and the results summary differ.
4. Report the result as it comes out, with the designer's descriptions, including types the framework misses.

## Fixed before any type was designed

- **Worlds**: the blind types alone, together, at the main injection rate (`injection.rate`, 3 % of the test
  split's entries, shared roughly equally between the types), into `injection.test_replicates` (10) new
  test-split worlds `blind-test-r01` ... with seeds of their own. Train and validation are not re-injected, so
  no model sees a blind type.
- **Framework**: the bundle trained in the same run by the reported procedure, with its calibration and tau,
  unchanged; Layers 1 and 2 with their train-month reference statistics.
- **Detection**: a violation is found when any touched entry is flagged; detectors that include Layer 2 also
  find a type in a tamper phase when a checkpoint finding lists a touched entry (day-level credit, as for
  V18-V20 in the main analysis). Contemporaneous types get no day-level credit.
- **Reported** (`outputs/tables/blind_test_recall.*`): per type and over all blind types, violation-level recall
  of the framework, of Layers 1 + 2 and of Layer 3 at tau, as the mean over replicates with 95 %
  replicate-stratified bootstrap CIs (`evaluation.bootstrap_resamples`), and the share found only through
  Layer 3. `outputs/tables/blind_test_drivers.*`: per type, the decision rules that fired on caught violations,
  and the features most often among the top three |SHAP| contributions of the most probable touched entry of the
  violations Layer 3 catches. The blind injection log is `outputs/injection/blind_injection_log.*`; framework
  entry precision and false positives per 1,000 negatives on the blind worlds are in the run's `blind.json`.
- **Not done**: no threshold, rule or model is changed after the result; no blind type is dropped after the
  result (a type that `make blind-check` shows cannot be injected is fixed by the designer before step 2).

## Checking the harness

`tests/test_blind.py` tests the registration, injection of blind types alone, the seeds, the detection rule and
both tables. As an end-to-end check, the 30 main types were registered as blind stand-ins (codes `Bxx`, not
committed) and run through the `blind` step on 3 replicates; see `docs/decisions.md` D-64.

## Designed types

None yet.
