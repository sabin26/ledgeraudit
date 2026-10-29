# Blind-injection test protocol (not yet run)

**Status: not run.** It needs a second person. Until it runs, every recall figure in `outputs/` measures this
author's catalogue against rules by the same author (`docs/threats_to_validity.md`, first-party design).

## Purpose

Layers 1 and 2 catch every rule-targeted type (V01-V23) because each injector was written to break a rule of
the same author. A blind test measures recall on violations designed by someone who has not seen the rules,
the features or the models. It is the strongest available check of whether the framework finds irregularities
it was not built around.

## Roles

- **Designer**: a peer with accounting or audit knowledge (for example, another MSc student or an
  accountant), who has not seen `config/rules/`, `src/ledgeraudit/layer1/`, `src/ledgeraudit/layer2/`,
  `src/ledgeraudit/features/` or any output table.
- **Author**: runs the frozen pipeline and reports the result. The author does not change any rule, feature,
  model, calibration or threshold after seeing the designer's violations.

## What the designer receives

- `DATASET.md`, the export's table descriptions and a written list of the business's document types
  (invoices, credit notes, purchase bills, stock receipts, supplier payments, customer receipts, expenses,
  manual journals).
- The injection interface only: `src/ledgeraudit/inject/base.py` (`Plan`, `Record`), `inject/ops.py` (helpers
  that keep a world consistent) and one worked example injector chosen by the author from a type the designer
  will not reuse.

## What the designer writes

5 to 10 violation types, each:

1. A one-paragraph description: what a dishonest or careless bookkeeper would do and why, written before any
   code.
2. An injector function with the signature in `inject/base.py`, placed in a new module
   `src/ledgeraudit/inject/types_blind.py`, which logs every touched entry, document and line.
3. A carrier pool, if a new one is needed, in `inject/carriers.py`.

The designer must not read the rule, analytics or feature code while writing them.

## How the author runs it

1. Commit the designer's module unchanged, with the designer's descriptions in this file under "Designed types".
2. Register the types in `inject/catalogue.py` with `target_layer = "blind"`, no violated rule and no expected
   rules, and inject them into fresh test replicates only (new seeds; train and validation are not
   re-injected, so the frozen model never sees them).
3. Run Layers 1-2, the features and the frozen framework (the `trained` bundle of the reported run) on those
   replicates, and report per blind type: framework recall, Layers 1 + 2 recall, Layer 3 recall, and the rules
   and SHAP drivers of the caught ones.
4. Report the result as it comes out, with the designer's descriptions, including types the framework misses.

## Designed types

None yet.
