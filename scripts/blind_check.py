"""The designer's check for the blind-injection test (`make blind-check`, docs/blind_test_protocol.md).

Injects the blind types registered in `src/ledgeraudit/inject/catalogue.py` into one test-split world of the
recorded ledger, with a seed that no blind test world uses, and prints what each injector did: injections asked
for and made, entries touched and created, and logged entries that are not in the journal. It runs no rule,
analytic or model, so it shows nothing about detection. Nothing is saved.

Usage: uv run python scripts/blind_check.py [--config config/default.yaml]
"""

from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from ledgeraudit import clean, io, split
from ledgeraudit.config import derive_seed, load_config
from ledgeraudit.evaluate.blind import blind_codes
from ledgeraudit.inject.base import fit_train_model
from ledgeraudit.inject.pipeline import WorldSpec, inject_world, type_counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="blind_check")
    parser.add_argument("--config", default=None, help="path to a YAML config (default: config/default.yaml)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    codes = blind_codes()
    if not codes:
        print("No blind types are registered in src/ledgeraudit/inject/catalogue.py (BLIND).")
        return 1
    cfg = load_config(args.config)
    tagged = clean.tag_burst(io.load_tables(cfg))
    splits = split.entry_splits(clean.clean_tables(tagged, cfg["cleaning"]["expected"])["journal_entries"], cfg)
    test = splits[splits["split"] == "test"]
    model = fit_train_model(tagged, set(splits.loc[splits["split"] == "train", "entry_id"]))
    rate = float(cfg["injection"]["rate"])
    spec = WorldSpec("blind-check", "test", 0, rate, 1.0, derive_seed(cfg.seed, "world", "blind-check"), only=codes)
    world, _, injection_log = inject_world(tagged, spec, test, model)
    asked = type_counts(len(test), rate, codes)
    journal = set(world["journal_entries"]["entry_id"])
    created = set(world.pending.new_entries)
    rows = []
    for code in codes:
        mine = injection_log[injection_log["violation_type"] == code]
        touched = {e for entries in mine["entries"] for e in entries}
        rows.append(
            {
                "type": code,
                "asked": asked[code],
                "made": len(mine),
                "without_entries": int((mine["entries"].map(len) == 0).sum()),
                "entries_touched": len(touched),
                "entries_created": len(touched & created),
                "not_in_journal": len(touched - journal),
                "variants": "; ".join(sorted(set(mine["variant"]))),
            }
        )
    with pd.option_context("display.width", 160, "display.max_columns", None, "display.max_colwidth", 60):
        print(pd.DataFrame(rows).to_string(index=False))
        for code in codes:
            mine = injection_log[injection_log["violation_type"] == code]
            if len(mine):
                first = mine.iloc[0]
                print(f"\n{code}, first injection: {first['variant']}; entries {list(first['entries'])}")
                print(f"  parameters {first['parameters']}; magnitude NPR {first['magnitude_npr']}")
    problems = [r for r in rows if r["made"] == 0 or r["without_entries"] or r["not_in_journal"]]
    if problems:
        print(
            "\nCheck the types above with no injection, an injection that logs no entry, or a logged entry that is "
            "not in the journal: such an injection can never be found, so it would count as a miss."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
