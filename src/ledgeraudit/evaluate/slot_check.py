"""Exploratory check of the injector's slot rule (docs/decisions.md D-75), run by the `replicate` step.

The pre-registered rule places a new entry inside one recorded gap (D-29), so it sits closer to its neighbours than a
recorded entry, and after the day's last voucher it can land past midnight (D-74). Here the ten test replicates of
both ledgers are rebuilt with the matched rule (`inject.ops.MatchedSlots`), which leaves every injector draw as it
was, and scored by the frozen framework. Nothing is fitted; the main results keep the pre-registered rule.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import pandas as pd

from ledgeraudit.context import Context
from ledgeraudit.evaluate.detectors import EvalWorld, score_world
from ledgeraudit.evaluate.loading import load_test_worlds
from ledgeraudit.evaluate.robustness import WorldInputs, featurise, to_eval, world_inputs
from ledgeraudit.inject import worlds as worlds_mod
from ledgeraudit.inject.distinguish import artefact_features, distinguishability
from ledgeraudit.inject.pipeline import WorldSpec, world_specs
from ledgeraudit.models.bundle import ModelBundle
from ledgeraudit.parallel import Pool
from ledgeraudit.registry import Rule

log = logging.getLogger(__name__)
RULES = ("pre-registered: split one gap", "matched to recorded gaps")


def _build(inputs: WorldInputs, spec: WorldSpec) -> tuple[Any, ...]:
    """One matched-rule test world: its features, injection log and checkpoint segments, and for replicate 1 the
    artefact columns of the distinguishability test (test split and new entries, without changed recorded ones)."""
    train = set(inputs.splits.loc[inputs.splits["split"] == "train", "entry_id"])
    result, _ = worlds_mod.process(
        inputs.base,
        spec,
        inputs.splits[inputs.splits["split"] == spec.split],
        inputs.model,
        inputs.registry,
        inputs.reference,
        inputs.population,
        train,
        keep_world=True,
    )
    frame, injection_log, seg, days = featurise(inputs, spec, result)
    artefacts = None
    if spec.replicate == 1 and result.world is not None:
        lines = inputs.base["journal_lines"]
        vocabulary = set(lines.loc[lines["entry_id"].isin(train), "description"])
        new = set(result.new_entries["entry_id"])
        test = set(inputs.splits.loc[inputs.splits["split"] == "test", "entry_id"])
        artefacts = artefact_features(result.world, test | new, vocabulary)
        artefacts = artefacts[~artefacts["entry_id"].isin(set(result.labels["entry_id"]) - new)]
        artefacts = artefacts.assign(new=artefacts["entry_id"].isin(new)).reset_index(drop=True)
    return frame, injection_log, seg, days, artefacts


def _lagged(worlds: list[EvalWorld], recorded: set[str]) -> tuple[int, int]:
    """New injected entries, and those entered on a later day than their business date (entry_lag_days > 0)."""
    new = lagged = 0
    for w in worlds:
        is_new = ~w.frame.index.isin(recorded)
        new += int(is_new.sum())
        lagged += int((w.frame.loc[is_new, "entry_lag_days"] > 0).sum())
    return new, lagged


def monthly_gaps(c: Context, ledger: str) -> pd.DataFrame:
    """Median gap to the previous voucher (seconds, within the hour) of recorded entries, by BS month and document
    kind, outside burst days: the pace the matched rule draws from."""
    je = c.tagged["journal_entries"].sort_values("voucher_seq", kind="stable").reset_index(drop=True)
    gap = je["entered_at_utc"].diff().dt.total_seconds()
    keep = ~je["harness_burst_day"] & (gap > 0) & (gap < 3600)
    frame = je.loc[keep, ["bs_month", "document_kind"]].assign(gap=gap[keep])
    out = frame.groupby(["bs_month", "document_kind"])["gap"].median().unstack().reset_index()
    out["fy_month"] = (out["bs_month"] - 4) % 12 + 1
    return out.sort_values("fy_month").drop(columns="fy_month").assign(ledger=ledger)


def run(
    ledgers: list[tuple[str, Context]],
    registry: dict[str, Rule],
    bundle: ModelBundle,
    pre_distinguish: dict[str, dict[Any, Any]],
    resamples: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per ledger and slot rule: recall, lagged new entries and distinguishability; and the matched rule's neighbour
    gaps. `pre_distinguish` holds each ledger's pre-registered distinguishability row for new injected entries."""
    from ledgeraudit.evaluate.replication import _recall_groups, gap_rows, ledger_difference

    rows, gaps = [], []
    for name, c in ledgers:
        inputs = world_inputs(c, registry)
        specs = [dataclasses.replace(s, slot_rule="matched") for s in world_specs(c.cfg) if s.split == "test"]
        with Pool(c.cfg.n_jobs, {"slot": inputs}) as pool:
            built = [f.result() for f in [pool.submit(_build, s, shared="slot") for s in specs]]
        matched = []
        for spec, (frame, injection_log, seg, days, artefacts) in zip(specs, built, strict=True):
            test_log = injection_log[injection_log["split"] == "test"].reset_index(drop=True)
            world = to_eval(spec.name, spec.replicate, frame, test_log, seg, days)
            score_world(world, bundle, registry)
            matched.append(world)
            if artefacts is not None:
                new = set(artefacts.loc[artefacts["new"], "entry_id"])
                stats = distinguishability(artefacts.drop(columns="new"), new, c.cfg.seed)
                gaps.append(gap_rows(artefacts, name))
        main, _amounts = load_test_worlds(c, registry, bundle, reuse_scores=False)
        recorded = set(c.clean["journal_entries"]["entry_id"])
        groups = {rule: _recall_groups(ws) for rule, ws in zip(RULES, (main, matched), strict=True)}
        for rule, stat in zip(RULES, (pre_distinguish[name], stats), strict=True):
            row: dict[str, Any] = {"ledger": name, "slot_rule": rule}
            for measure in ("framework recall, all violations", "framework recall, subtle types V24-V30"):
                diff = ledger_difference(groups[RULES[0]][measure], groups[rule][measure], resamples, seed)
                key = "subtle_recall" if "subtle" in measure else "framework_recall"
                row[key] = diff["second_ledger"]
                row[f"{key}_ci_low"], row[f"{key}_ci_high"] = diff["second_ci_low"], diff["second_ci_high"]
                if rule != RULES[0]:
                    row[f"{key}_difference"] = diff["difference"]
                    row[f"{key}_difference_ci_low"] = diff["difference_ci_low"]
                    row[f"{key}_difference_ci_high"] = diff["difference_ci_high"]
            row["new_entries"], row["new_entries_entered_next_day"] = _lagged(
                main if rule == RULES[0] else matched, recorded
            )
            row["distinguish_delta_auc"] = stat["delta_auc"]
            row["distinguish_delta_ci_low"] = stat["delta_ci_low"]
            row["distinguish_delta_ci_high"] = stat["delta_ci_high"]
            row["distinguish_auc_artefacts_only"] = stat["auc_artefacts_only"]
            rows.append(row)
        log.info("slot check: %s done", name)
    return pd.DataFrame(rows), pd.concat(gaps, ignore_index=True)


def pace(ledgers: list[tuple[str, Context]]) -> pd.DataFrame:
    frame = pd.concat([monthly_gaps(c, name) for name, c in ledgers], ignore_index=True)
    return frame[["ledger", "bs_month", *[k for k in frame.columns if k not in ("ledger", "bs_month")]]]
