"""Step `inject`: the injected worlds, the injection log and catalogue, and the distinguishability test."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ledgeraudit.context import Context
from ledgeraudit.inject.base import TrainModel
from ledgeraudit.inject.pipeline import WorldSpec, world_specs
from ledgeraudit.layer2.analytics import Reference
from ledgeraudit.parallel import Pool
from ledgeraudit.paths import worlds_dir
from ledgeraudit.registry import Rule
from ledgeraudit.report.tables import write_table


@dataclass
class InjectInputs:
    """What every world needs, sent once to each worker process."""

    base: dict[str, pd.DataFrame]
    splits: pd.DataFrame
    model: TrainModel
    registry: dict[str, Rule]
    reference: Reference
    clean_population: set[str]
    train_entries: set[str]
    vocabulary: set[str]
    seed: int


def build_world(
    inputs: InjectInputs, spec: WorldSpec, directory: Path
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Inject, detect and save one world; for train and test replicate 1 also run the distinguishability test.
    Returns the injection log, the timing row and the distinguishability rows."""
    from ledgeraudit.inject import worlds
    from ledgeraudit.inject.distinguish import artefact_features, distinguishability

    splits = inputs.splits
    split_entries = (
        splits[splits["split"] == spec.split] if spec.split in ("train", "validation", "test") else splits.iloc[0:0]
    )
    result, _ = worlds.process(
        inputs.base,
        spec,
        split_entries,
        inputs.model,
        inputs.registry,
        inputs.reference,
        inputs.clean_population,
        inputs.train_entries,
        keep_world=spec.name in ("train", "test-r01"),
    )
    worlds.save(result, directory)
    timing = {"world": spec.name, "seconds": result.seconds, "injections": len(result.injection_log)}
    distinguish_rows = []
    if result.world is not None:
        entries = set(split_entries["entry_id"]) | set(result.new_entries["entry_id"])
        feats = artefact_features(result.world, entries, inputs.vocabulary)
        positives = set(result.labels["entry_id"])
        new = set(result.new_entries["entry_id"])
        for subset, pos, frame in (
            ("all injected entries", positives, feats),
            ("new injected entries only", new, feats[~feats["entry_id"].isin(positives - new)]),
        ):
            stats = distinguishability(frame, pos, inputs.seed)
            distinguish_rows.append({"world": spec.name, "comparison": subset} | stats)
    return result.injection_log, timing, distinguish_rows


def inject_inputs(ctx: Context) -> InjectInputs:
    """The recorded ledger, its splits and everything estimated from its train months, for building worlds."""
    from ledgeraudit.inject.base import fit_train_model
    from ledgeraudit.layer1.base import LedgerView
    from ledgeraudit.layer2.analytics import build_reference
    from ledgeraudit.registry import load_registry

    registry = load_registry()
    train_entries = ctx.train_entries
    return InjectInputs(
        base=ctx.tagged,
        splits=ctx.splits,
        model=fit_train_model(ctx.tagged, train_entries),
        registry=registry,
        # Layer 2 reference statistics (materiality, NSA 520 expectations, pair rarity) from the recorded train
        # months, before any injection, applied unchanged to every world.
        reference=build_reference(LedgerView(ctx.tagged), train_entries, registry),
        clean_population=set(ctx.clean["journal_entries"]["entry_id"]),
        train_entries=train_entries,
        vocabulary=set(
            ctx.tagged["journal_lines"].loc[ctx.tagged["journal_lines"]["entry_id"].isin(train_entries), "description"]
        ),
        seed=ctx.cfg.seed,
    )


def build_worlds(
    ctx: Context, specs: list[WorldSpec], inputs: InjectInputs
) -> tuple[list[pd.DataFrame], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build the worlds of `specs` in `n_jobs` worker processes (train first, as it takes longest); returns their
    injection logs, timing rows and distinguishability rows."""
    ordered = [s for s in specs if s.split == "train"] + [s for s in specs if s.split != "train"]
    logs, timings, distinguish_rows = [], [], []
    with Pool(ctx.cfg.n_jobs, {"inject": inputs}) as pool:
        futures = [pool.submit(build_world, spec, worlds_dir(ctx) / spec.name, shared="inject") for spec in ordered]
        for future in futures:
            injection, timing, rows = future.result()
            logs.append(injection)
            timings.append(timing)
            distinguish_rows += rows
    return logs, timings, distinguish_rows


def inject(ctx: Context) -> None:
    """Inject violations into the train, validation and test-replicate worlds, run Layers 1 and 2 on each,
    and test that injected entries are not distinguishable from real ones on artefact columns. Worlds are built
    in `n_jobs` worker processes; each depends only on the recorded ledger and its own seed."""
    from ledgeraudit.inject.catalogue import CATALOGUE
    from ledgeraudit.report.figures import CATEGORICAL, new_figure, save_figure

    specs = world_specs(ctx.cfg)
    for spec in specs:
        ctx.run.seeds[f"world/{spec.name}"] = spec.seed
    ctx.run.write_seeds()
    logs, timings, distinguish_rows = build_worlds(ctx, specs, inject_inputs(ctx))
    injection_log = pd.concat(logs, ignore_index=True)
    out = ctx.outputs / "injection"
    out.mkdir(parents=True, exist_ok=True)
    flat = injection_log.copy()
    flat["parameters"] = flat["parameters"].map(lambda p: json.dumps(p, sort_keys=True, default=str))
    flat.to_parquet(out / "injection_log.parquet", index=False)
    csv = flat.copy()
    for col in ("expected_rules", "entries", "documents", "lines", "movements", "payments", "audit_events"):
        csv[col] = csv[col].map(lambda v: json.dumps(list(v)))
    csv.to_csv(out / "injection_log.csv", index=False)
    catalogue = pd.DataFrame(
        [
            {
                "type": v.code,
                "name": v.name,
                "target_layer": v.target_layer,
                "violated_rule": v.rule_id or "none (designed to evade every rule)",
                "rules_it_may_trigger": ", ".join(sorted(v.expected_rules)) or "none",
                "phase": v.phase,
                "carrier_pool": v.pool,
            }
            for v in CATALOGUE
        ]
    )
    variants = injection_log.groupby("violation_type")["variant"].agg(lambda s: "; ".join(sorted(set(s))))
    catalogue["variants_injected"] = catalogue["type"].map(variants).fillna("")
    write_table(
        catalogue,
        ctx.tables_dir,
        "violation_catalogue",
        "Violation catalogue: target layer, violated rule, rules each type may trigger, injected variants",
    )
    composition = injection_log.pivot_table(
        index="violation_type", columns="split", values="injection_id", aggfunc="count", fill_value=0
    ).reset_index()
    test_logs = injection_log[injection_log["split"] == "test"]
    composition["test_per_replicate_mean"] = (
        composition["violation_type"]
        .map(test_logs.groupby("violation_type").size() / max(test_logs["replicate"].nunique(), 1))
        .round(1)
    )
    write_table(
        composition,
        ctx.tables_dir,
        "injection_composition",
        "Injected violations per type and split (test summed over replicates)",
        digits=1,
    )
    fig, ax = new_figure(10, 3.6)
    pivot = composition.set_index("violation_type")
    x = range(len(pivot))
    bottom = pd.Series(0.0, index=pivot.index)
    for i, split_name in enumerate(["train", "validation", "test"]):
        if split_name in pivot:
            ax.bar(
                x,
                pivot[split_name],
                bottom=bottom,
                width=0.7,
                color=CATEGORICAL[i],
                label=split_name,
                edgecolor="#fcfcfb",
                linewidth=0.8,
            )
            bottom += pivot[split_name]
    ax.set_xticks(list(x), pivot.index, rotation=90)
    ax.set_ylabel("Injected violations")
    ax.legend(ncols=3, loc="upper right")
    ax.set_title("Injected violations by type and split", loc="left")
    save_figure(
        fig,
        ctx.figures_dir,
        "injection_composition",
        "Composition of injected violations by type and split (test: 10 replicates summed). "
        "Source: injection log, hybrid dataset.",
        ctx.run.figures_dir(),
    )
    write_table(
        pd.DataFrame(distinguish_rows),
        ctx.tables_dir,
        "distinguishability",
        "Distinguishability test: cross-validated ROC-AUC of a classifier on artefact columns only "
        "(chance = 0.5), with bootstrap 95 % CI",
        digits=3,
    )
    write_table(
        pd.DataFrame(timings),
        ctx.tables_dir,
        "world_timings",
        "Seconds to build and check each world",
        digits=1,
    )
    ctx.run.write_metrics(
        "inject",
        {
            "injections_per_world": dict(
                zip([t["world"] for t in timings], [t["injections"] for t in timings], strict=True)
            ),
            "distinguishability": distinguish_rows,
            "test_instances_per_type": test_logs.groupby("violation_type").size().to_dict(),
        },
    )
