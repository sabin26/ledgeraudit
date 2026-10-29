"""Process worlds end to end: inject, seal, checkpoint, tamper, then run Layers 1 and 2.

Worlds are not kept in memory (the audit trail alone is about 330 MB): each world's labels, findings and the
non-audit tables it changed are written to `outputs/work/worlds/<name>/` and the world is discarded.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ledgeraudit.inject.base import TrainModel
from ledgeraudit.inject.ops import World
from ledgeraudit.inject.pipeline import WorldSpec, entry_labels, inject_world, injection_frame
from ledgeraudit.layer1.base import LedgerView
from ledgeraudit.layer1.engine import run_layer1
from ledgeraudit.layer2.analytics import Reference, build_reference
from ledgeraudit.layer2.engine import run_layer2
from ledgeraudit.layer2.integrity import checkpoints
from ledgeraudit.registry import Rule

log = logging.getLogger(__name__)
Tables = dict[str, pd.DataFrame]


@dataclass
class WorldResult:
    spec: WorldSpec
    injection_log: pd.DataFrame
    labels: pd.DataFrame
    findings: pd.DataFrame
    coverage: pd.DataFrame
    new_entries: pd.DataFrame
    changed: dict[str, pd.DataFrame]
    seconds: float
    world: World | None = None


def detect(
    world: Tables,
    registry: dict[str, Rule],
    reference: Reference,
    anchors: pd.DataFrame,
    population: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    l1 = run_layer1(world, registry)
    l2 = run_layer2(world, registry, reference, anchors, population)
    return pd.concat([l1.findings, l2.findings], ignore_index=True), pd.concat(
        [l1.coverage, l2.coverage], ignore_index=True
    )


def make_world(
    base: Tables, spec: WorldSpec, split_entries: pd.DataFrame, model: TrainModel
) -> tuple[World, pd.DataFrame, pd.DataFrame]:
    if spec.rate <= 0:
        world = World(dict(base))
        return world, checkpoints(world["audit_events"]), injection_frame([], spec)
    return inject_world(base, spec, split_entries, model)


def process(
    base: Tables,
    spec: WorldSpec,
    split_entries: pd.DataFrame,
    model: TrainModel,
    registry: dict[str, Rule],
    reference: Reference | None,
    clean_population: set[str],
    train_entries: set[str],
    keep_world: bool = False,
) -> tuple[WorldResult, Reference]:
    started = time.perf_counter()
    world, anchors, injection_log = make_world(base, spec, split_entries, model)
    new_entries = pd.DataFrame(
        {"entry_id": list(world.pending.new_entries), "split": list(world.pending.new_entries.values())}
    )
    population = clean_population | set(new_entries["entry_id"])
    if reference is None:
        reference = build_reference(
            LedgerView(world),
            train_entries | (set(new_entries["entry_id"]) if spec.split == "train" else set()),
            registry,
        )
    findings, coverage = detect(world, registry, reference, anchors, population)
    changed = {name: frame for name, frame in world.items() if name != "audit_events" and frame is not base.get(name)}
    result = WorldResult(
        spec,
        injection_log,
        entry_labels(injection_log),
        findings,
        coverage,
        new_entries,
        changed,
        round(time.perf_counter() - started, 2),
        world if keep_world else None,
    )
    log.info(
        "world %s processed in %.1fs: %d injections, %d findings",
        spec.name,
        result.seconds,
        len(injection_log),
        len(findings),
    )
    return result, reference


def save(result: WorldResult, directory: Path) -> None:
    if directory.exists():
        shutil.rmtree(directory)
    (directory / "tables").mkdir(parents=True)
    log_frame = result.injection_log.copy()
    log_frame["parameters"] = log_frame["parameters"].map(lambda p: json.dumps(p, sort_keys=True, default=str))
    log_frame.to_parquet(directory / "injection_log.parquet", index=False)
    result.labels.to_parquet(directory / "labels.parquet", index=False)
    result.findings.to_parquet(directory / "findings.parquet", index=False)
    result.coverage.to_parquet(directory / "coverage.parquet", index=False)
    result.new_entries.to_parquet(directory / "new_entries.parquet", index=False)
    for name, frame in result.changed.items():
        frame.to_parquet(directory / "tables" / f"{name}.parquet", index=False)
    meta = {
        "name": result.spec.name,
        "split": result.spec.split,
        "replicate": result.spec.replicate,
        "rate": result.spec.rate,
        "scale": result.spec.scale,
        "seed": result.spec.seed,
        "seconds": result.seconds,
        "changed_tables": sorted(result.changed),
    }
    (directory / "world.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def load_tables(base: Tables, directory: Path) -> Tables:
    """The world's tables: the base with every changed table replaced (the audit trail is not stored)."""
    tables = dict(base)
    for path in sorted((directory / "tables").glob("*.parquet")):
        tables[path.stem] = pd.read_parquet(path)
    return tables


def load_frame(directory: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(directory / f"{name}.parquet")
