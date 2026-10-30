"""Inject one split of one world: contemporaneous violations, sealing, the auditor's checkpoints, then the
after-the-fact audit tampers. Returns the sealed world, the checkpoints and the injection log."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ledgeraudit.config import Config, derive_seed
from ledgeraudit.inject.base import Plan, Record, TrainModel
from ledgeraudit.inject.carriers import build_pools
from ledgeraudit.inject.catalogue import CODES, ViolationType, by_code
from ledgeraudit.inject.ops import World, seal
from ledgeraudit.inject.rechain import rechain_from
from ledgeraudit.layer2.integrity import checkpoints

log = logging.getLogger(__name__)
Tables = dict[str, pd.DataFrame]


@dataclass(frozen=True)
class WorldSpec:
    """Which split to inject, at what rate and magnitude scale, with which seed."""

    name: str
    split: str
    replicate: int
    rate: float
    scale: float
    seed: int
    only: tuple[str, ...] | None = None


def world_specs(cfg: Config) -> list[WorldSpec]:
    """The worlds of the main analysis: clean, train, validation and the test replicates, each with its own seed."""
    rate = float(cfg["injection"]["rate"])
    specs = [
        WorldSpec("clean", "none", 0, 0.0, 1.0, derive_seed(cfg.seed, "world", "clean")),
        WorldSpec("train", "train", 0, rate, 1.0, derive_seed(cfg.seed, "world", "train")),
        WorldSpec("validation", "validation", 0, rate, 1.0, derive_seed(cfg.seed, "world", "validation")),
    ]
    for r in range(1, int(cfg["injection"]["test_replicates"]) + 1):
        specs.append(WorldSpec(f"test-r{r:02d}", "test", r, rate, 1.0, derive_seed(cfg.seed, "world", "test", r)))
    return specs


def type_counts(n_entries: int, rate: float, only: tuple[str, ...] | None = None) -> dict[str, int]:
    """Roughly equal numbers per type adding up to rate x entries; V19 splits between its two variants."""
    codes = list(only or CODES)
    total = round(rate * n_entries)
    base, extra = divmod(total, len(codes))
    return {code: base + (1 if i < extra else 0) for i, code in enumerate(codes)}


def _plans_for(
    vtype: ViolationType,
    count: int,
    spec: WorldSpec,
    pools: dict[str, pd.DataFrame],
    model: TrainModel,
    used: set[str],
    dates: tuple[pd.Timestamp, pd.Timestamp],
) -> Plan:
    return Plan(vtype.code, spec.split, count, pools[vtype.pool], model, spec.scale, used, dates)


def inject_world(
    base: Tables, spec: WorldSpec, split_entries: pd.DataFrame, model: TrainModel
) -> tuple[World, pd.DataFrame, pd.DataFrame]:
    """Returns the sealed, tampered world, the auditor's checkpoints and the injection log."""
    started = time.perf_counter()
    entries = set(split_entries["entry_id"])
    dates = (split_entries["business_date_ad"].min(), split_entries["business_date_ad"].max())
    pools = build_pools(base, entries)
    counts = type_counts(len(entries), spec.rate, spec.only)
    world = World(dict(base))
    used: set[str] = set()
    records: list[Record] = []
    phases: dict[str, list[tuple[ViolationType, int]]] = {
        "contemporaneous": [],
        "tamper_rehash": [],
        "tamper_naive": [],
    }
    for code, count in counts.items():
        variants = by_code(code)
        shares = np.array_split(np.arange(count), len(variants))
        for vtype, share in zip(variants, shares, strict=True):
            phases[vtype.phase].append((vtype, len(share)))

    def run(items: list[tuple[ViolationType, int]], w: World) -> World:
        for vtype, count in items:
            if count == 0:
                continue
            rng = np.random.default_rng(derive_seed(spec.seed, spec.name, vtype.code, vtype.phase))
            plan = _plans_for(vtype, count, spec, pools, model, used, dates)
            w, recs = vtype.injector(w, rng, plan)
            for r in recs:
                r["target_layer"], r["rule_id"] = vtype.target_layer, vtype.rule_id
                r["expected_rules"] = sorted(vtype.expected_rules)
                r["phase"] = vtype.phase
            records.extend(recs)
        return w

    world = seal(run(phases["contemporaneous"], world))
    anchors = checkpoints(world["audit_events"])
    world = run(phases["tamper_rehash"], world)
    events = world["audit_events"].reset_index(drop=True)
    dirty = np.flatnonzero(events["event_id"].isin(world.pending.dirty_event_ids).to_numpy())
    if len(dirty):
        world["audit_events"] = rechain_from(events, int(dirty[0]))
    world.pending.dirty_event_ids = set()
    world = run(phases["tamper_naive"], world)
    injection_log = injection_frame(records, spec)
    log.info("world %s: %d injections in %.1fs", spec.name, len(injection_log), time.perf_counter() - started)
    return world, anchors, injection_log


def injection_frame(records: list[Record], spec: WorldSpec) -> pd.DataFrame:
    rows = []
    counters: dict[str, int] = {}
    for r in records:
        counters[r["violation_type"]] = counters.get(r["violation_type"], 0) + 1
        rows.append(
            {
                "injection_id": f"{spec.name}-{r['violation_type']}-{counters[r['violation_type']]:03d}",
                "world": spec.name,
                "replicate": spec.replicate,
                "split": spec.split,
                "seed": spec.seed,
                "rate": spec.rate,
                "scale": spec.scale,
                "violation_type": r["violation_type"],
                "variant": r["variant"],
                "target_layer": r["target_layer"],
                "rule_id": r["rule_id"],
                "expected_rules": r["expected_rules"],
                "phase": r["phase"],
                "entries": r["entries"],
                "documents": r["documents"],
                "lines": r["lines"],
                "movements": r["movements"],
                "payments": r["payments"],
                "audit_events": r["audit_events"],
                "parameters": r["parameters"],
                "magnitude_paisa": r["magnitude_paisa"],
                "magnitude_npr": f"{r['magnitude_paisa'] // 100}.{r['magnitude_paisa'] % 100:02d}",
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(
            columns=[
                "injection_id",
                "world",
                "replicate",
                "split",
                "seed",
                "rate",
                "scale",
                "violation_type",
                "variant",
                "target_layer",
                "rule_id",
                "expected_rules",
                "phase",
                "entries",
                "documents",
                "lines",
                "movements",
                "payments",
                "audit_events",
                "parameters",
                "magnitude_paisa",
                "magnitude_npr",
            ]
        )
    return frame


def write_log(injection_log: pd.DataFrame, directory: Path, name: str) -> None:
    """`name`.parquet (parameters as JSON) and `name`.csv (every list column as JSON) in `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    flat = injection_log.copy()
    flat["parameters"] = flat["parameters"].map(lambda p: json.dumps(p, sort_keys=True, default=str))
    flat.to_parquet(directory / f"{name}.parquet", index=False)
    csv = flat.copy()
    for col in ("expected_rules", "entries", "documents", "lines", "movements", "payments", "audit_events"):
        csv[col] = csv[col].map(lambda v: json.dumps(list(v)))
    csv.to_csv(directory / f"{name}.csv", index=False)


def entry_labels(log_frame: pd.DataFrame) -> pd.DataFrame:
    """entry_id -> positive, with every violation type touching it (an entry is positive if any injection
    touches it or its document)."""
    if log_frame.empty:
        return pd.DataFrame(columns=["entry_id", "violation_types", "injection_ids"])
    exploded = log_frame[["injection_id", "violation_type", "entries"]].explode("entries").dropna(subset=["entries"])
    exploded = exploded[exploded["entries"] != ""]
    grouped = exploded.groupby("entries").agg(
        violation_types=("violation_type", lambda s: sorted(set(s))), injection_ids=("injection_id", list)
    )
    return grouped.reset_index(names="entry_id")
