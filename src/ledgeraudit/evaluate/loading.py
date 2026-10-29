"""The test replicates and the uninjected clean world as evaluation worlds, scored by the model bundle.

The `evaluate` step stores every world's flags and scores in outputs/work/scored/; `explain` and `tableau` reuse
them when the same bundle (same SHA-256) produced them, and score the world themselves otherwise.
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from ledgeraudit.context import Context
from ledgeraudit.evaluate.detectors import EvalWorld, score_world, segment_entries
from ledgeraudit.inject import worlds as worlds_mod
from ledgeraudit.inject.pipeline import world_specs
from ledgeraudit.models.bundle import ModelBundle
from ledgeraudit.models.data import load_features
from ledgeraudit.paths import features_dir, scored_dir, worlds_dir
from ledgeraudit.registry import Rule

log = logging.getLogger(__name__)
FLAG, SCORE, RANK = "flag::", "score::", "rank_score"


def load_test_worlds(
    ctx: Context, registry: dict[str, Rule], bundle: ModelBundle, *, reuse_scores: bool = True
) -> tuple[list[EvalWorld], list[pd.DataFrame]]:
    """The test replicates (their test split only) and, per replicate, each entry's BS month and amount for the
    sampling baseline."""
    out, amounts = [], []
    for spec in world_specs(ctx.cfg):
        if spec.split != "test":
            continue
        directory = worlds_dir(ctx) / spec.name
        frame = load_features(features_dir(ctx), spec.name)
        frame = frame[frame["split"] == "test"]
        log_frame = worlds_mod.load_frame(directory, "injection_log")
        log_frame = log_frame[log_frame["split"] == "test"].reset_index(drop=True)
        seg, days = segment_entries(worlds_mod.load_frame(directory, "findings"))
        tables = worlds_mod.load_tables(ctx.tagged, directory)
        je = tables["journal_entries"].set_index("entry_id")
        paisa = je.loc[frame.index, "debit_total"].to_numpy(dtype="int64")
        world = EvalWorld(spec.name, spec.replicate, frame, log_frame, seg, days, amount_paisa=paisa)
        _score(ctx, world, registry, bundle, reuse_scores)
        out.append(world)
        amounts.append(
            pd.DataFrame({"entry_id": frame.index, "month": frame["fy_month_meta"].to_numpy(), "amount": paisa})
        )
    return out, amounts


def load_clean_world(
    ctx: Context, registry: dict[str, Rule], bundle: ModelBundle, *, reuse_scores: bool = True
) -> EvalWorld:
    """The uninjected world's test split: every flag on it is a false positive."""
    frame = load_features(features_dir(ctx), "clean")
    frame = frame[frame["split"] == "test"]
    seg, days = segment_entries(worlds_mod.load_frame(worlds_dir(ctx) / "clean", "findings"))
    empty = pd.DataFrame(
        {
            "violation_type": pd.Series(dtype="str"),
            "entries": pd.Series(dtype="object"),
            "target_layer": pd.Series(dtype="str"),
        }
    )
    je = ctx.tagged["journal_entries"].set_index("entry_id")
    paisa = je.loc[frame.index, "debit_total"].to_numpy(dtype="int64")
    world = EvalWorld("clean", 0, frame, empty, seg, days, amount_paisa=paisa)
    _score(ctx, world, registry, bundle, reuse_scores)
    return world


def save_scores(ctx: Context, worlds: list[EvalWorld], bundle: ModelBundle) -> None:
    """Store each world's flags, scores and review order with the digest of the bundle that produced them."""
    directory = scored_dir(ctx)
    for w in worlds:
        assert w.rank_score is not None
        columns = {f"{FLAG}{k}": v for k, v in w.flags.items()} | {f"{SCORE}{k}": v for k, v in w.scores.items()}
        frame = pd.DataFrame(columns | {RANK: w.rank_score}, index=w.frame.index)
        frame.to_parquet(directory / f"{w.name}.parquet")
    record = {"bundle_sha256": bundle.digest, "worlds": sorted(w.name for w in worlds)}
    (directory / "scored.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _score(ctx: Context, world: EvalWorld, registry: dict[str, Rule], bundle: ModelBundle, reuse: bool) -> None:
    directory = scored_dir(ctx)
    record_path = directory / "scored.json"
    if reuse and bundle.digest and record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        path = directory / f"{world.name}.parquet"
        if record.get("bundle_sha256") == bundle.digest and world.name in record.get("worlds", []) and path.exists():
            stored = pd.read_parquet(path)
            if stored.index.equals(world.frame.index):
                for column in stored.columns:
                    # Parquet keeps each array's dtype (float32 model outputs stay float32).
                    if column.startswith(FLAG):
                        world.flags[column[len(FLAG) :]] = stored[column].to_numpy()
                    elif column.startswith(SCORE):
                        world.scores[column[len(SCORE) :]] = stored[column].to_numpy()
                world.rank_score = stored[RANK].to_numpy()
                return
    score_world(world, bundle, registry)
