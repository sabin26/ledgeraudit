"""The blind-injection test (docs/blind_test_protocol.md): violation types designed by someone who has not seen the
rules, the analytics or the features, injected into fresh test replicates and checked by the frozen framework.

Fixed before any type was designed: the blind types alone, together, at the main injection rate, into
`test_replicates` new test-split worlds with their own seeds (train and validation are not re-injected, so the
frozen model never sees them); the trained bundle of the reported run, unchanged; violation-level recall per type
as in the main analysis, with day-level checkpoint credit only for types that tamper with the audit trail after
the checkpoints are taken.
"""

from __future__ import annotations

import logging
from collections import Counter

import numpy as np
import pandas as pd

from ledgeraudit.config import Config, derive_seed
from ledgeraudit.context import Context
from ledgeraudit.evaluate.detectors import EvalWorld, decision_rules, violation_detected
from ledgeraudit.evaluate.metrics import replicate_bootstrap
from ledgeraudit.features.build import FLAG_PREFIX
from ledgeraudit.inject import catalogue
from ledgeraudit.inject.pipeline import WorldSpec
from ledgeraudit.registry import Rule

log = logging.getLogger(__name__)
# (column prefix, detector flag, includes Layer 2)
DETECTORS = (("framework", "framework", True), ("l1_l2", "L1+L2", True), ("l3", "L3 (framework model at tau)", False))
CHECKPOINT = "L2-AT-02 (checkpoint day)"


def blind_codes() -> tuple[str, ...]:
    return tuple(dict.fromkeys(v.code for v in catalogue.BLIND))


def blind_specs(cfg: Config, codes: tuple[str, ...]) -> list[WorldSpec]:
    """The blind test worlds: the test split, the main injection rate, seeds of their own."""
    rate = float(cfg["injection"]["rate"])
    return [
        WorldSpec(f"blind-test-r{r:02d}", "test", r, rate, 1.0, derive_seed(cfg.seed, "world", "blind", r), only=codes)
        for r in range(1, int(cfg["injection"]["test_replicates"]) + 1)
    ]


def _localised(world: EvalWorld) -> np.ndarray:
    """Per injection: the type tampers after the checkpoints and a checkpoint finding lists a touched entry."""
    tamper = (world.log["phase"] != "contemporaneous").to_numpy(dtype=bool)
    listed = np.array([bool(set(e) & world.segment_entries) for e in world.log["entries"]], dtype=bool)
    return tamper & listed


def detected(world: EvalWorld, flags: np.ndarray, *, uses_layer2: bool) -> np.ndarray:
    """Per injection: a touched entry is flagged or, for detectors that include Layer 2, the injection is
    localised to its day by a checkpoint finding (as V18-V20 are in the main analysis)."""
    hits = violation_detected(world, flags, uses_layer2=False)
    return hits | _localised(world) if uses_layer2 else hits


def recall_table(worlds: list[EvalWorld], resamples: int, seed: int) -> pd.DataFrame:
    """Per blind type and over all of them: violation-level recall of the framework, Layers 1 + 2 and Layer 3 at
    tau (mean over replicates, replicate-stratified bootstrap CI), and the share found only through Layer 3."""
    hits = {name: [detected(w, w.flags[flag], uses_layer2=l2) for w in worlds] for name, flag, l2 in DETECTORS}
    codes = list(dict.fromkeys(pd.concat([w.log["violation_type"] for w in worlds])))
    rows = []
    for code in [*codes, None]:
        masks = [
            (w.log["violation_type"] == code).to_numpy() if code else np.ones(len(w.log), dtype=bool) for w in worlds
        ]
        row: dict[str, object] = {
            "violation_type": code or "all blind types",
            "name": catalogue.by_code(code)[0].name if code else "",
            "violations": int(sum(m.sum() for m in masks)),
        }
        for name, _, _ in DETECTORS:
            ci = replicate_bootstrap(
                [h[m].astype(float) for h, m in zip(hits[name], masks, strict=True)], np.mean, resamples, seed
            )
            row |= {f"{name}_recall": ci["mean"], f"{name}_ci_low": ci["ci_low"], f"{name}_ci_high": ci["ci_high"]}
        only = np.concatenate([(f & ~r)[m] for f, r, m in zip(hits["framework"], hits["l1_l2"], masks, strict=True)])
        row["found_only_through_layer3"] = float(only.mean()) if len(only) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def drivers(
    worlds: list[EvalWorld],
    shap_values: list[np.ndarray],
    columns: list[str],
    tau: float,
    registry: dict[str, Rule],
    top: int = 5,
) -> pd.DataFrame:
    """Per blind type: the decision rules that fired on a touched entry of the violations the framework catches,
    and the features most often among the top 3 |SHAP| contributions of the most probable touched entry of the
    violations Layer 3 catches. `share` is over the caught violations of that kind."""
    from ledgeraudit.explain.shap_analysis import readable

    l1, l2 = decision_rules(registry)
    rules = [*l1, *l2]
    counts: dict[tuple[str, str], Counter[str]] = {}
    caught: Counter[tuple[str, str]] = Counter()
    for w, values in zip(worlds, shap_values, strict=True):
        position = {e: i for i, e in enumerate(w.frame.index)}
        framework = detected(w, w.flags["framework"], uses_layer2=True)
        localised = _localised(w)
        p = w.scores["xgboost_integrated"]
        fired = {r: w.frame[f"{FLAG_PREFIX}{r}"].to_numpy() > 0 for r in rules if f"{FLAG_PREFIX}{r}" in w.frame}
        for i, (code, entries) in enumerate(zip(w.log["violation_type"], w.log["entries"], strict=True)):
            idx = [position[e] for e in entries if e in position]
            if framework[i]:
                key = (code, "decision rule")
                caught[key] += 1
                cited = {r for r, f in fired.items() if f[idx].any()} | ({CHECKPOINT} if localised[i] else set())
                counts.setdefault(key, Counter()).update(cited)
            above = [j for j in idx if p[j] >= tau]
            if above:
                key = (code, "top-3 SHAP feature")
                caught[key] += 1
                row = values[max(above, key=lambda j: p[j])]
                counts.setdefault(key, Counter()).update(
                    columns[j] for j in np.argsort(-np.abs(row), kind="stable")[:3]
                )
    out = []
    for (code, evidence), n in sorted(caught.items()):
        ranked = sorted(counts.get((code, evidence), Counter()).items(), key=lambda kv: (-kv[1], kv[0]))[:top]
        for driver, k in ranked:
            if evidence == "decision rule":
                description = registry[driver].title if driver in registry else "checkpoint localises the day"
            else:
                description = readable(driver)
            out.append(
                {
                    "violation_type": code,
                    "evidence": evidence,
                    "driver": driver,
                    "description": description,
                    "caught": n,
                    "share": k / n,
                }
            )
    return pd.DataFrame(out, columns=["violation_type", "evidence", "driver", "description", "caught", "share"])


def run(ctx: Context) -> None:
    codes = blind_codes()
    if not codes:
        log.info("blind: no blind types are registered (docs/blind_test_protocol.md); nothing to run")
        return
    from ledgeraudit.evaluate import robustness as rb
    from ledgeraudit.evaluate.detectors import score_world
    from ledgeraudit.evaluate.metrics import confusion
    from ledgeraudit.explain.shap_analysis import contributions
    from ledgeraudit.inject.pipeline import write_log
    from ledgeraudit.models.bundle import load_bundle
    from ledgeraudit.models.data import align
    from ledgeraudit.parallel import Pool
    from ledgeraudit.paths import models_dir
    from ledgeraudit.registry import load_registry
    from ledgeraudit.report.tables import write_table

    registry = load_registry()
    bundle = load_bundle(models_dir(ctx))
    specs = blind_specs(ctx.cfg, codes)
    for spec in specs:
        ctx.run.seeds[f"world/{spec.name}"] = spec.seed
    ctx.run.write_seeds()
    worlds = []
    with Pool(ctx.cfg.n_jobs, {"blind": rb.world_inputs(ctx, registry)}) as pool:
        futures = [pool.submit(rb.build_world, spec, shared="blind") for spec in specs]
        for spec, future in zip(specs, futures, strict=True):
            frame, log_frame, seg, days = future.result()
            test_log = log_frame[log_frame["split"] == "test"].reset_index(drop=True)
            world = EvalWorld(spec.name, spec.replicate, frame, test_log, seg, days)
            score_world(world, bundle, registry)
            worlds.append(world)
    log.info("blind: %d worlds built and scored", len(worlds))
    write_log(pd.concat([w.log for w in worlds], ignore_index=True), ctx.outputs / "injection", "blind_injection_log")
    ev = ctx.cfg["evaluation"]
    recall = recall_table(worlds, int(ev["bootstrap_resamples"]), ctx.run.seed("blind"))
    write_table(
        recall,
        ctx.tables_dir,
        "blind_test_recall",
        f"Blind-injection test: violation-level recall on types designed without sight of the rules, "
        f"{len(worlds)} fresh test replicates, frozen framework; mean over replicates with 95 % replicate-stratified "
        "bootstrap CI",
        digits=3,
    )
    columns = list(bundle.framework.columns)
    shap_values = [
        contributions(bundle.framework.model, align(w.frame, bundle.train_columns)[columns])[0] for w in worlds
    ]
    write_table(
        drivers(worlds, shap_values, columns, bundle.tau, registry),
        ctx.tables_dir,
        "blind_test_drivers",
        "Blind-injection test: decision rules that fired on caught violations, and the features most often among "
        "the top 3 |SHAP| contributions of violations Layer 3 catches (share of caught violations)",
        digits=3,
    )
    conf = [confusion(w.y, w.flags["framework"]) for w in worlds]
    ctx.run.write_metrics(
        "blind",
        {
            "types": list(codes),
            "replicates": len(worlds),
            "injections_per_world": {w.name: len(w.log) for w in worlds},
            "bundle_sha256": bundle.digest,
            "recall": recall.to_dict("records"),
            "framework_entry_precision": float(np.nanmean([c["precision"] for c in conf])),
            "framework_fp_per_1000_negatives": float(np.mean([c["fp_per_1000_negatives"] for c in conf])),
        },
    )
