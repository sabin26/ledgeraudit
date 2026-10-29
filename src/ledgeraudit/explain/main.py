"""The `explain` step: SHAP (global, local, stability, fidelity), transparent vs opaque outputs and the H2 rubric,
and the false-positive analysis on the uninjected clean world."""

from __future__ import annotations

import logging
import pickle
from typing import Any

import numpy as np
import pandas as pd

from ledgeraudit.config import PROJECT_ROOT
from ledgeraudit.context import Context
from ledgeraudit.evaluate.detectors import EvalWorld, decision_rules
from ledgeraudit.explain import exploratory as hx
from ledgeraudit.explain import shap_analysis as sa
from ledgeraudit.explain.outputs import NO_PARTICIPANTS, entry_criteria, l3_findings, opaque, rubric, transparent
from ledgeraudit.inject import worlds as worlds_mod
from ledgeraudit.inject.catalogue import SUBTLE
from ledgeraudit.models.data import align, load_features
from ledgeraudit.models.train import probability_interval
from ledgeraudit.registry import Rule, load_registry
from ledgeraudit.report import explain_figures as figs
from ledgeraudit.report.tables import write_table

log = logging.getLogger(__name__)
SIMULATOR_ARTEFACT_FEATURES = (
    "_has_burst",
    "kind_",
    "fy_month",
    "days_to_month_end",
    "manual_entry",
    "branch_",
)


def run(ctx: Context) -> None:
    from ledgeraudit.evaluate.main import _clean_world, _test_worlds
    from ledgeraudit.steps import features_dir, models_dir, worlds_dir

    registry = load_registry()
    with open(models_dir(ctx) / "trained.pkl", "rb") as handle:
        trained = pickle.load(handle)
    framework = trained["models"]["xgboost_integrated"]
    columns = list(framework.columns)
    tau = float(trained["framework_threshold"].value)
    cfg = ctx.cfg["explain"]
    worlds, _ = _test_worlds(ctx, registry, trained)
    x_all = pd.concat([align(w.frame, trained["train_columns"])[columns] for w in worlds])
    y_all = np.concatenate([w.y for w in worlds])
    types_all = pd.concat([w.frame["violation_types"] for w in worlds]).to_numpy()
    sample = x_all.sample(n=min(300, len(x_all)), random_state=ctx.run.seed("explain", "check"))
    max_diff = sa.check_against_shap(framework.model, sample)
    values, base = sa.contributions(framework.model, x_all)
    importance = sa.global_importance(values, columns)
    top = importance.head(20).reset_index()
    top.columns = ["feature", "mean_abs_shap"]
    top["label"] = top["feature"].map(sa.readable)
    write_table(
        top,
        ctx.tables_dir,
        "shap_global_importance",
        "Mean |SHAP| (log-odds) of the framework's Layer 3 model, top 20 features, pooled test replicates",
        digits=4,
    )
    figs.shap_summary(values, x_all, columns, ctx)
    p_all = np.concatenate([w.scores["xgboost_integrated"] for w in worlds])
    by_rules = ((x_all["flag_l1_decision"] > 0) | (x_all["flag_l2_decision"] > 0)).to_numpy()
    examples = _examples(y_all, p_all, types_all, tau, by_rules)
    for label, row in examples.items():
        figs.waterfall(values[row], float(base[row]), x_all.iloc[row], columns, label, ctx)
    # Stability across the 10 bootstrap retrains, on one replicate.
    first = worlds[0]
    x_first = align(first.frame, trained["train_columns"])[columns]
    flagged_first = np.flatnonzero(first.scores["xgboost_integrated"] >= tau)[:200]
    stab, taus = sa.stability(
        framework.model,
        sa.base_estimators(framework),
        x_first,
        flagged_first,
        int(cfg["top_k_global"]),
        int(cfg["top_k_local"]),
    )
    write_table(
        pd.DataFrame([stab]),
        ctx.tables_dir,
        "shap_stability",
        "SHAP stability over 10 bootstrap retrains (test replicate 1): Kendall tau of global top-10 rankings and "
        "local top-5 sign agreement on Layer 3-flagged entries",
        digits=4,
    )
    figs.stability_heatmap(taus, ctx)
    # Fidelity: replace the top-k SHAP features with train medians vs k random features.
    train_frame = load_features(features_dir(ctx), "train")
    train_frame = align(train_frame[train_frame["split"] == "train"], trained["train_columns"])
    medians = train_frame[columns].median()
    flagged_all = np.flatnonzero(p_all >= tau)
    rows = flagged_all[: min(500, len(flagged_all))] if len(flagged_all) else np.arange(min(500, len(x_all)))
    fid = sa.fidelity(
        framework.model,
        x_all.iloc[rows],
        medians,
        [int(k) for k in cfg["fidelity_k"]],
        int(cfg["random_k_repeats"]),
        ctx.run.seed("explain", "fidelity"),
    )
    write_table(
        fid,
        ctx.tables_dir,
        "shap_fidelity",
        "Explanation fidelity: mean drop in log-odds when the top-k SHAP features are set to train medians vs k "
        "random features (Layer 3-flagged test entries)",
        digits=4,
    )
    figs.fidelity_curve(fid, ctx)
    # Transparent vs opaque outputs from identical predictions.
    t_parts, o_parts, flagged_set, known, ys, cal, raw = [], [], set(), set(), [], [], []
    shap_by_world, findings_by_world, rule_flagged = [], [], set()
    for w in worlds:
        x_w = align(w.frame, trained["train_columns"])[columns]
        p = w.scores["xgboost_integrated"]
        low, high = probability_interval(framework, align(w.frame, trained["train_columns"]))
        v, _ = sa.contributions(framework.model, x_w)
        findings = worlds_mod.load_frame(worlds_dir(ctx) / w.name, "findings")
        model_f = l3_findings(w.frame, p >= tau, p, low, high, v, columns, tau, _amounts(w))
        flagged = set(w.frame.index[w.flags["framework"]])
        t_parts.append(transparent(findings, model_f, flagged).assign(world=w.name))
        raw_score = framework.model.predict_proba(x_w)[:, 1]
        o_parts.append(
            opaque(w.frame.index[w.flags["framework"]], raw_score[w.flags["framework"]]).assign(world=w.name)
        )
        flagged_set |= {f"{w.name}:{e}" for e in flagged}
        known |= {f"{w.name}:{e}" for e in w.frame.index}
        rule_flagged |= {f"{w.name}:{e}" for e in w.frame.index[w.flags["L1+L2"]]}
        shap_by_world.append(v)
        findings_by_world.append(findings)
        ys.append(w.y)
        cal.append(p)
        raw.append(raw_score)
    t_out = pd.concat(t_parts, ignore_index=True)
    o_out = pd.concat(o_parts, ignore_index=True)
    t_keyed = t_out.assign(entry_id=t_out["world"] + ":" + t_out["entry_id"])
    criteria = entry_criteria(t_keyed, flagged_set, registry, ctx.cfg.sources_dir, PROJECT_ROOT, known)
    scores = rubric(
        t_keyed,
        o_out,
        flagged_set,
        registry,
        ctx.cfg.sources_dir,
        PROJECT_ROOT,
        known,
        np.concatenate(ys),
        np.concatenate(cal),
        np.concatenate(raw),
        stab,
        fid,
        criteria,
    )
    write_table(
        scores,
        ctx.tables_dir,
        "rubric_scores",
        f"H2 rubric: transparent vs opaque outputs built from identical predictions on the 10 test replicates. "
        f"{NO_PARTICIPANTS}",
    )
    exploratory = {
        "mechanism_recovery": hx.mechanism_recovery(worlds, shap_by_world, columns, tau, list(importance.index)),
        "rule_attribution": hx.rule_attribution(worlds, findings_by_world),
        "rubric_conditions": hx.condition_rubric(criteria.assign(rule_flagged=criteria["entry"].isin(rule_flagged))),
    }
    captions = {
        "mechanism_recovery": "for each subtle type, the share of violations caught by Layer 3 whose most probable "
        "entry has a mechanism feature of its injector (fixed from the injector code) as its largest |SHAP| "
        "contribution, among its top 3, and among its top 3 positive ones; against k random features and the global "
        "top 3 (test replicates)",
        "rule_attribution": "for each rule-targeted type, the share of violations caught by the framework whose "
        "transparent output cites the rule the injection violates, or any rule the type may trigger (test "
        "replicates)",
        "rubric_conditions": "H2 criteria for intermediate output conditions built from the same flagged entries, "
        "isolating what rule sources and SHAP contributions add; a flag is explained by its rule finding when a rule "
        f"flagged the entry and only by SHAP when Layer 3 alone did. {NO_PARTICIPANTS}",
    }
    for name, table in exploratory.items():
        write_table(table, ctx.tables_dir, name, hx.LABEL + captions[name], digits=4)
    out_dir = ctx.outputs / "findings"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_out.to_parquet(out_dir / "test_replicates_transparent.parquet", index=False)
    o_out.to_parquet(out_dir / "test_replicates_opaque.parquet", index=False)
    clean = _clean_world(ctx, registry, trained)
    x_clean = align(clean.frame, trained["train_columns"])
    p_clean = clean.scores["xgboost_integrated"]
    low_c, high_c = probability_interval(framework, x_clean)
    v_clean, _ = sa.contributions(framework.model, x_clean[columns])
    clean_l3 = l3_findings(clean.frame, p_clean >= tau, p_clean, low_c, high_c, v_clean, columns, tau, _amounts(clean))
    clean_l3.assign(split="test", in_clean_population=True).to_parquet(
        out_dir / "clean_test_layer3.parquet", index=False
    )
    fp_table, fp_shap = _clean_false_positives(clean, trained, columns, tau, registry)
    write_table(
        fp_table,
        ctx.tables_dir,
        "clean_fp_cases",
        "Uninjected clean world, test split: every framework flag (all false positives), what flagged it, the "
        "other findings on the entry (rules that do not flag on their own) and its three largest positive SHAP "
        "contributions",
        digits=4,
    )
    write_table(
        fp_shap,
        ctx.tables_dir,
        "clean_fp_shap_features",
        "Uninjected clean world: features most often among the five largest positive SHAP contributions of "
        "Layer 3 false positives, and whether each is a simulator or injection-design artefact",
        digits=3,
    )
    write_table(
        _case_studies(ctx),
        ctx.tables_dir,
        "natural_case_studies",
        "Natural findings on the recorded export used as RQ2 case studies (findings, never labels)",
    )
    ctx.run.write_metrics(
        "explain",
        {
            "pred_contribs_vs_shap_max_abs_diff": max_diff,
            "stability": stab,
            "fidelity": fid.to_dict("records"),
            "rubric": scores.to_dict("records"),
            "examples": {k: int(v) for k, v in examples.items()},
            "top_features": top[["feature", "mean_abs_shap"]].to_dict("records"),
            "exploratory": {name: table.to_dict("records") for name, table in exploratory.items()},
        },
    )


def _amounts(world: EvalWorld) -> np.ndarray:
    if world.amount_paisa is None:
        raise ValueError(f"world {world.name} was loaded without its journal amounts")
    return world.amount_paisa


def _examples(y: np.ndarray, p: np.ndarray, types: np.ndarray, tau: float, by_rules: np.ndarray) -> dict[str, int]:
    """Highest-probability true positive, false positive flagged by Layer 3 alone, and subtle violation caught."""
    subtle = np.array([any(t in str(v).split(",") for t in SUBTLE) for v in types])
    out: dict[str, int] = {}
    tp = np.flatnonzero((y == 1) & (p >= tau) & ~subtle)
    fp = np.flatnonzero((y == 0) & (p >= tau) & ~by_rules)
    sc = np.flatnonzero((y == 1) & (p >= tau) & subtle)
    if len(tp):
        out["true_positive"] = int(tp[np.argmax(p[tp])])
    if len(fp):
        out["false_positive"] = int(fp[np.argmax(p[fp])])
    if len(sc):
        out["subtle_catch"] = int(sc[np.argmax(p[sc])])
    return out


def _clean_false_positives(
    world: EvalWorld, trained: dict[str, Any], columns: list[str], tau: float, registry: dict[str, Rule]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    framework = trained["models"]["xgboost_integrated"]
    x = align(world.frame, trained["train_columns"])[columns]
    values, _ = sa.contributions(framework.model, x)
    p = world.scores["xgboost_integrated"]
    l1, l2 = decision_rules(registry)
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    ids = world.frame.index.to_numpy()
    for i in np.flatnonzero(world.flags["framework"]):
        fired = [c[5:] for c in world.frame.columns if c.startswith("flag_L") and world.frame.iloc[i][c] > 0]
        by = [r for r in fired if r in l1 + l2]
        if p[i] >= tau:
            by.append("Layer 3")
        # What pushed the entry towards a flag: the largest positive contributions.
        positive = [j for j in np.argsort(-values[i], kind="stable")[:5] if values[i, j] > 0]
        if p[i] >= tau:
            for j in positive:
                counts[columns[j]] = counts.get(columns[j], 0) + 1
        rows.append(
            {
                "entry_id": str(ids[i]),
                "document_kind": world.frame.iloc[i]["document_kind"],
                "flagged_by": ", ".join(by),
                "other_findings": ", ".join(r for r in fired if r not in l1 + l2) or "none",
                "probability": float(p[i]),
                "top_positive_shap": "; ".join(
                    f"{sa.readable(columns[j])} ({values[i, j]:+.2f})" for j in positive[:3]
                ),
            }
        )
    table = pd.DataFrame(
        rows,
        columns=["entry_id", "document_kind", "flagged_by", "other_findings", "probability", "top_positive_shap"],
    )
    feats = pd.DataFrame(
        [
            {
                "feature": k,
                "label": sa.readable(k),
                "times_in_top5_positive": v,
                "share_of_layer3_flags": v / max(int((p >= tau).sum()), 1),
                "simulator_or_design_artefact": any(a in k for a in SIMULATOR_ARTEFACT_FEATURES),
            }
            for k, v in sorted(counts.items(), key=lambda kv: -kv[1])
        ],
        columns=["feature", "label", "times_in_top5_positive", "share_of_layer3_flags", "simulator_or_design_artefact"],
    )
    return table, feats


def _case_studies(ctx: Context) -> pd.DataFrame:
    natural = pd.read_parquet(ctx.outputs / "findings" / "layer1_natural.parquet")
    natural2 = pd.read_parquet(ctx.outputs / "findings" / "layer2_natural.parquet")
    sens = pd.read_csv(ctx.tables_dir / "tds03_interpretation_sensitivity.csv").set_index("reading")["payments"]

    def count(frame: pd.DataFrame, rule: str, clean_only: bool = False) -> int:
        sel = frame[frame["rule_id"] == rule]
        return int(sel["in_clean_population"].sum()) if clean_only else len(sel)

    sod = natural2[natural2["rule_id"] == "L2-SOD-01"]
    burst = set(pd.read_csv(ctx.tables_dir / "burst_days.csv")["burst_day"].astype(str))
    rows = [
        {
            "case": "ITA s.89 goods payments without TDS (interpretive)",
            "status": "interpretive",
            "full_export": count(natural, "L1-TDS-03"),
            "clean_population": count(natural, "L1-TDS-03", True),
            "note": f"payment allocations; {int(sens['payments_above_threshold_on_their_own'])} payments above "
            f"Rs 50,000 on their own, {int(sens['payments_above_threshold_per_supplier_10_days'])} under a "
            "per-supplier 10-day reading; a finding only if a purchase order is a 'deed or contract'",
        },
        {
            "case": "Electricity bills at 13 % against VAT Act s.7(1B) 5 % (interpretive)",
            "status": "interpretive",
            "full_export": count(natural, "L1-VAT-08"),
            "clean_population": count(natural, "L1-VAT-08", True),
            "note": "applies only if a VAT-registered trader is a 'final consumer'",
        },
        {
            "case": "Purchase orders approved by their creator",
            "status": "control observation",
            "full_export": count(natural2, "L2-SOD-01"),
            # Purchase orders carry no journal entry: the clean population is the orders not raised on a burst day.
            "clean_population": int((~sod["business_date"].astype(str).str[:10].isin(burst)).sum()),
            "note": "single user in the system: a control-design observation, not a misstatement",
        },
        {
            "case": "Credit sales above the customer's credit limit (incl. INV-2 walk-in)",
            "status": "control exception",
            "full_export": count(natural, "L1-CL-01"),
            "clean_population": count(natural, "L1-CL-01", True),
            "note": "limits recorded but not enforced by the source system; business as usual in this simulation",
        },
        {
            "case": "Opening-day bills claiming input VAT without a supplier PAN",
            "status": "verified rule",
            "full_export": count(natural, "L1-VAT-05"),
            "clean_population": count(natural, "L1-VAT-05", True),
            "note": "SYS-SUPPLIER, NPR 2,639 input VAT; train split",
        },
        {
            "case": "Duplicate-payment candidate (same supplier, branch, amount)",
            "status": "integrity analytic",
            "full_export": count(natural2, "L2-DUP-01"),
            "clean_population": count(natural2, "L2-DUP-01", True),
            "note": "two different bills of identical amount: a false positive of the classic test",
        },
    ]
    return pd.DataFrame(rows)
