# Analysis plan (pre-registered)

This plan is committed before the first evaluation on any test world. The commit timestamp is the
pre-registration (`git log -- docs/analysis_plan.md`). Everything below is fixed from that point; any later
change is listed under "Deviations" with its reason and date. The aim, research questions and hypotheses are
those of the accepted proposal and are not changed.

## 1. Hypotheses and how they are tested

- **H1.** The three-layer framework identifies a materially higher proportion of irregularities than periodic
  sampling, exceeding 70 % recall on injected violations (RQ1). Operational reading: Chapter 1, §1.9.
- **H2.** A transparent, rule-documented framework with explicit confidence scores and SHAP explanations
  enables more responsible deployment than an opaque one (RQ2). There are no human participants, so H2 is
  assessed on the artefact with the rubric in §9, not on observed behaviour.

## 2. Data, worlds and labels

- Clean population: 36,231 journal entries after removing the 8 harness burst days. Split by BS month of FY
  2083/84: train months 4-10 (23,178 entries), validation 11-12 (5,968), test 1-3 (7,085).
- A *world* is the complete recorded ledger with violations injected into the clean entries of one split
  (`docs/decisions.md` D-26). Worlds: train (seeded), validation (seeded), **ten test replicates** (independent
  seeds), and one uninjected clean world.
- Rate: 3 % of the split's clean entries, spread equally over the 30 types (V19 split between its two
  variants). Labels come only from `outputs/injection/injection_log.parquet`.
- An entry is **positive** if any injection touched it or its document (including entries injectors create).

## 3. Units of analysis

1. **Violation level (primary for H1).** An injected violation in a test replicate is **detected** if the
   framework flags at least one entry the injection touched; for the audit-tamper types V18-V20 it is also
   detected if an L2-AT-02 checkpoint finding localises the tampering to a day whose evidence lists one of the
   touched entries (D-22: the checkpoint localises to the day, not the entry). **Recall** = detected / injected.
2. **Entry level.** All test-split entries of a test world (plus entries injectors created there). Precision,
   F1, F2, PR-AUC, ROC-AUC, calibration and false-positive burden are entry-level. L2-AT-02 day findings flag
   no entry here; a sensitivity analysis counts each flagged day as every entry in it.

## 4. The framework decision rule (fixed)

An entry is flagged when **any** of the following holds:

- a Layer 1 rule of severity *critical* or *high* fires on it (including the identity rules whose NFRS section
  number is `secondary`, D-12);
- a Layer 2 *integrity* or *chronology* check fires on it (L2-AT-01, L2-AT-03, L2-CHR-01, L2-CHR-02,
  L2-DUP-01; L2-AT-02 at violation level, §3);
- the calibrated probability of the **integrated XGBoost** model (ledger features plus Layer 1 / Layer 2 flag
  features) is at least **tau**.

tau is chosen on the validation world to maximise the F2 of this combined rule with at most 10 % of entries
flagged (`config/default.yaml` `models.review_capacity_share`); if no tau improves on the rules alone within
that capacity, tau = 1 (Layer 3 adds no flags). Interpretive and secondary statutory rules (L1-VAT-07,
L1-VAT-08, L1-TDS-03), the control exception L1-CL-01 (medium) and the risk indicators and population analytics
(L2-MAT-01, L2-AN-01, L2-BEN-01, L2-JE-01, L2-SOD-01) never flag on their own; they are reported separately.
Review order: severity, then probability.

Models, hyperparameters, calibration methods and thresholds are those chosen on train and validation in the
`train` step and are not changed after this plan is committed.

## 5. Metrics

- Recall (primary, H1), precision, F1, F2.
- PR-AUC (average precision; Saito and Rehmsmeier 2015) for each Layer 3 model and for the combined framework
  score (rule-flagged entries rank first, then calibrated probability); ROC-AUC as secondary.
- Brier score, expected calibration error (10 equal-width bins) and reliability diagrams for calibrated
  probabilities (Van Calster et al. 2019).
- False positives per 1,000 clean entries: (a) on the uninjected clean world's test split (the burden on a
  ledger with no injected violations), and (b) on the negatives of the injected test worlds.
- Recall@k, where k is the sampling auditor's review effort (§6).
- Every metric overall and by violation type, target layer, branch and document kind.

**Uncertainty.** Point estimate: the mean over the ten test replicates. 95 % CI: percentile bootstrap with
2,000 resamples that resample violations (violation-level metrics) or entries (entry-level metrics) within each
replicate and recompute the replicate mean. The across-replicate standard deviation is reported as well.

## 6. Periodic-sampling baseline (NSA 530), pre-specified

- **Sample size.** Attribute sampling at 95 % confidence with a 5 % tolerable deviation rate and zero expected
  deviations: n = ln(1 - 0.95) / ln(1 - 0.05) = ln 0.05 / ln 0.95 = (-2.9957) / (-0.0513) = 58.4, so **59 per BS
  month**. The test split has three BS months (Baisakh, Jestha, and the 3 days of Asar in the data), so the
  sampling effort is 59 per month, or every entry of a month with fewer than 59.
- **(a) Attribute sampling:** simple random sampling of entries within each BS month.
- **(b) Monetary-unit sampling:** systematic probability-proportional-to-size selection of 59 monetary units per
  BS month on cumulative entry amounts (debit total), random start; an entry hit more than once counts once.
- 1,000 seeded repetitions of each design on each test replicate.
- **Every sampled violation is assumed detected**, which favours sampling.
- Sampling recall = share of injected violations with at least one touched entry in the sample.

**Equal review effort.**
- (i) At sampling's effort k: framework recall@k, reviewing the k highest-ranked entries (severity, then
  probability), plus, for V18-V20, the flagged checkpoint days.
- (ii) At the framework's operating point: sampling with n equal to the number of entries the framework flags
  in that replicate (spread over BS months in proportion to their entries), against the framework's recall.

## 7. H1 decision rule

H1 is **supported** only if both hold:

- (i) mean test recall over injected violations > 0.70, reported with its 95 % CI; and
- (ii) the framework's recall exceeds the sampling baseline's at equal review effort, both at sampling's effort
  (recall@k) and at the framework's operating point, with the bootstrap 95 % CI of the difference above 0, for
  both sampling designs.

Otherwise H1 is *partly supported* (exactly one of (i), (ii) holds) or *not supported*, stated per condition.
"Materially higher" is judged on the size of the difference and its CI, not on a p-value alone. Precision, F1
and the false-positive burden are always reported with recall. Per-type framework-vs-sampling comparisons use a
one-sided bootstrap p-value for a difference > 0 with the Holm correction over the 30 types.

## 8. Ablations, robustness, error analysis

**Ablations (test replicates):** L1 alone; L2 alone; L1 + L2; Isolation Forest; ECOD; logistic regression;
XGBoost (ledger features); IF + XGBoost (IF score as a feature); the full framework; XGBoost with vs without
Layer 1 / Layer 2 flag features; XGBoost without document-kind features (injection-design bias, D-30); the
framework with every `secondary`-cited rule downgraded to low severity (D-12). Recall on the subtle types
V24-V30 by layer is the evidence for Objective 2.

**Robustness:** injection rate 1 % and 5 % (train, validation and test re-injected at that rate, models
retrained, 3 test replicates); magnitude scale 0.5 and 2 (test only, models unchanged, 3 replicates);
leave-one-type-out (XGBoost trained without type V, tested on V); seed stability (5 training seeds, same test
replicates); burst days kept vs removed (sensitivity only: the pipeline re-run on the full population,
3 test replicates).

**Error analysis:** the 20 highest-scoring false positives and the 20 missed violations with the lowest score,
pooled over replicates, each explained from the data.

## 9. H2 rubric (scored by code on identical predictions)

Two output conditions are built from the **same** flagged entries and the same model outputs:

- **Transparent:** rule id, source with verification status and page, effective period, expected vs observed,
  calibrated probability with its 5th-95th percentile interval, top-5 SHAP contributions with readable names,
  a provenance note, and an intended-use and corroboration statement.
- **Opaque:** entity and score.

| Criterion | Measure | Better |
|---|---|---|
| Traceability | share of outputs whose rule id resolves in the registry, whose cited local file exists with a page, and whose entity resolves to an entry or document in the world | higher |
| Source coverage | share of outputs carrying a source, by verification status | higher; all statuses shown |
| Calibration error | ECE of the probability shown (transparent: calibrated; opaque: raw model score) | lower |
| Explanation availability | share of outputs with a rule explanation or SHAP contributions | higher |
| Explanation stability | Kendall tau of the global top-10 features across 10 bootstrap retrains (mean over pairs); local top-5 sign agreement across retrains (cf. Krishna et al. 2022) | higher |
| Explanation fidelity | drop in score when the top-k SHAP features are replaced by train medians, against k random features (k = 1, 2, 3, 5, 8; 20 random draws) | larger drop for top-k than random |
| Uncertainty language | share of outputs stating an interval or that they require professional review | higher |
| Unsupported adverse outputs | count of flagged outputs that could support an adverse conclusion without traceable evidence (no verified or disclosed source, no probability with interval, no explanation) | lower |

Stability and fidelity are properties of the explanation method and are reported once; the other criteria are
scored for both conditions. The conclusion is limited to whether the transparent design gives stronger
conditions for responsible review; it does not claim that misuse was reduced in practice.

**False-positive analysis (clean test split):** volume, the rules and features driving it, case studies, and
SHAP contributions that point at simulator artefacts; plus the natural case studies of the interpretive s.89
findings, the self-approved purchase orders (a control observation) and the credit-limit exceedances (a control
exception).

## 10. Disclosures at the time of commit

- While the injectors were being debugged, deterministic-layer detection was inspected on development worlds
  built from the test split with a development seed (123) that is not one of the ten test replicates. Those
  inspections changed injector code only (e.g. `docs/decisions.md` D-27, D-29); no detector, rule, feature,
  model, calibration or threshold was chosen with them.
- Building the ten test replicates (`inject` step) runs Layers 1 and 2 on them, and the distinguishability test
  used test replicate 1 (artefact columns only). No detector performance on the test replicates was computed or
  viewed before this commit.
- Fixed at this commit (from the `train` step, validation only): the framework model is the integrated XGBoost
  (isotonic calibration) with tau = 0.25; standalone thresholds and calibration choices are those in
  `outputs/tables/validation_metrics.*` and `outputs/tables/calibration_choice.*`.

## 11. Deviations

None at the time of commit. Changes after the first test evaluation (2026-10-29), none of which changes a
model, feature, rule, calibration, threshold or metric:

1. The test evaluation was first run with reduced settings (50 bootstrap resamples, 100 sampling repetitions,
   one robustness replicate) to find faults; it stopped with an error in the error analysis (a flag column
   absent from one world), which was fixed. Reported results come from the full settings in
   `config/default.yaml`.
2. Error analysis (§8): false positives are listed as distinct recorded entries with the number of replicates
   flagging them, and the fiscal month is left out of the deviation explanation (`docs/decisions.md` D-43).
3. False-positive analysis (§9): features are counted among the five largest *positive* SHAP contributions, and
   the false-positive waterfall shows a Layer 3-only false positive (D-46).
4. Per-type framework-vs-sampling comparisons use attribute sampling at the framework's operating point; the plan
   did not name the design or effort level for this comparison (D-42).
5. The entry-level sensitivity of §3 (each flagged checkpoint day counted as flagging every entry in it) was
   missing from the first evaluation. It was added on 2026-10-29 (`outputs/tables/checkpoint_day_sensitivity.*`)
   and changes no other number.
6. Presentation (2026-10-29): the results summary states what Layer 3 adds as its recall on the violations
   Layers 1 + 2 miss and on the subtle types, not its stand-alone recall, which re-counts rule-detected violations
   through the flag features. The stand-alone row is still reported.

## 12. Exploratory analyses (added after the test evaluation)

Added on 2026-10-29 after a code and method review. They are **exploratory**: not pre-registered, run after the
test results were known, labelled as such in every caption and in the results summary, and none was used to change
a model, rule, feature, calibration, threshold, metric or verdict above. Refitted variants keep the main model's
hyperparameters and calibration method and choose tau on the validation world.

1. **What Layer 3 adds** (`layer3_increment`): the share of violations found only through Layer 3, Layer 3's recall
   on the violations Layers 1 + 2 miss, and framework recall on the subtle and the rule-targeted types, with
   replicate-stratified CIs, from the pre-registered detections.
2. **Risk-based journal-entry testing** (`je_testing_comparison`): NSA 530 sampling is designed to estimate a
   deviation rate, not to find violations, so it is a weak baseline for detection. An auditor testing journal
   entries under NSA 240 selects them by risk. The baseline reviews the entries L2-JE-01 flags first, ordered by
   its risk score, then the rest; ties go in random order, averaged over the sampling repetitions. It uses the
   same two pre-registered effort levels. L2-JE-01 is itself part of Layer 2.
3. **Two-way cluster bootstrap** (`cluster_bootstrap_ci`): the ten replicates share one base ledger, one period
   and one trained model, so the pre-registered intervals reflect injection variability only. This bootstrap
   resamples replicates and business days together.
4. **Ranking ties** (`ranking_ties`): how many distinct values the isotonic-calibrated probabilities take, how many
   entries sit exactly at tau, and recall@k at sampling's effort with ties broken by entry order (the pre-registered
   implementation), by the uncalibrated score or at random.
5. **Variants of the framework model** (`model_variants`):
   - secondary-cited rules downgraded, with their flag features also removed (the pre-registered ablation left
     them in the model);
   - flag features from the decision rules only, so no interpretive, control-exception or risk-indicator findings
     enter the model;
   - the time-position features (fiscal month, days to month end) removed, because the test months lie outside
     the train range;
   - Platt calibration;
   - the ledger-only XGBoost as Layer 3.
   The first row recomputes the reported framework through the same code.
6. **Mechanism recovery** (`mechanism_recovery`): for subtle violations that Layer 3 catches, whether the top SHAP
   features of the most probable touched entry name the injector's mechanism. The mechanism map was fixed from the
   injector code before the check was run. It is compared with chance and with the global ranking.
7. **Rule attribution** (`rule_attribution`): for rule-targeted violations that the framework catches, whether the
   transparent output cites the rule the injection violates.
8. **Intermediate output conditions** (`rubric_conditions`): the rubric for conditions between opaque and
   transparent (a calibrated probability with an interval only; rules and probability without SHAP). This
   isolates what sources and SHAP add.

9. **Alternatives to the design** (`alternatives` step; added on 2026-10-30 after supervisor feedback, with the
   test results known). They test whether the pre-registered choices were adequate, not whether H1 holds; no
   verdict, model, tau or reported number above changes. Every alternative is selected, calibrated and thresholded
   on train and validation exactly as the pre-registered models were (`docs/decisions.md` D-66 to D-71), and the
   test replicates are used once, for the comparison tables:
   - hyperparameter search: random search, a genetic algorithm and Bayesian optimisation over a continuous
     7-parameter box, 32 proposals each, against the 16-point grid, for the ledger-only and the integrated
     XGBoost (`search_history`, `search_comparison`);
   - other Layer 3 families on ledger features: a genetic fuzzy system (a fuzzy rule base whose membership
     functions, rules and weights a genetic algorithm learns) and Gaussian naive Bayes, a Bayesian network of
     fixed structure (`alternatives_validation`, `alternatives_test`, `fuzzy_rule_base`);
   - uncertainty: conformal outlier p-values with false-positive-rate and Benjamini-Hochberg false-discovery-rate
     control, label-conditional conformal prediction sets (`conformal_outlier`, `conformal_prediction_sets`), and
     fuzzy linguistic grades of the calibrated probability (`linguistic_grades`);
   - the sizes of the search spaces behind the choices (`search_space_complexity`; exact counts, no data).

   The judgement that would favour an alternative was fixed here before any alternative's test result was read:
   a higher validation average precision than the pre-registered model of the same inputs, and at the framework
   level, a higher recall on the violations Layers 1 + 2 miss without more clean-world false positives.

10. **Replication on a second simulated business** (`replicate` step; added on 2026-10-30 with the test results
    known, while the second business was being traded and before any of its data was extracted or analysed). The ten test replicates share one base ledger, so no interval above
    covers another business. A second business is traded through the same accounting system by the same simulation
    client over the same dates, with a different random seed, its own catalogue (6,000 items), 1,000 customers, 60
    suppliers and no stress-test days, and extracted read-only like the first (`../dataset-replication/`,
    `docs/decisions.md` D-72).
    - **Frozen:** every rule and its configuration, the trained models, their calibration, every threshold and tau,
      the feature definitions, the injection catalogue, rate and number of test replicates. Nothing is fitted,
      calibrated or thresholded on the second ledger.
    - **Re-estimated without labels**, as the main analysis takes them from its own train months: the reference
      statistics of the features and of Layer 2 and the injection carrier model, from the second ledger's train
      months (BS months 4-10). Seeds derive from the global seed under the key `replication`.
    - **Built:** the second ledger's clean world and its ten test replicates (BS months 1-3); no train or
      validation world.
    - **Reported** (`replication_*` tables): the 39 baseline checks, the main metrics, per-type recall, the Layer 3
      increment, the sampling comparison at equal effort, calibration and clean-world false positives on the second
      ledger, beside the first ledger's.
    - **Judged as fixed here:** H1's two conditions (§7) are read on the second ledger; both holding counts as the
      H1 verdict replicating. Framework recall, Layers 1 + 2 recall, Layer 3 incremental recall and recall on the
      subtle and the rule-targeted types are compared between ledgers by the difference of replicate means (second
      minus first) with a 95 % CI from resampling units within every replicate of both ledgers; a CI that includes
      0 is no detectable change. A failure is reported as found, and nothing is refitted in response.
