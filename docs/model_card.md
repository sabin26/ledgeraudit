# Model card: framework Layer 3 model (integrated XGBoost)

Structure after Mitchell et al. (2019). Numbers are in the files named; `outputs/results_summary.md` collects
them with their run IDs.

## Model details

- **What it is.** A gradient-boosted tree classifier (XGBoost 3.4.1, `tree_method="hist"`; Chen and Guestrin
  2016) scoring each journal entry for the probability that it carries an injected violation, calibrated on the
  validation world (isotonic or Platt, chosen by cross-validated Brier score). It is Layer 3 of a three-layer
  framework: an entry is flagged when a critical / high Layer 1 rule fires, a Layer 2 integrity or chronology
  check fires, or the calibrated probability is at least tau (`docs/analysis_plan.md` §4).
- **Inputs.** Point-in-time entry features from the ledger (`features/build.py`) plus counts of Layer 1 /
  Layer 2 findings on the entry. No personal data; parties are pseudonymous codes.
- **Outputs.** A calibrated probability, a 5th-95th percentile interval over 10 bootstrap retrains, and the top-5
  TreeSHAP contributions (Lundberg et al. 2020) with readable feature names. Every output carries the status
  "requires professional review".
- **Comparators.** Isolation Forest (Liu, Ting and Zhou 2008), ECOD (Li et al. 2023), L2-regularised logistic
  regression, XGBoost on ledger features only, IF + XGBoost, XGBoost without document-kind features.
- **Alternatives considered (exploratory).** Random search, a genetic algorithm and Bayesian optimisation in
  place of the grid; a genetic fuzzy system and naive Bayes in place of XGBoost (`alternatives_validation.*`,
  `alternatives_test.*`, D-66 to D-69). None beats the reported model on detection; a wider random search gives
  the same recall with fewer false positives (D-67).
- **Version.** Trained by the `train` step; hyperparameters in `outputs/tables/hyperparameters.*`; the run
  record in `outputs/runs/` holds the config, package versions and seeds. The model bundle
  (`outputs/work/models/`) records its SHA-256 and package versions and is refused on any mismatch; each XGBoost
  booster is also saved in XGBoost's JSON format (D-61).

## Intended use

- **Intended:** pre-audit decision support for an auditor or accountant who reviews a ranked list of entries and
  corroborates each one against source documents before forming any view; NSA 2024 leaves judgement and
  responsibility for audit evidence with the auditor (ICAN 2024; SOURCES.md).
- **Intended users:** registered auditors and SME accountants who understand double-entry records, VAT and TDS.
- **Not intended:** an audit opinion; evidence of fraud, misconduct or tax evasion; a tax assessment; automatic
  sanctions, refusals or blacklisting; scoring of individuals; use on ledgers from other systems without
  re-validation.

## Training and evaluation data

- **Data.** A hybrid dataset: a system-generated simulated SME ledger (`docs/datasheet.md`) with researcher-
  designed violations injected at 3 % of entries (`outputs/injection/injection_log.parquet`). Train: BS months
  4-10 of FY 2083/84; calibration and threshold: months 11-12; test: months 1-3, ten independent injection
  replicates.
- **Labels.** Only the injection log. Natural screening findings (credit-limit exceedances, s.89, self-approved
  POs) are never labels.

## Metrics

Recall on injected violations (primary), precision, F1, F2, PR-AUC, ROC-AUC, Brier score, expected calibration
error, false positives per 1,000 clean entries; overall, by violation type, target layer, branch and document
kind; 95 % CIs from a replicate-stratified bootstrap (`docs/analysis_plan.md` §5). Results:
`outputs/tables/main_metrics.*`, `per_type_recall.*`, `calibration_test.*`, `clean_false_positives.*`.

## Ethical considerations

- **False positives** consume reviewer time and, if misread, can stigmatise a business or an employee. Every
  output says it requires professional review and states its source status, probability interval and drivers;
  the clean-world false-positive burden is reported (`outputs/tables/clean_false_positives.*`).
- **Opacity.** SHAP attributions are local and model-specific; they explain the model, not the business event.
  Their stability and fidelity are measured (`outputs/tables/shap_stability.*`, `shap_fidelity.*`), and SHAP
  agreement with other explainers is not assumed (Krishna et al. 2022).
- **Misuse.** See the misuse-scenario table in `docs/datasheet.md`.
- **Rule interpretation.** Some rules rest on interpretive or secondary sources (`docs/rule_sources.md`); they
  never flag on their own and are reported separately.

## Caveats and limitations

- Learned on one simulated business: the model has learned the simulator's notion of "normal" (DATASET.md item
  6), so its performance says nothing about real Nepalese SMEs without re-validation on real ledgers. Frozen and
  applied to a second business from the same simulator (exploratory), it keeps framework recall (0.942 against
  0.940) and Layer 3 incremental recall (0.726 against 0.740) with no detectable difference
  (`outputs/tables/replication_comparison.*`); that shows transfer between businesses of one generator, not to
  real ledgers.
- Recall is recall on *this* catalogue of researcher-designed violations; unseen violation types are tested only
  by leave-one-type-out (`outputs/tables/leave_one_type_out.*`).
- The Layer 1 / Layer 2 flag features make the model partly a re-ranking of rule findings: its stand-alone recall
  (0.905) re-counts violations the rules already catch. Its own contribution is its recall on the violations the
  rules miss, 0.740 (`outputs/tables/layer3_increment.*`). With the ledger-only model as Layer 3, framework recall
  is 0.922 (`model_variants.*`, exploratory).
- `flag_total` counts every finding, including the interpretive s.89 rule (D-47). An exploratory variant with flag
  features from the decision rules only keeps recall (0.938) and cuts clean-world false positives from 47 to 37.
  It is the configuration to prefer in future use; the reported model stays as pre-registered.
- Isotonic calibration gives coarse probabilities (128 distinct values on the test replicates). Ties change
  recall@k by at most 0.002, and Platt calibration gives the same recall, precision and false positives (`ranking_ties.*`, `model_variants.*`).
- Injection selection (some document kinds receive more violations than their natural share) is a design bias;
  the ablation without document-kind features measures its effect.
- The model is not retrained over time; drift in a real ledger would require monitoring and recalibration.
- Uncertainty beyond the probability interval (exploratory, D-70, D-71): conformal p-values can bound the
  false-positive rate of Layer 3 flags, but the bound held only approximately here (0.016 realised at a target of
  0.01) because test months are not exchangeable with the calibration months; linguistic grades restate the
  calibrated probability in words, and their observed violation rates (0.4 %, 26 %, 98 %) match the grades.
