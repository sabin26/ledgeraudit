# Supervisor feedback and where the evidence is

The supervisor's notes (`../guide/notes.pages`, 2026-10) raise four points and one theoretical remark. Each is
mapped below to evidence in the repository. Numbers are in the files named; `outputs/results_summary.md` collects
them with their run IDs. Every reference is in `docs/references.bib` and was verified (`docs/reference_check.md`).

## 1. Evidence: a published case study for each tool, technique and theory

| Tool, technique or theory | Role in the project | Source | Case study or application |
|---|---|---|---|
| Journal-entry data mining | the problem setting | Debreceny and Gray (2010) | exploratory data mining of journal entries for fraud |
| Journal-entry anomaly detection | the problem setting | Zupan et al. (2020) | a journal-entry anomaly detection model |
| ML on financial ledger data | the problem setting | Bakumenko and Elragal (2022) | anomaly detection in financial data with ML algorithms |
| Full-population testing vs sampling | H1 baseline | Freiman, Kim and Vasarhelyi (2022); Huang et al. (2025) | MADS on general-ledger data; full-population testing vs traditional sampling |
| Isolation Forest | Layer 3 comparator | Liu, Ting and Zhou (2008) | the method; applied with supervised models in Carcillo et al. (2021) |
| Unsupervised + supervised combination | IF + XGBoost variant | Carcillo et al. (2021) | credit-card fraud detection |
| XGBoost | Layer 3 model | Chen and Guestrin (2016); Grinsztajn et al. (2022) | the method; trees vs deep models on tabular data |
| GA-tuned XGBoost | `search_comparison` | Mehdary et al. (2024) | GA hyperparameter optimisation of XGBoost for smart-grid fraud detection |
| ECOD; benchmark of detectors | Layer 3 comparator | Li et al. (2023); Han et al. (2022) | parameter-free detector; ADBench, a benchmark of detectors across many datasets |
| Deep autoencoders (not built) | future work | Schreyer et al. (2017, 2019) | anomalies in large-scale accounting data |
| SHAP / TreeSHAP | explanations | Lundberg and Lee (2017); Lundberg et al. (2020) | the method; tree explanations in practice |
| Explanation disagreement and use | H2 | Krishna et al. (2022); Wang and Yin (2022) | practitioners and explainer disagreement; randomised experiments on explanations |
| Time-series cross-validation | model selection | Bergmeir and Benítez (2012) | evaluation of CV for time-series predictors |
| Calibration | uncertainty | Niculescu-Mizil and Caruana (2005); Van Calster et al. (2019) | calibration of supervised models; calibration in clinical prediction |
| PR curves under imbalance | metrics | Saito and Rehmsmeier (2015) | precision-recall vs ROC on imbalanced data |
| Benford's law | Layer 2 | Nigrini (2012) | forensic accounting and auditing applications |
| Fuzzy logic in auditing | `fuzzy_rule_base`, `linguistic_grades` | Zadeh (1965, 1975); Comunale and Sexton (2005); Chang et al. (2008) | fuzzy materiality assessment; fuzzy audit detection-risk assessment |
| Genetic fuzzy systems | `fuzzy_rule_base` | Cordón et al. (2001); Herrera (2008); Ishibuchi et al. (1995) | GA-selected fuzzy if-then rules for classification |
| Genetic algorithms | search, fuzzy system | Holland (1992) | the method |
| Random search; Bayesian optimisation | `search_comparison` | Bergstra and Bengio (2012); Snoek, Larochelle and Adams (2012) | hyperparameter optimisation studies |
| Conformal prediction | `conformal_outlier`, `conformal_prediction_sets` | Vovk, Gammerman and Shafer (2005); Bates et al. (2023); Laxhammar (2014) | conformal outlier testing; conformal anomaly detection |
| False discovery rate | `conformal_outlier` | Benjamini and Hochberg (1995) | the method |
| Aleatoric vs epistemic uncertainty | framing | Hüllermeier and Waegeman (2021) | review of uncertainty in ML |
| Computational complexity | `search_space_complexity` | Cooper (1990); Chickering (1996); Hyafil and Rivest (1976); Robinson (1973) | NP-hard BN inference; NP-complete BN learning; NP-complete optimal trees; DAG counts |
| Bounded rationality; heuristics | theory | Simon (1955); Tversky and Kahneman (1974) | the theory |
| Agency theory | theory | Jensen and Meckling (1976) | the theory |
| Model cards; datasheets; AI RMF | governance | Mitchell et al. (2019); Gebru et al. (2021); NIST (2023) | the frameworks |

## 2. Model optimisation techniques and uncertainty

| Topic | What was done | Evidence |
|---|---|---|
| Hyperparameter search | 16-point grid in expanding-window CV (pre-registered) | D-38; `outputs/tables/hyperparameters.*`, `cv_results.*` |
| Search strategies compared | random search, genetic algorithm, Bayesian optimisation at 32 proposals each | D-67; `search_comparison.*`, `search_history.*`, `outputs/figures/search_convergence.*` |
| Class imbalance | `scale_pos_weight`; PR-AUC and F2 | D-38, D-36 |
| Threshold optimisation | F2 within a 10 % review capacity, on validation | D-36; `validation_metrics.*` |
| Calibration | isotonic vs Platt by cross-validated Brier score | D-37; `calibration_choice.*`, `calibration_test.*` |
| Predictive uncertainty per entry | 5th-95th percentile over 10 bootstrap retrains | D-40; the transparent outputs |
| Uncertainty of results | replicate-stratified bootstrap CIs; two-way cluster bootstrap; Holm correction | `main_metrics.*`, `cluster_bootstrap_ci.*`, `per_type_sampling.*` |
| Guaranteed error rates | conformal p-values (false-positive rate), Benjamini-Hochberg (FDR), prediction sets | D-70; `conformal_outlier.*`, `conformal_prediction_sets.*` |
| Uncertainty in words ("most likely, unlikely") | fuzzy linguistic grades of the calibrated probability | D-71; `linguistic_grades.*` |
| Uncertainty of the law | rule verification status: verified / secondary / interpretive / unverified | `docs/rule_sources.md`, D-12 |
| "Correctness is not a right prediction" | calibration: a probability is correct when its stated rate matches the observed rate, whatever any single entry turns out to be | `calibration_test.*`, `outputs/figures/calibration.*`, `linguistic_grades.*` |

## 3. Who validated the data

`docs/datasheet.md`, "Validation: who checked what": the source system validated each transaction; the researcher
validated the export by automated checks (manifest, schema, 39 baseline facts, cleaning counts, distinguishability,
reproducibility). No independent third party validated it.

## 4. Fuzzy logic and genetic algorithm hybrid

| Use | Evidence |
|---|---|
| Genetic fuzzy system as an alternative Layer 3 (GA learns membership functions, rules and weights) | D-68; `fuzzy_rule_base.*`, `fuzzy_membership_functions.*`, `fuzzy_ga_convergence.*`, `alternatives_validation.*`, `alternatives_test.*` |
| Genetic algorithm as a hyperparameter optimiser for XGBoost | D-67; `search_comparison.*` |
| Fuzzy linguistic grades for reporting | D-71; `linguistic_grades.*` |

## 5. Bayesian graphical models, uncertainty and NP-hardness

The note "under uncertainty, not impossible, but the more variables, the higher the computation / time complexity
(NP-hard)" matches Cooper (1990): exact inference in a Bayesian network of free structure is NP-hard, and learning
its structure is NP-complete (Chickering 1996).

| Evidence | Where |
|---|---|
| Size of each search space (grid, feature subsets, fuzzy rule grids and rule bases, DAGs over 97 variables) | `search_space_complexity.*` |
| A Bayesian network of fixed (naive) structure, tractable by construction, compared with the chosen models | D-69; `alternatives_validation.*`, `alternatives_test.*` |
| Why trees are grown greedily (optimal trees are NP-complete; Hyafil and Rivest 1976) | `docs/references.bib` |
| Which parts are not hard: Layer 1 rules and Layer 2 analytics run in linear or n log n time; ranking for review is a sort, because every entry costs one review unit | `src/ledgeraudit/layer1/`, `layer2/`; `models/train.py` (`framework_threshold`) |
