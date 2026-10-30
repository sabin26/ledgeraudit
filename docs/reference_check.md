# Reference check

Checked on 2026-10-29. `docs/references.bib` holds only:

1. the literature that `../sources/SOURCES.md` lists as verified (DOI or arXiv id resolved);
2. the regulatory and standard-setting sources that `SOURCES.md` lists for the rule registry;
3. additions whose DOI or arXiv id was resolved here.

Bibliographic fields of every DOI entry were taken from its Crossref record and of every arXiv entry from the
arXiv API, not typed by hand. Lundberg and Lee (2017, NeurIPS) has no DOI; `SOURCES.md` lists it as verified.

## Not found: never cite

`SOURCES.md` lists these entries from the original proposal's reference list as **not found** (Crossref title
search, 2026-10-29; closest matches were different papers with similarity <= 0.65). None appears anywhere in this
repository, and none may be cited:

- Alareeni and Branson (2024), JFRA 22(3)
- Cao, Chychyla and Stewart (2024), Accounting and Business Research 54(2)
- Daoud and Triki (2025), JFRA 23(1)
- Liu, Ma and Chen (2024), ESWA 242, 122087
- Rozario and Vasarhelyi (2024), AJPT 43(2)
- Wei, Zhang and Li (2025), JAE 79(1)
- Zhang, Zhou and Li (2024), ESWA 244, 122305

Simon (1955), from the same list, is real and verified.

## Added after resolving the identifier

| Reference | Identifier | Resolved record |
|---|---|---|
| Huang, Cho, Lee and No (2025), cited in the corrected proposal | doi:10.2308/horizons-2022-177 | Crossref: "Examining the Effectiveness and Efficiency of Full Population Testing versus Traditional Sampling", *Accounting Horizons* 39(4), 123-141; authors Feiqi Huang, Soohyun Cho, Kyungha Lee, Won Gyun No |

## Cited in the drafts but not verified here

| Reference | Where | Status |
|---|---|---|
| IAASB (2020) *Non-Authoritative Support Materials: Using Automated Tools and Techniques in Performing Audit Procedures* | Chapter 1 draft | no DOI; not in `SOURCES.md`; not in `references.bib`. Verify the title and date on iaasb.org before citing |
| ASB Nepal (2024) carve-outs / alternative treatment in NFRS for SMEs | Chapter 1 draft | `SOURCES.md` names an "ASB carve-out 2081" without a local copy; not used by any rule; not in `references.bib` |
| IRD (2026a, b) VAT Act and Income Tax Act "as amended by the Finance Act 2082" | Chapter 1 draft | the verified texts are the FY 2083/84 consolidations (`vatact2052`, `incometaxact2058`); the Finance Act year in the draft does not match them |

## Uses in this repository

| Key | Used for |
|---|---|
| `vatact2052`, `incometaxact2058`, `incometaxact2058lawcommission`, `ird2082ebilling` | Layer 1 rules (`docs/rule_sources.md`, `config/rules/layer1.yaml`) |
| `ifac2024nepal`, `ican2024actionplan`, `iaasb2021handbook` | NSA 2024 status and numbering for Layer 2 and the sampling baseline |
| `asb2017nfrssme` | NFRS section numbers (secondary: from IFRS for SMEs) |
| `liu2008isolation`, `li2023ecod`, `chen2016xgboost`, `carcillo2021`, `han2022adbench`, `grinsztajn2022`, `schreyer2017` | Layer 3 model choices (`docs/decisions.md` D-38, D-39) |
| `lundberg2017unified`, `lundberg2020trees`, `krishna2022disagreement` | SHAP, stability and fidelity (D-44) |
| `saito2015`, `vancalster2019`, `niculescu2005`, `bergmeir2012` | metrics, calibration and temporal cross-validation |
| `nigrini2012` | first-digit analysis (L2-BEN-01) |
| `mitchell2019modelcards`, `gebru2021datasheets`, `wang2022explanations`, `nist2023airmf` | model card, datasheet, H2 |
| `huang2025`, `freiman2022`, `debreceny2010`, `zupan2020`, `bakumenko2022`, `schreyer2019`, `jensen1976`, `simon1955`, `tversky1974` | verified for the thesis text; not used by the code |

## Added on 2026-10-30 for the exploratory alternatives

Each DOI was resolved on doi.org and its BibTeX taken from the DOI record (Crossref metadata); entries without a
DOI were checked on the publisher's page.

| Reference | Identifier | Used for |
|---|---|---|
| Zadeh (1965), *Information and Control* 8(3), 338-353 | doi:10.1016/S0019-9958(65)90241-X | fuzzy sets |
| Zadeh (1975), *Information Sciences* 8(3), 199-249 | doi:10.1016/0020-0255(75)90036-5 | linguistic variables (risk grades) |
| Cordón, Herrera, Hoffmann and Magdalena (2001), *Genetic Fuzzy Systems*, World Scientific | doi:10.1142/4177 | genetic fuzzy systems |
| Herrera (2008), *Evolutionary Intelligence* 1(1), 27-46 | doi:10.1007/s12065-007-0001-5 | genetic fuzzy systems: taxonomy |
| Ishibuchi, Nozaki, Yamamoto and Tanaka (1995), *IEEE Transactions on Fuzzy Systems* 3(3), 260-270 | doi:10.1109/91.413232 | GA-selected fuzzy if-then rules for classification |
| Holland (1992), *Adaptation in Natural and Artificial Systems*, MIT Press (first published 1975) | doi:10.7551/mitpress/1090.001.0001 | genetic algorithms |
| Bergstra and Bengio (2012), *JMLR* 13(10), 281-305 | jmlr.org/papers/v13/bergstra12a.html (no DOI) | random search |
| Snoek, Larochelle and Adams (2012), *NeurIPS* 25 | papers.nips.cc (no DOI) | Bayesian optimisation |
| Cooper (1990), *Artificial Intelligence* 42(2-3), 393-405 | doi:10.1016/0004-3702(90)90060-D | NP-hardness of exact Bayesian-network inference |
| Chickering (1996), in *Learning from Data*, Springer, 121-130 | doi:10.1007/978-1-4612-2404-4_12 | NP-completeness of Bayesian-network structure learning |
| Hyafil and Rivest (1976), *Information Processing Letters* 5(1), 15-17 | doi:10.1016/0020-0190(76)90095-8 | NP-completeness of optimal decision trees (why trees are grown greedily) |
| Robinson (1973), in Harary (ed.) *New Directions in the Theory of Graphs*, Academic Press, 239-273 | no DOI; cited by OEIS A003024 | the labelled-DAG recurrence |
| OEIS A003024 | oeis.org/A003024 | DAG counts and the recurrence, checked against `complexity.dag_count` |
| Bates, Candès, Lei, Romano and Sesia (2023), *Annals of Statistics* 51(1), 149-178 | doi:10.1214/22-AOS2244 | conformal outlier p-values |
| Benjamini and Hochberg (1995), *JRSS B* 57(1), 289-300 | doi:10.1111/j.2517-6161.1995.tb02031.x | false discovery rate |
| Vovk, Gammerman and Shafer (2005), *Algorithmic Learning in a Random World*, Springer | doi:10.1007/b106715 | conformal prediction, label-conditional sets |
| Laxhammar (2014), in *Conformal Prediction for Reliable Machine Learning*, Elsevier, 71-97 | doi:10.1016/B978-0-12-398537-8.00004-3 | conformal anomaly detection |
| Hüllermeier and Waegeman (2021), *Machine Learning* 110(3), 457-506 | doi:10.1007/s10994-021-05946-3 | aleatoric and epistemic uncertainty |
| Comunale and Sexton (2005), *Journal of Emerging Technologies in Accounting* 2(1), 1-15 | doi:10.2308/jeta.2005.2.1.1 | fuzzy logic in audit materiality (case study) |
| Chang, Tsai, Shih and Hwang (2008), *Expert Systems with Applications* 35(3), 1053-1067 | doi:10.1016/j.eswa.2007.08.057 | fuzzy audit detection-risk assessment (case study) |
| Mehdary, Chehri, Jakimi and Saadane (2024), *Sensors* 24(4), 1230 | doi:10.3390/s24041230 | GA-tuned XGBoost for fraud detection (case study) |

Robinson (1977, doi:10.1007/BFb0069178) counts *unlabelled* acyclic digraphs and is not the source of the
recurrence used; it is not cited.
