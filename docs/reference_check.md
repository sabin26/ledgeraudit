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

## Added on 2026-10-31 for the report

Each DOI was resolved through the Crossref API and its fields taken from the record; the claims made in the report
rest on the abstract (Crossref or arXiv) where one was available, and only on the title otherwise (marked "title").

| Reference | Identifier | Used for |
|---|---|---|
| Hevner, March, Park and Ram (2004), *MIS Quarterly* 28(1), 75-106 | doi:10.2307/25148625 | design-science research (Chapter 3) |
| Nosek, Ebersole, DeHaven and Mellor (2018), *PNAS* 115(11), 2600-2606 | doi:10.1073/pnas.1708274114 | pre-registration, including with preexisting data (Chapter 3) |
| Kaufman, Rosset, Perlich and Stitelman (2012), *ACM TKDD* 6(4), 1-21 | doi:10.1145/2382577.2382579 | leakage (Chapter 3) |
| Appelbaum, Kogan and Vasarhelyi (2017), *Auditing: A Journal of Practice & Theory* 36(4), 1-27 | doi:10.2308/ajpt-51684 | big data and audit analytics (Chapter 2) |
| Bao, Ke, Li, Yu and Zhang (2020), *Journal of Accounting Research* 58(1), 199-235 | doi:10.1111/1475-679X.12292 | machine-learning fraud prediction, ranking-based evaluation (Chapter 2) |
| Bertomeu, Cheynel, Floyd and Pan (2021), *Review of Accounting Studies* 26(2), 468-519 | doi:10.1007/s11142-020-09563-8 | machine learning for misstatements (title) |
| Zhang, Cho and Vasarhelyi (2022), *International Journal of Accounting Information Systems* 46, 100572 | doi:10.1016/j.accinf.2022.100572 | explainable AI in auditing (title) |
| Parasuraman and Manzey (2010), *Human Factors* 52(3), 381-410 | doi:10.1177/0018720810376055 | automation bias and complacency (Chapter 8) |
| Efron and Tibshirani (1993), *An Introduction to the Bootstrap*, Springer US | doi:10.1007/978-1-4899-4541-9 | bootstrap intervals (Chapter 3) |
| Kumar, Venkatasubramanian, Scheidegger and Friedler (2020), accepted to ICML 2020 | arXiv:2002.11097 | problems of Shapley-value feature importance (Chapter 2) |
| Government of Nepal (2018), *The Privacy Act, 2075 (2018)*, Act No. 14 of 2075, English text by the Nepal Law Commission | official PDF linked from lawcommission.gov.np; local copy `sources/official/privacy-act-2075-en-lawcommission.pdf` | data protection: s.12 (privacy of data, p.8), s.23 (collection of personal information, pp.12-13), s.26 (use without consent, p.14) (Chapter 8) |

## Added on 2026-10-31 (report, round 3)

Identifiers resolved as in the previous section; the legal and professional sources are held locally in
`sources/official/` and their facts recorded in `sources/SOURCES.md`.

| Reference | Identifier | Used for |
|---|---|---|
| Alles, Kogan and Vasarhelyi (2008), *Journal of Information Systems* 22(2), 195-214 | doi:10.2308/jis.2008.22.2.195 | continuous auditing in practice (Chapter 2) |
| Venable, Pries-Heje and Baskerville (2016), *European Journal of Information Systems* 25(1), 77-89 | doi:10.1057/ejis.2014.36 | artificial and summative evaluation in design science (Chapter 3) |
| Saunders, Lewis and Thornhill (2019), *Research Methods for Business Students*, 8th edn, Pearson | ISBN 9781292208787 | research philosophy and approach (Chapter 3) |
| Government of Nepal (2008), *The Electronic Transactions Act, 2063 (2008)*, Act No. 27 of 2063, English text | UNODC SHERLOC PDF; local copies of the English and Nepali texts | legal standing of electronic records (ss.4, 7) and the offence of altering data (s.46) (Chapter 8) |
| IESBA (2020), *Exploring the IESBA Code, Installment 11: A Focus on Bias*, IFAC | IFAC publication page; local copy | automation bias in the Code of Ethics (Chapter 8) |

## Added on 2026-11-25 (report, final review)

DOIs resolved through the Crossref API; claims rest on the abstracts on NepJOL.

| Reference | Identifier | Used for |
|---|---|---|
| Sharma (2016), *Journal of Nepalese Business Studies* 9(1), 77-86 | doi:10.3126/jnbs.v9i1.14597 | SME accounting practice in Nepal: most surveyed SMEs prepare accounting reports at least once a year (Chapter 2) |
| Adhikari (2020), *PYC Nepal Journal of Management* 13(1), 33-39 | doi:10.3126/pycnjm.v13i1.31494 | survey of 18 manufacturing SMEs in Nepalgunj: mostly manual accounting; records kept mainly for tax assessment and performance (Chapter 2) |

Updated to their published versions: Krishna et al. (2024), *Transactions on Machine Learning Research*
(arXiv:2202.01602; TMLR listing on mlanthology.org), and Kumar et al. (2020), *Proceedings of ICML 2020*, PMLR 119,
5491-5500 (proceedings.mlr.press/v119/kumar20e.html).

## Added 6 December 2026 (case studies, Chapter 1 motivation)

| Reference | Identifier | Use |
|---|---|---|
| Financial Reporting Council (2021), Final Decision Notice, Grant Thornton / Patisserie Holdings | FRC PDF (local copy) | case study 1 (Section 2.10.1) |
| Möllers (2021), *The International Lawyer* 54(3), 325-360 | University of Augsburg OPUS 106296 (local copy) | case study 2 (Section 2.10.2) |
| Ali, Shifa, Shimeles and Woldeyes (2017), AfDB Working Paper 290 | CMI/AfDB PDF (local copy) | case study 3 (Section 2.10.3) |
| Mascagni, Mengistu and Woldeyes (2021), *JEBO* 189, 172-193 | doi:10.1016/j.jebo.2021.06.007 | case study 3, abstract facts only |
| Zipf (1949), *Human Behavior and the Principle of Least Effort* | Open Library | principle of least effort (Section 1.2) |
