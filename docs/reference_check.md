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
