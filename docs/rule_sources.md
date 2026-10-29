# Rule sources

The rule registry (`config/rules/layer1.yaml`, `config/rules/layer2.yaml`) cites one source per rule version.
This file records where each fact comes from, its verification status, and the facts added after
`../sources/SOURCES.md` (checked 2026-10-29). Pages are pages of the local PDFs in `../sources/official/`.
The two `fy2083-84-unofficial` PDFs are a practitioner's English consolidation (CA Roshan Poudel, 2026); the
authoritative text is the Nepali Act as amended by the Finance Acts. The IRD Electronic Billing Procedure
2082 is the official Nepali text; English renderings below are working translations, not official ones.

## Status vocabulary

| `verification` | Meaning | Effect |
|---|---|---|
| `verified` | The cited text was read in an official or verified source. | May support a compliance finding. |
| `secondary` | Only secondary sources, or a citation detail (e.g. a section number) not confirmed in the authoritative edition. | Status shown on every finding; never presented as settled law. |
| `interpretive` | Text verified, but whether it applies to these facts is a matter of interpretation. | Low severity; reported separately; never a compliance claim. |
| `unverified` | Could not be verified. | Excluded from compliance claims. |

`basis` records what a check rests on: `statutory` (a legal requirement), `accounting_identity` (an identity
of the double-entry records that holds whatever the citation), `business_control` (an entity control; no
legal claim), or `audit_analytic` (an NSA-aligned procedure; NSA prescribes no algorithm).
How basis and status set the severity used by the framework decision rule: `docs/decisions.md` D-12.

## Facts from SOURCES.md (used as they stand)

| Fact | Status | Source (file, page) | Rules |
|---|---|---|---|
| VAT single rate 13 % | verified | VAT Act 2052 s.7(1), `vat-act-2052-en-fy2083-84-unofficial.pdf` p.5 | L1-VAT-01, L1-VAT-03, L1-CN-01 |
| Tax period is the month; return within 25 days | verified | VAT Act s.18(1) p.12; s.2(q1) p.3 | L1-VAT-04, L2-CHR-01 |
| VAT payable within 25 days; 10 % a year additional fee | verified | VAT Act s.19(1)–(2) p.13 | context for L1-VAT-04 |
| Input VAT only for taxable transactions | verified | VAT Act s.17(1)–(3) p.12 | L1-VAT-05 |
| Invoice on every supply; electronic invoices per IRD standards | verified | VAT Act s.14, s.14A p.10; IRD Electronic Billing Procedure 2082 | L1-VAT-02, L1-VAT-06, L1-NUM-01 |
| Abbreviated invoice limit Rs 10,000 | **secondary only** | blogs disagree (VAT Rules r.17(1A) vs r.18) | L1-VAT-07 (not testable) |
| Rent TDS 10 % | verified | ITA 2058 s.88(1) proviso (5), `income-tax-act-2058-en-fy2083-84-unofficial.pdf` p.80 | L1-TDS-01 v2 |
| No TDS on house rent received by an individual | verified | same, proviso (5)(b), p.80 | L1-TDS-01 v2 |
| Service charge to a VAT-registered resident: 1.5 % | verified | s.88(1) proviso (4), p.80 | not used (no service payments in the data) |
| Payments over Rs 50,000 per deed or contract, 1.5 %, 10-day aggregation | verified text; PO as contract **interpretive** | s.89(1)–(2) and Explanation, p.82–83 | L1-TDS-03 |
| TDS statement and deposit within 25 days; unwithheld tax deemed withheld | verified | s.90(1)–(3), p.83 | L1-TDS-04 (not testable), L1-TDS-02 |
| Historic text: rent TDS 15 %, deposit within 15 days | verified (historic) | Law Commission English text, `income-tax-act-2058-lawcommission-en.pdf` p.124, p.126 | L1-TDS-01 v1 |
| NSA 2024 mandatory for periods beginning on or after 16 July 2025 | verified | IFAC member profile (Nepal); ICAN SMO action plan | all L2 analytics |
| NSA numbering mirrors ISA (230, 240, 315, 320, 330, 450, 500, 520, 530) | verified | as above | all L2 analytics; sampling baseline (NSA 530) |
| NFRS for SMEs 2017 section numbers (2, 10, 11, 13, 17, 23, 29) | **section numbers from IFRS for SMEs 2015**, not confirmed in the Nepal edition | ASB Nepal NFRS for SMEs 2017 | L1-DE-01, L1-AR-01, L1-STK-01, L1-STK-02, L1-ACC-01, L1-FA-01 (marked `secondary`) |

## Facts added on 2026-10-29 (verified against the local official files)

| Fact | Status | Source (file, page) | Rules |
|---|---|---|---|
| No tax on Schedule-1 goods and services; tax paid on their purchase is not deductible under s.17 | verified | VAT Act s.5(3), p.4; Schedule-1 heading p.27 | L1-VAT-03, L1-VAT-05 |
| Electrical service to the final consumer is taxed at 5 % | verified text; application to a VAT-registered trader **interpretive** | VAT Act s.7(1B), p.5 | L1-VAT-08 (new) |
| Electronic invoice numbers run sequentially from 1 each fiscal year, per billing outlet with its own code | verified (official Nepali text) | IRD Electronic Billing Procedure 2082, cl. 6.2(ख)–(ग), `ird-electronic-billing-procedure-2082.pdf` p.5 | L1-NUM-01 |
| The tax-invoice format shows the buyer's taxpayer registration number (where the buyer is registered) | verified (official Nepali text) | same procedure, Schedule 6 (अनुसूची-६), p.19 and p.21 | L1-VAT-06, L1-VAT-02 |
| Credit and debit notes are issued through the billing software | verified (official Nepali text) | same procedure, listing requirements, p.16 | L1-CN-01 |
| The procedure is in force from 2082/12/01 BS, before FY 2083/84 | verified | same procedure, cover page p.1 | L1-NUM-01, L1-VAT-02, L1-VAT-06 |
| ITA 2058 authenticated and in force 2058-12-29 BS (18 April 2002), "immediately" | verified | Law Commission text p.1 | L1-TDS-01 v1 `effective_from` |
| ITA Schedule-2 governs depreciation deductions | verified (location only) | `income-tax-act-2058-en-fy2083-84-unofficial.pdf` p.119 | L1-FA-01 (not testable) |

## Attempted but not verified

| Fact sought | Attempt (2026-10-29) | Result | Consequence |
|---|---|---|---|
| NFRS for SMEs 2017 section numbering in the Nepal edition | `asbnepal.gov.np` (direct download of the ASB carve-out on SMEs 2081 and of the standard) and a web search | the ASB site timed out; no copy of the Nepal edition found | NFRS citations keep status `secondary`; the identities they accompany are unaffected (D-12) |
| Date of the Finance Act that changed rent TDS from 15 % to 10 % and the deposit period from 15 to 25 days | web search; Law Commission and consolidation texts | not found in an official source | the boundary between L1-TDS-01 v1 and v2 is `effective_from_verified: false`; dates between 18 April 2002 and 17 July 2026 resolve to v1 with status `unverified` |
| VAT Rules 2053 invoice-content rule (buyer PAN) | not in the local sources | used the Electronic Billing Procedure's Schedule 6 instead (official) | L1-VAT-06 is `verified` on the procedure |

## Effective dates in the registry

`effective_from` is the earliest date for which a version's applicability to this export is evidenced; for
current rules that is 2026-07-17, the first day of FY 2083/84, because the consolidations used are "as amended
to FY 2083/84". The legal commencement, where known, is in `edition_or_effective_from`. A record dated outside
every version's period is `not_applicable` (`registry.Rule.resolve`), never a pass. All records in the export
fall inside FY 2083/84, so the current versions apply throughout; the historic rent-TDS version exists to
demonstrate and test the versioned registry (`tests/test_registry.py`).

## Not testable on the dataset

| Rule | Why |
|---|---|
| L1-VAT-07 abbreviated invoice limit | no abbreviated invoices; source secondary only |
| L1-TDS-04 TDS deposit deadline | no TDS deposits or returns in the export |
| L1-FA-01 depreciation | no fixed assets or depreciation |
| L1-TDS-01 v1 (historic wording) | superseded before the data period |

These rules are implemented and unit-tested on fixtures but report "not testable on the dataset".
