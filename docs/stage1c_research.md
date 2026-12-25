# Stage 1C / Phase 6 Research & Critical Validation Brief (`d06` Kinship-to-Payroll & `d07` Equity-to-Procurement)

Grounded against [SPEC.md](../SPEC.md), [src/ingest/irs990.py](../src/ingest/irs990.py), and [src/ingest/usaspending.py](../src/ingest/usaspending.py).

---

## 1. Upstream Bulk Data Reality Check

### A. OPM Civil Service Payrolls (1973–2026)
* **Source & Format:** BuzzFeed News FOIA release of OPM Central Personnel Data File (CPDF, 1973–2016) at `https://archive.org/details/opm-federal-employment-data` (~30 GB compressed). Modern quarterly extracts (`FedScope`/EHRI) strip employee names unless obtained via bespoke FOIA.
* **Critical USAID Gotchas:**
  1. **Foreign Service Excluded:** Foreign Service officers at State and USAID are managed on separate statutory personnel systems and are **excluded** from OPM CPDF / FedScope entirely.
  2. **Exemption 6 Redactions:** OPM routinely replaces names with `"NAME WITHHELD BY AGENCY"` / `"Name unknown"` for sensitive overseas postings and agencies invoking FOIA Exemption 6.
* **Verdict:** Optional domestic GS/SES civil-service overlap only (1973–2016, filtered strictly to agency `AM` USAID / `ST` State); **must** be paired with Congress.gov Foreign Service nominations.

### B. Foreign Service Officers (`api.congress.gov/v3/nomination`)
* **Endpoints & Auth:** `GET https://api.congress.gov/v3/nomination/{congress}` and `/v3/nomination/{congress}/{nominationNumber}?format=json&api_key=YOUR_API_KEY` (free `api.data.gov` key).
* **Coverage & Schema:** Begins with the **97th Congress (1981–present)**. Batch USAID/State Foreign Service appointment/promotion lists contain full names (usually with middle names/initials and home states) inside nomination list text—clean deterministic regex extraction.
* **Verdict:** **Tier A** — clean, zero-CAPTCHA, high-signal source for USAID/State Foreign Service biographical locks (1981–2026).

### C. Plum Book (1996–2024+) & OGE Form 278e
* **Plum Book:** Quadrennial archives on `govinfo.gov` (`1996–2024`) plus structured live updates via `https://plum.opm.gov` (PLUM Act). **Tier A.**
* **OGE Form 278e (`extapps2.oge.gov`):** **Hard gate.** No open bulk dump; requires completing electronic OGE Form 201 (`5 U.S.C. § 13107(c)`), gated by **CAPTCHA**, and delivers mostly scanned/flattened PDFs. **Skip for bulk ingestion** (log `UNSCREENED_ARTIFACT_GAP` if needed on a Phase 5 dossier).

### D. Congressional Committee Rosters (1947–2026) & Staff Payrolls
* **Committee Rosters (`1947–2026`, Tier A):**
  * `1947–1992` (80th–102nd): Garrison Nelson (`web.mit.edu/17.251/www/data_page.html`)
  * `1993–2016` (103rd–114th): Stewart & Woon (MIT / Voteview)
  * `1993–2026` (103rd–119th): `unitedstates/congress-legislators` + `judgelord/committees`
* **Congressional Staff Payrolls:**
  * **House Statement of Disbursements (`disbursements.house.gov`):** Official quarterly **bulk CSVs**, zero CAPTCHA. **Tier A.**
  * **Senate Secretary Semi-Annual Report:** Official releases are **PDF-only** (thousands of pages; clean CSVs are behind commercial LegiStorm). **Tier B (defer).**

### E. FEC Schedule A Individual Contributions (1979–2026)
* **URLs & Schema:** `https://www.fec.gov/files/bulk-downloads/{YYYY}/indiv{YY}.zip` (`itcont.txt`) + `indiv_header_file.csv` (`NAME`, `CITY`, `STATE`, `ZIP_CODE`, `EMPLOYER`, `OCCUPATION`, `TRANSACTION_DT`, `TRANSACTION_AMT`).
* **Size:** Recent 2-year cycles are **3–4 GB compressed each** (>100 GB unzipped across 1980–2026). **Must stream-filter in memory** strictly to `EMPLOYER` matching USAID/State/DFC/Tier-2 NGOs or seed rosters. **Tier A (scoped stream).**

### F. Kinship Sources (`Wikidata` + `LittleSis` + Obituaries)
* **Wikidata (CC0 1.0 Public Domain):** Scoped SPARQL (`P22`/`P25`/`P26`/`P40`/`P3373` anchored on `P1157` Bioguide ID) takes <10 lightweight queries. **Tier A.**
* **LittleSis:** Crowdsourced power-network graph; rate-limited API (`503`) with researcher exports—treat as secondary leads only. **Tier B.**
* **Private Family Obituaries:** Severe PII/defamation/doxxing risk, WAF/paywalls, and high homonym noise. **Skip.**

### G. Congressional Financial Disclosures (2008–2026)
* **House Clerk (`disclosures-clerk.house.gov/public_disc/financial-pdfs/{YEAR}FD.zip`):** Contains clean machine-readable XML/TXT filing indices (`DocID`, filer, type, date) (**Tier A**), but underlying PTR/FD filings (`/public_disc/ptr-pdfs/{YEAR}/{DocID}.pdf`) are **PDFs** (mix of digital and scanned/handwritten, **Tier B**).
* **Senate eFD (`efdsearch.senate.gov`):** 2012–2026 electronic filings are HTML tables (older filings are scanned PDFs), gated by a statutory terms checkbox (`5 U.S.C. § 13107`), CSRF/session cookies, and bot detection. **Tier B** (scope strictly to SFRC / SAC-SFOPS members via guardrailed Phase 4 harvester; log `UNSCREENED_ARTIFACT_GAP` on WAF/CAPTCHA).
* **Open Mirrors Dead:** `house-stock-watcher` and `senate-stock-watcher` are shut down / `403`.

### H. Corporate Parent↔Subsidiary Trees (`SEC Exhibit 21` + `USAspending`)
* **CorpWatch EX-21:** **Deprecated / dead** (stopped early 2025). Do not rely on it.
* **SEC EDGAR Exhibit 21:** Free direct EDGAR bulk (`10-K` -> `EX-21`, 10 req/s polite `User-Agent`). **Tier A (scoped to awarded tickers/CIKs).**
* **USAspending Native Parent & NAICS Fields (Pre-Backfill Patch Needed):** Raw CSVs already contain `recipient_parent_uei`, `recipient_parent_duns`, `recipient_parent_name`, `naics_code` (primes) and `prime_awardee_parent_uei`, `subawardee_parent_uei`, `subawardee_parent_name`, `prime_award_naics_code` (subawards).

### I. Form 990 Part VII Section B (`>$100k` Top 5 Independent Contractors)
* **Verified IRS MeF XML Tags (Pre-Backfill Patch Needed):**
  * **2013+ MeF:** `<ContractorCompensationGrp>` (`ContractorName`/`BusinessName`/`BusinessNameLine1Txt` or `PersonNm`, `ContractorAddress`/`USAddress`, `ServicesDesc`, `CompensationAmt`)
  * **Pre-2013 MeF:** `<Form990PartVIISectionB>` / `<ContractorCompensation>` (`NameOfContractor`/`NameBusiness`/`BusinessNameLine1`, `AddressUS`, `DescriptionOfServices`, `Compensation`)

---

## 2. Structural, Methodological & Legal Blind Spots

1. **Commercial Procurement Blind Spot in `d07`:** Under `2 CFR Part 170` & `2 CFR § 200.331`, prime grant recipients (most USAID NGOs) report only first-tier programmatic **subrecipients** (`>= $30k`); commercial vendor purchases of hardware/commodities (plumbing, IT, supplies) are **completely exempt from FSRS reporting**. Under `FAR 52.204-10`, contracts exclude 2nd/3rd-tier suppliers, `< $30k`, and multi-contract vendor agreements. Form 990 Part VII-B covers only the top 5 `>$100k` *service* contractors. Tag downstream hardware supply chains explicitly as `SUPPLY_CHAIN_VENDOR_UNOBSERVABLE`.
2. **Homonym & Statistical Confounding:**
   * `d06` requires a strict **Biographical Lock** (>= 2 independent anchors beyond normalized name: middle name/initial + state/ZIP5 + temporal/employer continuity or `Bioguide`/`Wikidata QID`).
   * `d07` must exclude EIFs/mutual funds/ETFs/Treasuries/blind trusts (single-issuer direct holdings only) and stratify its null baseline by `(committee_jurisdiction, market_cap_decile, fiscal_year, PSC/NAICS_sector)` to avoid flagging S&P 500 mega-cap co-movement.
3. **Statutory Restriction (`5 U.S.C. § 13107(c)`):** OGE/House/Senate financial disclosure reports are statutorily barred from commercial reuse. **Never** export Stage 1C financial-disclosure tables into public `CC0-1.0` Hugging Face repos (`src/ingest/export_hf.py`).

---

## 3. Recommended Stage 1C Parquet Tables (~0.9–1.6 GB ZSTD Total)

| Table | Horizon | Sort Key | Est. Size | Tier |
| :--- | :--- | :--- | ---: | :--- |
| `congress_committees.parquet` | 1947–2026 | `congress, chamber, committee_code, bioguide_id` | ~5 MB | Tier A |
| `foreign_service_noms.parquet` | 1981–2026 | `congress, received_date, nominee_name_norm` | ~15 MB | Tier A |
| `plum_appointees.parquet` | 1996–2026 | `edition_year, agency_code, person_name_norm` | ~10 MB | Tier A |
| `house_staff_payroll.parquet` | 2009–2026 | `fiscal_year, quarter, office_id, payee_name_norm` | ~250–400 MB | Tier A |
| `fec_fa_contributors.parquet` (stream-filtered) | 1980–2026 | `cycle_year, state, zip5, name_norm` | ~400–800 MB | Tier A |
| `wikidata_kinship_public.parquet` | 1947–2026 | `subject_bioguide_id, relation_type, relative_name_norm` | ~2 MB | Tier A |
| `house_fd_index.parquet` | 2008–2026 | `filing_year, filing_type, doc_id` | ~5 MB | Tier A |
| `sec_exhibit21_tree.parquet` (scoped) | 2001–2026 | `parent_cik, filing_year, subsidiary_name_norm` | ~30–60 MB | Tier A |
| *(Optional)* `opm_cpdf_fa_civil.parquet` (`AM`/`ST`) | 1973–2016 | `snapshot_year, agency_code, name_norm` | ~150–250 MB | Tier B |

### Immediate Pre-Backfill Patches Recommended Now (Zero Re-Stream Cost)
1. **`src/ingest/usaspending.py`**: Add `recipient_parent_uei`, `recipient_parent_duns`, `recipient_parent_name(_norm)`, `naics_code` (primes) and `prime_awardee_parent_uei`, `subawardee_parent_uei`, `subawardee_parent_name(_norm)`, `prime_award_naics_code` (subawards).
2. **`src/ingest/irs990.py`**: Add `irs990_schedules_part7b.parquet` (`ContractorCompensationGrp` / `Form990PartVIISectionB`) in the same XML pass before running the full 1982–2026 990 backfill.
