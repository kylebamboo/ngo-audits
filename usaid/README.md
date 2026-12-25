---
license: cc0-1.0
pretty_name: "USAID Full-History Public Ledger (1946–2026)"
language:
  - en
task_categories:
  - tabular-classification
  - other
tags:
  - usaid
  - foreign-assistance
  - usaspending
  - federal-spending
  - single-audit
  - irs-990
  - doge
  - public-records
  - parquet
  - duckdb
configs:
  - config_name: foreign_assistance
    data_files:
      - split: train
        path: data/foreign_assistance/*.parquet
  - config_name: usaspending_prime
    data_files:
      - split: train
        path: data/usaspending_prime/**/*.parquet
  - config_name: usaspending_subawards
    data_files:
      - split: train
        path: data/usaspending_subawards/**/*.parquet
  - config_name: doge_receipts
    data_files:
      - split: train
        path: data/doge_receipts/*.parquet
  - config_name: fac_single_audits
    data_files:
      - split: train
        path: data/fac_single_audits/*.parquet
  - config_name: fac_entity_identifiers
    data_files:
      - split: train
        path: data/fac_entity_identifiers/*.parquet
  - config_name: irs_eo_bmf
    data_files:
      - split: train
        path: data/irs_eo_bmf/*.parquet
  - config_name: irs990_core
    data_files:
      - split: train
        path: data/irs990_core/**/*.parquet
  - config_name: irs990_schedules_part7
    data_files:
      - split: train
        path: data/irs990_schedules_part7/**/*.parquet
  - config_name: irs990_schedules_part7b
    data_files:
      - split: train
        path: data/irs990_schedules_part7b/**/*.parquet
  - config_name: irs990_schedules_f
    data_files:
      - split: train
        path: data/irs990_schedules_f/**/*.parquet
  - config_name: irs990_schedules_i
    data_files:
      - split: train
        path: data/irs990_schedules_i/**/*.parquet
  - config_name: irs990_schedules_j
    data_files:
      - split: train
        path: data/irs990_schedules_j/**/*.parquet
  - config_name: irs990_schedules_l
    data_files:
      - split: train
        path: data/irs990_schedules_l/**/*.parquet
  - config_name: irs990_schedules_r
    data_files:
      - split: train
        path: data/irs990_schedules_r/**/*.parquet
  - config_name: normalized_awards_idv_parents
    data_files:
      - split: train
        path: data/normalized_awards_idv_parents/*.parquet
  - config_name: normalized_awards_child_orders
    data_files:
      - split: train
        path: data/normalized_awards_child_orders/*.parquet
  - config_name: normalized_awards_standalone
    data_files:
      - split: train
        path: data/normalized_awards_standalone/*.parquet
  - config_name: normalized_v_idv_family_rollup
    data_files:
      - split: train
        path: data/normalized_v_idv_family_rollup/*.parquet
  - config_name: normalized_bridge_doge_to_usaspending
    data_files:
      - split: train
        path: data/normalized_bridge_doge_to_usaspending/*.parquet
  - config_name: normalized_unified_subawards
    data_files:
      - split: train
        path: data/normalized_unified_subawards/*.parquet
  - config_name: normalized_entity_crosswalk
    data_files:
      - split: train
        path: data/normalized_entity_crosswalk/*.parquet
  - config_name: normalized_cross_ledger_reconciliation_summary
    data_files:
      - split: train
        path: data/normalized_cross_ledger_reconciliation_summary/*.parquet
  - config_name: dol_ebsa_all_us_esops_annual
    data_files:
      - split: train
        path: data/dol_ebsa_all_us_esops_annual/*.parquet
  - config_name: sam_crosswalk_entities
    data_files:
      - split: train
        path: data/sam_crosswalk_entities/*.parquet
  - config_name: sam_shared_address_clusters
    data_files:
      - split: train
        path: data/sam_shared_address_clusters/*.parquet
  - config_name: sam_authoritative_ein_matches
    data_files:
      - split: train
        path: data/sam_authoritative_ein_matches/*.parquet
  - config_name: detector_leads_d01_vanishing_field_dollar_leads
    data_files:
      - split: train
        path: data/detector_leads_d01_vanishing_field_dollar_leads/*.parquet
  - config_name: detector_leads_d02_termination_ledger_mismatch_leads
    data_files:
      - split: train
        path: data/detector_leads_d02_termination_ledger_mismatch_leads/*.parquet
  - config_name: detector_leads_d03_award_reincarnation_leads
    data_files:
      - split: train
        path: data/detector_leads_d03_award_reincarnation_leads/*.parquet
  - config_name: detector_leads_d04_capacity_and_notch_bunching_leads
    data_files:
      - split: train
        path: data/detector_leads_d04_capacity_and_notch_bunching_leads/*.parquet
  - config_name: detector_leads_d05_table_clone_and_entropy_leads
    data_files:
      - split: train
        path: data/detector_leads_d05_table_clone_and_entropy_leads/*.parquet
  - config_name: detector_leads_d10_co_located_hybrids_and_vendor_self_dealing_leads
    data_files:
      - split: train
        path: data/detector_leads_d10_co_located_hybrids_and_vendor_self_dealing_leads/*.parquet
  - config_name: detector_leads_entity_surprise_rankings
    data_files:
      - split: train
        path: data/detector_leads_entity_surprise_rankings/*.parquet
  - config_name: detector_leads_closed_flow_triangles
    data_files:
      - split: train
        path: data/detector_leads_closed_flow_triangles/*.parquet
---

# USAID Full-History Public Ledger (1946–2026)

A normalized, Zstandard-compressed (`ZSTD`) Apache Parquet archive of U.S. public-domain records covering **U.S. Agency for International Development (USAID, agency `072`)** foreign assistance flows, prime awards, pass-through Single Audits, scoped nonprofit Form 990 filings, and 2025–2026 termination receipts (including Department of State `019` and U.S. International Development Finance Corporation `077` transfer/continuity context).

All files are sorted by canonical join keys and structured for zero-copy querying with **DuckDB**, **PyArrow**, or Hugging Face **`datasets`**.

---

## Dataset Configs (Subsets)

| Config Name | Horizon | Scope & Filter | Sort Key (`ORDER BY`) | Upstream Public Source |
| :--- | :--- | :--- | :--- | :--- |
| `foreign_assistance` | 1946–2026 | USAID-managed/funded & full U.S. foreign-assistance country/sector obligations & disbursements (nominal + constant dollars) | `fiscal_year, managing_agency_id, country_code` | [ForeignAssistance.gov](https://foreignassistance.gov/data) (`us_foreign_aid_complete.csv`) |
| `usaspending_prime` | 2001–2026 | Prime contracts, IDVs, grants, and cooperative agreements where awarding or funding agency is `072` (USAID), `019` (State), or `077` (DFC), or Assistance Listing matches `98.*`, `19.*`, `77.*` | `generated_unique_award_id, action_date, modification_number` | [USAspending.gov](https://www.usaspending.gov/download_center/award_data_archive) |
| `doge_receipts` | 2025–2026 | Reported termination receipts & payments from `api.doge.gov` filtered/tagged for USAID, State, and foreign-assistance agencies (`is_usaid_related`) | `kind, agency, award_identifier` | [api.doge.gov](https://api.doge.gov) |
| `fac_single_audits` | 1998–2026 | Unified Census Historic (1998–2015) + GSA (2016–2026) Single Audit award rows carrying `98.*`, `19.*`, or `77.*` CFDA/ALN prefixes | `auditee_ein, audit_year, cfda_number` | [Federal Audit Clearinghouse](https://www.fac.gov/data/download/) |
| `fac_entity_identifiers` | 1998–2026 | Cross-era `EIN ↔ DUNS ↔ UEI` identifier table for audited entities appearing in `fac_single_audits` | `auditee_ein, auditee_uei, auditee_duns, audit_year` | [Federal Audit Clearinghouse](https://www.fac.gov/data/download/) |
| `irs990_core` | 2019–2026 | Scalar financial summaries (Part VIII/IX totals, Schedule F/L flags) for e-filed Form 990s in the USAID/foreign-activity cohort | `ein, tax_period_end` | [IRS Form 990 TEOS XML](https://www.irs.gov/charities-non-profits/form-990-series-downloads) |
| `irs990_schedules_part7` | 2019–2026 | Form 990 Part VII officer/key-employee compensation & hours for the scoped foreign-assistance cohort | `ein, tax_period_end` | IRS TEOS XML |
| `irs990_schedules_f` | 2019–2026 | Form 990 Schedule F Part I regional expenditures & Part II foreign grants for the scoped cohort | `ein, tax_period_end` | IRS TEOS XML |
| `irs990_schedules_l` | 2019–2026 | Form 990 Schedule L Part IV related-party business transactions for the scoped cohort | `ein, tax_period_end` | IRS TEOS XML |

Check `manifest.json` at the root of this repository for exact current partition coverage, row counts, byte sizes, and SHA-256 checksums.

---

## Quickstart Usage

### Load with Hugging Face `datasets`
```python
from datasets import load_dataset

# Load USAID/State/DFC prime award transactions
prime = load_dataset("kylebamboo/usaid-full-history", name="usaspending_prime", split="train")

# Load ForeignAssistance.gov historical ledger (1946–2026)
fa = load_dataset("kylebamboo/usaid-full-history", name="foreign_assistance", split="train")
```

### Query directly with DuckDB (zero copy over Parquet)
```sql
SELECT
    fiscal_year,
    awarding_agency_code,
    COUNT(DISTINCT generated_unique_award_id) AS unique_awards,
    ROUND(SUM(federal_action_obligation) / 1e9, 3) AS net_obligations_bn
FROM read_parquet('data/usaspending_prime/**/*.parquet', union_by_name=true)
WHERE awarding_agency_code = '072' OR funding_agency_code = '072'
GROUP BY 1, 2
ORDER BY 1;
```

---

## Known Data Caveats & Historical Fault Lines

1. **IDV Parents vs. Child Orders:** In `usaspending_prime`, master IDIQs (`generated_unique_award_id LIKE 'CONT_IDV_%'`) carry `base_and_all_options_value` ceilings while actual exercised obligations sit on child task/delivery orders (`parent_award_piid IS NOT NULL`). Do not sum parent ceilings and child obligations together.
2. **Pre-DATA-Act `NULL` Outlays:** `total_outlayed_amount` is `NULL` on ~99% of pre-FY2017 awards and many FY2024–2026 transactions where File C reporting is pending. Treat `NULL` as `UNKNOWN_PRE_FILE_C` rather than `$0` disbursed.
3. **Entity Classes & Redacted Placeholders:** For-profit Beltway contractors (e.g., Chemonics, DAI, Tetra Tech, Abt) and foreign/multilateral recipients (e.g., UN WFP, WHO) do not file IRS Form 990s or FAC Single Audits. Redacted USAspending placeholders (`MISCELLANEOUS FOREIGN AWARDEES` / `LN9PU5M2YZN5`, `DOMESTIC AWARDEES UNDISCLOSED` / `KA5HQCLKUVW1`) represent aggregated anonymized recipients and must not be merged as single organizations.
4. **DUNS $\rightarrow$ UEI Cutover (April 2022):** Legacy DUNS disappears after FY2022 while USAspending backfilled SAM UEIs across most historical contract records. Use `fac_entity_identifiers` for deterministic `EIN ↔ DUNS ↔ UEI` bridging on U.S. nonprofits.
5. **FASB ASU 2016-14 (`ASC 958`) & Two-Arm Decoupling (`v1.2` -> `v1.3a`):** Effective for fiscal years beginning after December 15, 2017 (`tax_period_end >= 2018-12-15`—hitting FY2019 returns for Sept 30 / June 30 USAID implementers), ASU 2016-14 shifted HR, payroll, budgeting, and grant-reporting support from Program Services into Management & General on Form 990 Part IX. In `v1.3a`, `normalized_asu_2016_14_adoption_overrides` scans `252` `TY2016–2019` IRS TEOS XMLs for Part X two-class net-asset tags (`NoDonorRestrictionNetAssetsGrp`, `NoDonorRstrNetAssestsEOYAmt`), confirming `0` early adopters in `TY2016–2017` and sharpening `d01_v4` to **`14` leads (`7.0x` enrichment, `3.61%` empirical FDR)**.
6. **`v1.3a` Normalizer Upgrades (Zero-Download):**
   - **Recursive 3-Tier IDV Rollups & Shared `MATOC` Pool Caps:** `normalized_v_idv_family_rollup` walks parent chains up to depth 4 with cycle guards and groups `226` multi-award shared `MATOC` pools (`839` prime holders), eliminating **`$534.54B`** of naive shared-ceiling multiplication (`$688.48B` -> `$153.93B`) while holding exact **`$0.00`** `DECIMAL(18, 2)` control-sum diff across `$704.75B`.
   - **4-Tier Pre-2017 Outlay Recovery Cascade:** Preserves raw `cumulative_outlays` and `REPORTED_FILE_C` untouched while adding provenance-tagged `effective_outlay_usd` + `outlay_source`, recovering **`$238.93B`** in pre-DATA-Act outlays (`$135.41B` `CONVERGED_31USC1552_CLOSED`, `$93.62B` `IMPUTED_FA_DISBURSEMENT`, `$9.90B` `IMPUTED_FAC_SEFA`) and isolating `PENDING_RECENT_FILE_C` (`$78.62B`) from `UNOBSERVED_LEGACY` (`$39.48B`, `5.7%`).
   - **Non-FAC `DUNS <-> UEI` Continuity & `REDACTED_AGGREGATE_BUCKET` Quarantine:** Mined `417` non-novated award lifecycles crossing `2022-04-04` plus dual parent pairs, raising `FOR_PROFIT` `DUNS -> UEI` continuity to **`99.93%` (`4,093 / 4,096`)** and quarantining `10` redacted placeholders (`LN9PU5M2YZN5`, `KA5HQCLKUVW1`) as non-merged `REDACTED_AGGREGATE_BUCKET` singletons.
   - **Diagnostic `d08_redaction_share_drift`:** Evaluates sustained within-cell `(awarding_office_code, pop_country_code)` masking regime jumps (`>= +25 pp`, `>= $10M/yr`) against a 200x temporal permutation null; surfaces `7` diagnostic cells (`3.5x` enrichment, `7.57%` FDR) and fails closed (not promoted to public leads).
7. **`v1.3b` Beltway For-Profit Prime Pack (`DOL Form 5500` + `SEC EDGAR`):**
   - **DOL EFAST2 Form 5500 (`2009–2025`, `dol_form5500_*` & `dol_forprofit_erisa_annual`):** Streams EBSA `Latest` FOIA ZIPs (`11,158` deduplicated filings, `18,829` Schedule C outside service-provider rows, `4,924` ERISA annual sponsor-years across `637` sponsors and `76` ESOP sponsors including `Chemonics Holdings`, `DAI ESOP, Inc.`, and `Abt Global`). Computes `us_active_headcount_proxy = MAX(tot_active_partcp_cnt)` across broad-based plans (never summing overlapping 401(k)/ESOP/medical plans) plus `Schedule H` appraised ESOP equity (`EMPLR_SEC_EOY_AMT`), acquisition debt, and Part IV compliance flags.
   - **SEC EDGAR (`sec_prime_entities`, `sec_prime_financials`, `sec_exhibit21_subsidiaries`, `sec_form4_insider_trades`):** Covers `15` flagship public Beltway primes (`TTEK`, `ICFI`, `MMS`, `BAH`, `LDOS`, `ACM`, `AMTM`, `KBR`, `PSN`, `ACN`, `GIB`, `SAIC`, `CACI`, `J`, `FLR`) with `165` annual 10-K XBRL + `DEF 14A` `ecd:PeoTotalCompAmt` rows, `1,488` Exhibit 21 subsidiaries, and `1,148` Form 4 insider transactions (`98` Code `'S'` open-market sales, `77` Rule `10b5-1` flagged, `322` Code `'F'` tax-withholding dispositions excluded).
   - **Two-Arm For-Profit Detector (`d09`) & `packs/for_profit_prime.yaml`:** Auto-mounts the 4-item For-Profit Harmless Accounting Checklist (`FAR` contract-type mix, non-U.S. ERISA exclusion, `federal_fa_revenue_share` portfolio diversification, Rule `10b5-1` / statutory ESOP diversification); live `d09` screens `574` high-inflow `FOR_PROFIT` primes cleanly (`0` false positives, fail-closed).
8. **`v1.4` Zero-Network Full-Market SEC Expansion & FPDS Ceiling-Delta Fix:**
   - **FPDS IDV Ceiling Delta Fix (`awards.py`):** Changed `max_ceiling_value` from `MAX(base_and_all_options_value)` to `SUM(base_and_all_options_value)` (matching FPDS per-modification delta semantics), correcting multi-modification master IDIQs such as `GHSC-PSM` (`CONT_IDV_AIDOAAI1500004_7200`: `$9.50B` Mod 0 + `$3.21B` Mod 13 bridge = `$12.71B` authorized ceiling, `+$1.92B` headroom over `$10.79B` child orders) while holding exact `$0.00` obligation control sums.
   - **Full-Market Two-Tier SEC Index (`sec_cik_ein_index`, `sec_matched_vendor_financials`):** Added `44,262` SEC operating registrants (`33,596` hard `CIK ↔ EIN` links, `8,032` tickers, `1.27 MB` ZSTD) and `3,366` annual XBRL financial rows across `396` matched commercial vendors (`407` NGO `Part VII-B` contractors, `91` federal primes, `39` DOL sponsors, `8` sub-awardees; `0.09 MB` ZSTD), reclassifying `+124` corporate entities into `FOR_PROFIT` (`25,933` total).
9. **`v1.4b` Nationwide U.S. ESOP Peer Baseline & `d09c` `IRC § 409(o)` Calibration:**
   - **Nationwide EBSA ESOP Universe (`dol_ebsa_all_us_esops_annual`, `2019–2025`):** Streamed `53,272` plan-year rows across **`9,940` unique U.S. ESOP sponsors** nationwide (`2.01 MB` ZSTD) with `Schedule H` employer securities, net income, distributions, `Line 2l` asset transfers, `Schedule C` fees, and `(asset_decile, participant_decile)` peer strata.
   - **Size-Matched Peer Permutation Gate (`d09c_esop_peer_stress`):** Across `3,081` eligible U.S. ESOPs (`>= $5M` peak stock, `>= 100` active), the nationwide `IRC § 409(o)` liquidity-cliff base rate is **`1.62%` (`50 / 3,081`)** vs. **`15.0%` (`3 / 20`, `9.25×` base rate)** among foreign-assistance ESOP primes (`FDR = 4.93% < 5%`, `enrichment = 3.00×` vs `5.0×` promotion bar, fail-closed), flagging `Chemonics Holdings`, `DAI ESOP`, and `Highlight Technologies` (`261329304`, `-78.5%` equity, `1.76%` payout).
10. **`v1.5` CC0 `SAM.gov` Public V2 Street/CAGE Bridge & `AuthoritativeEin` Crosswalk:**
   - **Physical Street & CAGE Enrichment (`sam_crosswalk_entities`, `sam_shared_address_clusters`):** Stream-filtered from `piercewetter3/irs-990-parsed` (`CC0-1.0`), attaching `CAGE` codes (`29,587`) and exact physical street addresses (`30,472 / 30,472`) across `entity_crosswalk` UEIs and isolating `781` deterministic multi-UEI shared-address clusters (e.g., `44 FARNSWORTH ST BOSTON MA` hybrid `FOR_PROFIT` + `US_501C3` JSI/World Education cluster; `4800 WESTFIELDS BLVD CHANTILLY VA` 8-UEI PAE/Amentum/DynCorp cluster).
   - **Authoritative EIN Bridge (`sam_authoritative_ein_matches`):** Resolves `3,020` unique EINs for `entity_crosswalk` entities lacking EINs and `4,330` unique EINs for Form 990 `Part VII-B` (`>$100k`) contractors while strictly quarantining ambiguous multi-EIN name collisions (`AMBIGUOUS_MULTI_EIN`).
   - **State Corporate Registry Fence:** Local state Secretary of State extracts (`PA`, `NY`, `CO`, `CT`, `OR`, `TX`, `FL`) under `data/parquet/state_registries/` are **strictly excluded** from this public Hugging Face dataset via hard fence in `export_hf.py`.
11. **`v1.6` `d10` Co-Located Twin-Shell Hybrids, Same-Roof FSRS Loops & Physical ZIP5 Disambiguation:**
   - **Physical `(state, zip5)` Disambiguation & Commercial RA Tagging:** Rescued `+108` quarantined `Part VII-B` contractor collisions (`75` EINs) and `+19` crosswalk collisions (`19` EINs) via unique `(state, zip5)` match (`ZIP5_DISAMBIGUATED_EIN`), while tagging commercial registered-agent / coworking hubs as `COMMERCIAL_RA_OR_COWORKING`.
   - **`d10_co_located_hybrids_and_vendor_self_dealing` (Passed M3 Gate: `10.0×` enrichment, `1.10%` FDR, `p = 0.00498`):** Emits `26` public leads across non-RA `PHYSICAL_HQ_CLUSTER` addresses (`16` `d10a` co-located `US_501C3` + `FOR_PROFIT` hybrid clusters `>= $25M`, led by `44 FARNSWORTH ST` `$6.14B` with `$284.45M` Part VII-B & `$59.09M` Schedule L cross-boundary flows; `10` `d10b` same-roof `FSRS` sub-award loops `>= $1M`, led by `$254.54M` CEPPS $\rightarrow$ IRI and `$12.65M` JSI $\rightarrow$ World Education; `0` false-positive `d10c` leads after filtering foreign qualifications and 501(c)(3) hospital/university trustee interlocks).
12. **`v1.7` Anti-Whale Orthogonal Surprise Ranker, Typed Closed-Triangle Engine & Double-Blind `Index = 100.00` Mode:**
   - **Scrutiny-Discounted Orthogonal Surprise (`detector_leads_entity_surprise_rankings`):** Scores **`9,110` active entities** (`>= $1M` const-2026, rescuing `77` quarantined active UEIs including Chemonics & FHI 360 while excluding `REDACTED_AGGREGATE_BUCKET` and placeholder DUNS `000000001`/`000010001`, bridging `d02` DOGE leads to UEIs, and neutralizing SBA 8(a)/ANC statutory sole-source firms) across 6 orthogonal custodian families via Cauchy Combination Test + Effective-DOF Fisher survival + archetype-specific `ScrutinyIndex` + per-archetype Benjamini-Hochberg FDR.
   - **Typed Closed Flow-Control Triangles (`detector_leads_closed_flow_triangles`):** Replaces open multi-hop person chains with **`264` closed flow-control triangles** (`14` `M2` same-roof FSRS loops with `action_date`-clamped years + `250` `M3` undisclosed shared-officer `Schedule I × Part VII-A` grant triangles), weighted by exact typed multipartite Chung-Lu surprise bits and multi-ledger bidirectional exclusivity.
   - **Public XML Narrative Hydrator & Double-Blind `Index = 100.00` Packetizer:** Extracts `<SupplementalInformationDetail>` from IRS TEOS Form 990 XMLs (`Schedules L/R/O`) + DOL Form 5500 `FINAL_FILING_IND` / `Schedule H Line 2l` plan-migration flags (confirming `John Snow, Inc.` `04-2578580` `PN 002` migrated into `JSI Research & Training` `04-2679824` in PY2023 while `World Education` `13-1804349` filed `FINAL_FILING_IND = 1`) and enables isolated, zero-leakage `Index = 100.00` Round-1 adjudication.

---

## Licensing, Attribution & Responsible Use

### Source Attribution
- **U.S. Federal Public Domain (`CC0-1.0` compatible):** Direct federal bulk disclosures from [ForeignAssistance.gov](https://foreignassistance.gov/data), [USAspending.gov](https://www.usaspending.gov/download_center/award_data_archive), [Federal Audit Clearinghouse (`FAC.gov`)](https://www.fac.gov/data/download/) (Census Historic `1998–2015` & GSA `2016–2026`), [IRS Form 990 TEOS XML](https://www.irs.gov/charities-non-profits/form-990-series-downloads) (`2024–2026`), [IRS EO Business Master File (`EO BMF`)](https://www.irs.gov/charities-non-profits/exempt-organizations-business-master-file-extract-eo-bmf), [api.doge.gov](https://api.doge.gov), and CC0-1.0 `SAM.gov` Public V2 / `AuthoritativeEin` Parquet extracts from [`piercewetter3/irs-990-parsed`](https://huggingface.co/datasets/piercewetter3/irs-990-parsed).
- **Third-Party Archival / Research Compilations (Explicit Attribution Required):**
  - **Urban Institute National Center for Charitable Statistics (`NCCS`) Merged Core Files (`1987–2008`):** Historical pre-e-file Form 990 core financial tables compiled by the Urban Institute NCCS (`ODC-By` / attribution norm).
  - **Nonprofit Open Data Collective (`NODC`) `efile_v3_1` (`2009–2023`):** Harmonized Form 990 e-file XML/Parquet extracts compiled by the Nonprofit Open Data Collective (`CC-BY` / attribution norm).
  - **AidData / DECfinder:** Referenced for USAID evaluation metadata indexes (`CC-BY`).
- **Statutory Fence (`5 U.S.C. § 13107(c)`):** Congressional and executive-branch personal financial disclosures (House Clerk FD/PTR, Senate eFD, OGE Form 278e) are **strictly excluded** from this public repository.

### Responsible Use
This archive publishes documentary extracts strictly for reproducible empirical research and accounting reconciliation; numerical discrepancies across federal ledgers often reflect normal accounting mechanics (e.g., NICRA indirect rates, multi-year forward funding, U.S.-procured commodities, consolidated parent audits, or reporting lags) and do not imply wrongdoing.
