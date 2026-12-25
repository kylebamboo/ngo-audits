# Project Spec (v2): USAID Full-History Forensic Engine (`usaid-audit`)

## 1. Objective & Operating Constraints
Build a multi-decade forensic auditing pipeline covering U.S. foreign-assistance inflows, prime/sub-award pass-throughs, NGO tax filings, Single Audits, and reported termination receipts across the historical archive (1946–2026).

* **Storage Budget & Format:** Store immutable bulk ledgers in Zstandard-compressed Apache Parquet files (`COMPRESSION ZSTD`, target `128 MB`–`512 MB` per partition, pre-sorted by join keys) totaling roughly **25–35 GB on disk**. Stream-filter multi-agency archives in memory rather than unpacking raw multi-terabyte dumps.
* **Single Mutable State Backend & Lock-Free Compute:** Query Parquet files in place using ephemeral in-memory DuckDB (`:memory:`) connections. Store all mutable workflow state (`entity_crosswalk`, `entity_id_conflicts`, `entity_fuzzy_links`, `dark_edge_queue`, `harvester_budget_ledger`, `suspect_packets`, `model_verdicts`) exclusively in **PostgreSQL 16+** (`psycopg[binary,pool]` for writes; DuckDB `postgres` extension via `ATTACH ... (TYPE POSTGRES, READ_ONLY)` for Parquet-to-Postgres analytical joins). Do not create `.duckdb` database files on disk or introduce alternate catalog layers.
* **Evidentiary & Anti-Bot Standard:** Emit strictly verifiable documentary comparisons (exact XML XPaths, `generated_unique_award_id` + modification numbers, PDF page/table coordinates, and SHA-256 artifact hashes) without asserting unlawful intent, motive, or fraud. Log missing, pre-DATA-Act unobservable fields, or WAF/CAPTCHA-blocked portals explicitly as `UNSCREENED_ARTIFACT_GAP` or `UNKNOWN_PRE_FILE_C` rather than marking an entity clean or attempting anti-bot bypasses.

## 2. Repository Layout
```text
usaid-audit/
├── data/
│   ├── parquet/               # Immutable ZSTD Parquet tables + Stage 1A seed filters
│   └── artifacts/             # Content-addressed (sha256) PDFs, PPTXs, HTML snapshots
├── sql/
│   └── 001_state_schema.sql   # Single authoritative PostgreSQL state & budget schema
├── src/
│   ├── ingest/                # Stage 1A -> Stage 1B stream-filtering Parquet writers
│   ├── normalize/             # Hard-ID crosswalk, IDV/child split, era & outlay normalizers
│   ├── detectors/             # Zero-token detectors + per-detector null/reconciliation gates
│   ├── harvester/             # httpx-first + zero-LLM Browser-Use v4 CDP fallback + PPTX unpacker
│   └── adjudicate/            # Suspect Packet compiler, Buzz ACP router, 3-way diff & dossiers
├── recipes/                   # Goose YAML recipes for lab workers, cross-exam, and detector PRs
└── tests/
    ├── fixtures/              # GAO-26-108615 positives, OIG cases, clean terminated controls
    └── test_detectors.py      # Per-detector statistical null & reconciliation test runner
```

## 3. Phase 1: Two-Stage Stream-Filtered Bulk Ingestion (~26–32 GB Parquet Lake)
Phase 1 MUST run as a two-stage DAG (`Stage 1A` -> `Stage 1B`) so `irs990` schedule extraction is scoped by foreign-assistance Single Audit EINs and `USAspending` recipient pre-indices without circular dependencies. Estimated Parquet sizes below are typical ranges that vary modestly with annual filing volume.

### Stage 1A: Federal Ledgers & Seed Filter Materialization
| Target Parquet Table | Horizon | Upstream Endpoint, Archive Split & Stream Filter | Primary Key / `ORDER BY` | Est. Parquet Size |
| :--- | :--- | :--- | :--- | :--- |
| `foreign_assistance.parquet` | 1946–2026 | `https://foreignassistance.gov/data` (Complete Dataset CSV); retain current + constant-dollar obligations/disbursements, sector codes, and funding vs. managing agency fields | `ORDER BY fiscal_year, managing_agency_id, country_code` | ~0.6 GB |
| `usaspending_prime/` (by decade) | 2001–2026 | **FY2008–2026:** Stream pre-built per-agency Award Data Archive ZIPs where awarding or funding agency is `072` (USAID), `019` (State), or `077` (DFC), or CFDA/Assistance Listing matches `98.*`, `19.*`, `77.*`. **FY2001–2007:** Pre-built agency ZIPs do not exist; chunk `POST /api/v2/bulk_download/awards/` by `(fiscal_year, agency_type, agency_code, prime_award_types)`, subdividing date ranges whenever chunk counts approach API row limits. Key on `generated_unique_award_id` and retain `parent_award_piid`, `parent_generated_unique_award_id`, `award_type_code`, `idv_type_code`, `total_outlayed_amount` (nullable). | `ORDER BY generated_unique_award_id, action_date, modification_number` | ~12–15 GB |
| `usaspending_subawards.parquet` | 2011–2026 | `USAspending` sub-award archives filtered to `prime_award_unique_key` (`generated_unique_award_id`) present in `usaspending_prime` | `ORDER BY prime_award_unique_key, subawardee_uei_or_duns, subaward_action_date` | ~2–3 GB |
| `fac_single_audits.parquet` | 1998–2026 | `https://www.fac.gov/data/download/` (`2016–2026` CSVs) unified with `https://www.fac.gov/data/download/historic/` (`1998–2015` Census ZIP: `ELECAUDITHEADER`, `ELECAUDITS`, `ELECAUDITFINDINGS`, `ELECPASSTHROUGH`, `ELECEINS`, `ELECUEIS`) | `ORDER BY auditee_ein, audit_year, cfda_number` | ~2.5 GB |
| `doge_receipts.parquet` | 2025–2026 | Paginate `https://api.doge.gov` (`/savings/contracts`, `/savings/grants`, `/savings/leases`, `/payments`), capturing raw JSON, `piid`/`fain`, `fpds_link` (extracting agency/referenced IDV parameters when present), claimed `value`, claimed `savings`, and `ingested_at` | `ORDER BY kind, agency, award_identifier` | ~0.2 GB |
| `eval_and_iati_index.parquet` | 1958–2026 | Metadata index from `DECfinder` / AidData USAID evaluation mirrors + IATI Registry XML activity headers referencing USAID/State donor IDs | `ORDER BY award_identifier, publication_year` | ~0.8 GB |

**Stage 1A Completion Hook:** Before starting Stage 1B, write two compact filter artifacts:
1. `seed_fac_foreign_eins.parquet`: distinct `auditee_ein` from `fac_single_audits` with `cfda_number` prefix in `('98.', '19.', '77.')`.
2. `seed_usaspending_name_zip.parquet`: distinct `(recipient_name_norm, zip5)` for U.S.-addressed prime and sub-award recipients in `usaspending_*`.

### Stage 1B: Scoped Two-Tier IRS Form 990 Ingestion (`1982–2026`)
Stream IRS TEOS XML ZIPs (`2019–2026`), Nonprofit Open Data Collective XMLs (`2009–2018`), and NCCS Core tables (`1982–2008`) in a single pass using `lxml.etree.iterparse`:
* **Tier 1 (`irs990_core.parquet` — All Filers, ~2.0–2.5 GB):** Extract ~18 scalar summary fields per return for cohort benchmarking (`ein`, `tax_period_end`, `tax_year`, `name_norm`, `zip5`, `state`, `ntee_code`, `form_type`, `total_revenue`, `govt_grants_part_viii_1e`, `total_expenses_part_ix`, `program_expenses`, `mgmt_general_expenses`, `fundraising_expenses`, `other_fees_part_ix_11g`, `has_schedule_f_xml`, `has_schedule_l_xml`). Do NOT extract nested schedules for general domestic `govt_grants_1e > 0` filers.
* **Tier 2 (`irs990_schedules_*.parquet` — Scoped Foreign/USAID Cohort Only, ~2.5–4.0 GB):** Parse full `Part VII` (officers/contractors) and `Schedules F, I, J, L` ONLY if at least one condition holds:
  1. `ein` is in `seed_fac_foreign_eins`,
  2. Raw XML contains `<IRS990ScheduleF>` with non-zero foreign expenditures or foreign grants, OR
  3. `(name_norm, zip5)` matches `seed_usaspending_name_zip`.

## 4. Phase 2: Historical Fault-Line Normalizer (`src/normalize/`)
1. **Hard-Edge Entity Crosswalk + Conflict Quarantine (PostgreSQL `entity_crosswalk`):**
   * Run connected components **strictly on hard identifier edges** (`EIN` <-> `DUNS` <-> `UEI`) observed in `fac_single_audits` and SAM/FPDS crosswalk fields. Never include `canonical_name_norm` in transitive union-find.
   * **Cardinality Circuit Breaker:** Quarantine any `EIN` linked to `>3` unrelated `UEI`s or any `UEI`/`DUNS` linked to `>1` `EIN` (such as state university umbrellas, fiscal sponsors, or historic FAC typos) into `entity_id_conflicts` rather than merging components.
   * **Non-Transitive Tier-2 Links (`entity_fuzzy_links`):** Store `(canonical_name_norm, zip5, state)` matches between `usaspending` UEIs and `irs990_core` EINs as scored, single-hop candidate edges (`confidence_score` in `[0.0, 1.0]`, `is_transitive = FALSE`).
   * **Explicit `entity_class`:** Tag every `canonical_entity_id` as `US_501C3`, `US_OTHER_NONPROFIT`, `FOR_PROFIT`, `UNIVERSITY_OR_GOV`, `FOREIGN_OR_MULTILATERAL`, or `UNCLASSIFIED`.
2. **IDV Parent vs. Child Order Split & `NULL` Outlay State Machine:**
   * Partition `usaspending_prime` lifecycle rollups (keyed on `generated_unique_award_id`) into three non-overlapping tables so ceilings and obligations are never double-counted:
     * `awards_idv_parents`: master IDIQs/GWACs/BPAs (`CONT_IDV_%`), carrying master `idv_ceiling_value`.
     * `awards_child_orders`: task/delivery orders referencing a parent IDV, carrying exercised obligations and task outlays.
     * `awards_standalone`: definitive contracts without parent IDVs plus assistance grants/cooperative agreements (`ASST_NON_%`).
   * Expose `v_idv_family_rollup` (`idv_ceiling_value - SUM(child.net_obligated)`) for master-IDIQ termination math.
   * Assign explicit `outlay_status` on every rollup: `REPORTED_NONZERO`, `REPORTED_ZERO` (FY2019+ with File C present and `$0` outlay), or `UNKNOWN_PRE_FILE_C` (`total_outlayed_amount IS NULL` or pre-FY2019 incomplete DATA Act File C coverage).
   * Build `bridge_doge_to_usaspending` matching `(sub_tier_agency_code, norm_piid_or_fain, norm_parent_piid)`; flag `1-to-many` matches as `join_status = 'AMBIGUOUS_AWARD_KEY'` so ambiguous rows are excluded from automated summation and routed to manual/packet inspection.
3. **Pre-2011 Sub-Award Backfill & Constant-Dollar Deflation:**
   * Reconstruct `1998–2010` sub-grant edges from `fac_single_audits` (`ELECPASSTHROUGH` / `ELECAUDITS` on `98.*`, `19.*`, `77.*`) and union with `2011–2026` `usaspending_subawards` (`source_ledger = 'FAC_BACKFILL' | 'FSRS'`).
   * Deflate multi-year series to constant 2026 dollars using `foreign_assistance.parquet` deflators.

## 5. Phase 3: Zero-Token Detectors & Per-Detector Validation Gates (`src/detectors/`)
Each detector implements `DetectorPlugin.run(duckdb_conn) -> pa.Table` and `DetectorPlugin.validate(duckdb_conn) -> ValidationReport` using zero LLM tokens. Global ID shuffling is prohibited; each detector must pass its specific statistical null or deterministic reconciliation gate in `tests/test_detectors.py`:

1. **`d01_vanishing_field_dollar` (Cohort-Adjusted Domestic Retention):**
   * *Logic:* Scope to `entity_class = 'US_501C3'` with `>$5M` constant-dollar USAID/State/DFC prime + sub inflows (`2008–2026` and rolling 3-year windows). Compute `federal_fa_dependency_ratio = COALESCE(fac_98_19_77_spend, usaspending_inflow) / NULLIF(total_revenue, 0)`. Stratify commodity/U.S.-training PSC/CFDA awards separately, and bucket low-dependency mega-NGOs (`<0.35`) with large private foreign programs as `MIXED_PORTFOLIO_UNOBSERVABLE`. Flag high-dependency NGOs (`>=0.35`) exhibiting **both** bottom-decile foreign pass-through (`(sched_f_part_i_exp + sched_f_part_ii_grants) / total_expenses < 0.25`) **and** elevated domestic overhead/fee leakage (`(mgmt_general_expenses + other_fees_11g) / total_expenses >= 2.0 MAD` above cohort median, or `sched_l_related_party > 0`).
   * *Validation Gate:* Permute `(sched_f_ratio, mgmt_11g_ratio)` tuples 200x across `irs990_core` peers within `(tax_year, dependency_decile, ntee_major_group)` strata; require empirical FDR `< 0.05` and `>= 5x` tail enrichment.
2. **`d02_termination_ledger_mismatch` (DOGE vs. USAspending Lifecycle Reconciliation):**
   * *Logic:* Using `bridge_doge_to_usaspending` (`join_status = 'UNIQUE_MATCH'`), evaluate IDV parents against `v_idv_family_rollup` and child/standalone awards against their own lifecycle row. Flag: (a) claimed savings relying on unexercised ceiling above `net_obligated - cumulative_outlays` (evaluated strictly where `outlay_status != 'UNKNOWN_PRE_FILE_C'`; where `UNKNOWN_PRE_FILE_C`, test only `claimed_savings > net_obligated`), (b) awards whose `period_of_performance_current_end_date < '2025-01-20'` with zero post-cutoff obligations, and (c) terminated awards logging net positive obligation modifications after their listed termination date.
   * *Validation Gate:* Deterministic cent-level SQL reconciliation unit tests, `100%` recall of seeded `GAO-26-108615` discrepancy fixtures, and `0` false positives on clean terminated control fixtures.
3. **`d03_award_reincarnation` (Terminated USAID -> State/DFC Successor Matching):**
   * *Logic:* Compare terminated FY2025 USAID (`072`) awards against newly obligated FY2025–2026 State (`019`) or DFC (`077`) awards via hard/fuzzy recipient links, Part VII officer overlap, and TF-IDF/MinHash description similarity.
   * *Validation Gate:* Permute `(terminated_award, new_award)` pairs 200x within identical `(country_code, sector_code, fiscal_year)` strata; require similarity above the 99th-percentile stratum null plus an entity, address, or officer link.
4. **`d04_capacity_and_notch_bunching` (Regulatory Cliffs & Officer Hours):**
   * *Logic:* Test expenditure bunching immediately below era-accurate Single Audit cliffs (`$300k` `1998–2003`; `$500k` `2004–2014`; `$750k` `2015–Sept 2024`; `$1.0M` audit periods beginning `Oct 1, 2024+`) and the `$250k` Simplified Acquisition Threshold; separately flag individuals claiming `>90` concurrent weekly hours across overlapping `Part VII` filings or shared registered-agent suites across competing sub-awardees.
   * *Validation Gate:* Cattaneo-Jansson-Ma / McCrary local-polynomial density discontinuity $z$-statistic (`p < 0.01`, falsified at placebo thresholds `$600k` and `$850k`), plus within-year officer-row permutation for Part VII hour totals.
5. **`d05_table_clone_and_entropy` (Non-Trivial Schedule Cloning & Compressibility):**
   * *Logic:* Exclude `$0`, integers `< 100`, round numbers (`val % 1000 == 0` or `< 4` non-zero significant digits), and single-cell year-over-year repeats (flat salaries/leases). Flag filings sharing `>= 5` distinct non-round multi-field cell runs across different tax years or separate EINs, or multi-column numeric blocks with LZMA excess compressibility `> 3.5 sigma` over independent within-column permutations.
   * *Validation Gate:* Column-wise shuffle null across 200 permutations achieving `< 1%` false-discovery rate on clean audited filers.

## 6. Phase 4: Guardrailed Value-of-Information Harvester (`src/harvester/`)
Convert missing last-mile documents on top-ranked detector leads into PostgreSQL `dark_edge_queue` tasks prioritized by expected graph-closure value per byte.

**Strict Transport Ladder (`httpx` First, Zero-LLM Browser Fallback Only):**
1. **Tier 1 — Direct `httpx` (Primary Transport):** Always attempt direct HTTP/HTTPS fetch via `httpx` first (with streaming downloads, ETag/content-hash dedupe, and polite retries). Never open a Browser-Use session when `httpx` succeeds.
2. **Tier 2 — Standalone Browser-Use Cloud v4 BaaS over CDP (Fallback Only, Zero LLM):**
   * Invoke Browser-Use **only** when `httpx` fails due to JS-rendered DOMs, dynamic redirect-gated downloads, or non-CAPTCHA browser-required pages.
   * **No LLM Endpoints Allowed:** NEVER call `/api/v4/runs`, `/api/v4/sessions`, or any Browser-Use LLM `Agent` loop. Authenticate exclusively with `X-Browser-Use-API-Key: $BROWSER_USE_API_KEY` against raw browser endpoints:
     * `POST /api/v4/browsers` with explicit `"proxyCountryCode": null` (direct egress by default—omitting defaults to billed `"us"` proxy), `"solveCaptchas": false` (omitting defaults to `true`), `"pdfRendererEnabled": false`, conservative `timeout` (minutes), and a domain-blocking `networkPolicyId` (`POST /api/v4/network-policies` blocking trackers/analytics/fonts/media).
     * Drive deterministically with **Playwright `connect_over_cdp(cdpUrl)`** only. If selectors fail on an unmapped DOM, mark the task `UNMAPPED_DOM` (`UNSCREENED_ARTIFACT_GAP`) for human selector authoring—do **not** invoke an LLM agent.
     * Upgrade proxy mode via `PATCH /api/v4/browsers/{session_id}/proxy` (`{"mode": "managed", "country": "us"}`) strictly when direct egress is geo-restricted or blocked on non-CAPTCHA hosts.
     * Retrieve remote browser downloads via `GET /api/v4/browsers/{session_id}/downloads` before teardown.
     * Always terminate sessions in a `finally:` block via `PATCH /api/v4/browsers/{session_id}` with `{"action": "stop"}` (closing CDP does not stop billing), and record exact `proxyUsedMb`, `proxyCost`, and `browserCost` from `GET /api/v4/browsers/{session_id}` into `harvester_budget_ledger`.

**Hard Budget Circuit Breakers (Enforced in PostgreSQL `harvester_budget_ledger` Before Every Browser Call):**
* `MAX_PROXY_MB_PER_RUN = 500`
* `MAX_BROWSER_MINUTES_PER_RUN = 60`
* `MAX_HARVESTER_USD_PER_RUN = 10.00`
* `MAX_HARVESTER_LLM_USD_PER_RUN = 0.00` (enforced structurally—no LLM client imported in `src/harvester/`)
* Tripping any limit raises `BudgetCircuitOpen` and halts harvesting cleanly.

**Strict Anti-Bot & Artifact Policy:**
* If any portal presents a CAPTCHA, Turnstile/hCaptcha/reCAPTCHA, unsolved WAF challenge, or persistent HTTP 403/429 block, immediately record `status = 'UNSCREENED_ARTIFACT_GAP'` (`reason = 'CAPTCHA_BLOCKED'`) with zero retry loops or bypass attempts.
* Content-address all downloaded files (`sha256`) under `data/artifacts/` and run a zero-token ZIP/XML unpacker on `.pptx`/`.xlsx` files to extract `ppt/notesSlides/` and `ppt/embeddings/*.xlsx`.

## 7. Phase 5: Buzz + Goose 3-Lab Blind Adjudication (`src/adjudicate/`)
Bundle top leads + local artifacts (`2–8` documents per Suspect Packet) and coordinate Goose ACP workers across six Buzz channels (with separate `MAX_ADJUDICATION_LLM_USD_PER_RUN = 25.00` circuit breaker):
1. `#suspect-queue`: Posts immutable packet manifests (`packet_id`, `detector_id`, `artifact_sha256s`).
2. `#lab-astra`, `#lab-opus`, `#lab-neon`: Isolated per-lab channels running in parallel without queue serialization or cross-model anchoring. Each emits `VerdictJSON` containing recomputed inflow/outflow math, biographical identity verification (resolving `entity_fuzzy_links` vs. homonyms), exact primary citations, and a mandatory **Harmless Federal Accounting Checklist** ruling out: (a) **NICRA** indirect-cost recovery, (b) **multi-year forward funding** lags, (c) **U.S.-procured commodities / assistance-in-kind**, and (d) **disclosed group exemptions / fiscal sponsorships**.
3. `#cross-exam`:
   * **3-of-3 Match:** Verify cited arithmetic deterministically in Python -> promote to `#verified-dossiers`.
   * **1-of-3 or 2-of-3 Split:** Pass only the flagging model's exact XPath/page span to dissenters to prove either a parser/table misread or confirm the collision.
   * **0-of-3 (Benign Explanation Confirmed):** Route to `#detector-prs`.
4. `#detector-prs`: Goose developer agent compiles confirmed benign accounting patterns into SQL/Python exclusion clauses + regression tests in `src/detectors/`.
5. `#verified-dossiers`: Emit documentary Markdown + JSON reports (`CLAIM_BEARING_DISCREPANCY`, `MINOR_LEDGER_MISMATCH`, `UNDISCLOSED_PASS_THROUGH_OVERLAP`, plus explicit `UNSCREENED_ARTIFACT_GAP` disclosures) with reproducible DuckDB queries.

## 8. Phased Milestones & Acceptance Gates
1. **M1 — Two-Stage Ingestion & Storage Gate:** Complete Stage 1A (`foreign_assistance`, `fac_single_audits`, `doge_receipts`, 1 sample FY2005 API-chunked year + 1 sample FY2024 ZIP year of `usaspending`) -> verify seed filter generation -> run Stage 1B `irs990` stream parser on 1 year and verify schedule extraction hits `< 8%` of total 990 e-filers with full-archive projection `<= 35 GB`.
2. **M2 — Normalizer & Crosswalk Integrity Gate:** Verify zero transitive collapses in `entity_crosswalk` (`entity_id_conflicts` properly quarantines multi-EIN/UEI collisions), `>= 95%` `DUNS` -> `UEI` continuity specifically on `entity_class = 'US_501C3'` FAC auditees bridging 2022, zero IDV/child obligation double-counting against raw `USAspending` control sums, and proper `UNKNOWN_PRE_FILE_C` tagging on pre-FY2019 awards.
3. **M3 — Per-Detector Validation Gate:** Pass all five detector-specific null/reconciliation suites in `tests/test_detectors.py` (including seeded `GAO-26-108615` recall and `0` false positives on clean terminated controls for `d02`).
4. **M4 — Budget-Capped 10-Packet End-to-End Dry Run:** Verify `harvester_budget_ledger` tripwires via unit test, run 10 Suspect Packets through `httpx`-first / zero-LLM CDP fallback harvest + 3-way blind Buzz adjudication, and confirm per-packet cost `< $0.40` before scaling.
