# `usaid-audit` / Generic NGO Forensic Audit Runbook

> **Design Principle (Big 4 Engagement Pattern):** Separate **universal nonprofit accounting invariants** (`Core`) from **funding-source & sector supplements** (`Packs`), wired dynamically at runtime by a zero-token **Auto-Scoping Entity Profiler (`Step 0`)** and governed by **3-Tier Namespaced Code-as-Memory**.
>
> This keeps every audit engagement **cent-exact in SQL/DuckDB** while allowing lift-and-shift across any U.S. nonprofit—international USAID implementers, domestic hospital foundations, housing/homelessness charities, university affiliates, or `(c)(3)/(c)(4)` advocacy clusters—without leaking agency-specific assumptions.

---

## 0. Standing Operational Guardrails

1. **Zero-Token First, Lock-Free Compute:**
   - Query immutable ZSTD Parquet tables (`data/parquet/`) in place via ephemeral `:memory:` DuckDB connections; never write `.duckdb` files to disk.
   - Store mutable workflow state (`entity_crosswalk`, `dark_edge_queue`, `harvester_budget_ledger`, `suspect_packets`, `model_verdicts`) exclusively in PostgreSQL 16+ (`postgresql://localhost:5432/usaid_audit`).
2. **Approved 3-Lab Blind Adjudication Fleet (Strict Non-Claude Isolation):**
   - `#ngo-usaid-codex` — `codex-acp` (`gpt-6.2-sol`, `effort=high`)
   - `#ngo-usaid-neon` — `agy acp --sandbox` (`gemini-4-neon-high`)
   - `#ngo-usaid-deepseek` — `goose acp` (`deepseek-flash`)
   - Each lab receives an identical self-contained `SuspectPacket` (`2–8` SHA-256-indexed artifacts) with zero cross-lab visibility in Round 1.
3. **Transport & Anti-Bot Discipline:**
   - Strictly `httpx`-first (`src/harvester/transport.py`). Never invoke LLM browsing endpoints (`/api/v4/runs`, `/api/v4/sessions`, `Agent`). Never bypass CAPTCHAs, WAFs, or login gates—log blocked portals and unreadable scanned PDFs explicitly as `UNSCREENED_ARTIFACT_GAP`.
4. **Statutory Public-Data Fence (`5 U.S.C. § 13107(c)`):**
   - Congressional/executive personal financial disclosures (`data/parquet/stage1c/`) stay strictly local and are never exported to public datasets (`usaid/` / `kylebamboo/usaid-full-history` on Hugging Face).
5. **Evidentiary Standard (GAGAS 5-Cs):**
   - State strictly verifiable numerical and documentary discrepancies (**Criteria, Condition, Context, Effect, Cause/Gap**) backed by exact XML XPaths, `generated_unique_award_id`s, PDF page/table coordinates, and SHA-256 digests. Never assert fraud, motive, or unlawful intent.

---

## 1. Step 0: Auto-Scoping `entity_profile.json` (Capability Discovery)

Before invoking any LLM lab or mounting domain packs, run a zero-token SQL profiler against `irs_eo_bmf.parquet`, `irs990_core.parquet`, `irs990_schedules_*.parquet`, `normalized/entity_crosswalk.parquet`, and federal/external inflow indices from a single `EIN` (or target slug) to emit `entity_profile.json`:

```json
{
  "ein": "132702768",
  "canonical_entity_id": "...",
  "org_name": "PACT INC",
  "tax_filing_archetype": "501C3_CHARITY",
  "inflow_regimes": ["FEDERAL_ASSISTANCE", "INSTITUTIONAL_PHILANTHROPY"],
  "delivery_topology": ["CROSS_BORDER", "DIRECT_OPERATIONS"],
  "boundary_topology": "MULTI_ENTITY_CLUSTER",
  "schedule_r_cluster_eins": ["132702768", "455008824", "522131854", "824838175"],
  "has_990_part_ix": true,
  "has_schedule_f": true,
  "has_schedule_i": false,
  "has_schedule_l": true,
  "has_fac_single_audits": true,
  "mounted_packs": ["federal_2cfr200", "cross_border_aid"]
}
```

### Capability Dimensions Detected in Step 0

| Dimension | Enum Values | Routing Effect |
| :--- | :--- | :--- |
| **Tax & Filing Archetype** | `501C3_CHARITY`, `501C3_PRIVATE_FOUNDATION` (`990-PF`), `501C4_ADVOCACY`, `CHURCH_OR_GROUP_EXEMPT` | Tags religious/group-exemption non-990 filers (e.g., USCCB group `0928` / CRS) as `FORM_990_EXEMPT_CHURCH_AFFILIATE` and routes to external grantor/contract ledgers instead of empty 990 schedules. |
| **Inflow Regime** | `FEDERAL_ASSISTANCE`, `STATE_MUNICIPAL`, `INSTITUTIONAL_PHILANTHROPY`, `FEE_FOR_SERVICE` | Mounts `USAspending` + `FAC` (`federal_2cfr200`), state Socrata checkbooks (`state_local_procurement`), or reverse-indexed `990-PF` / `Schedule I` grantor inflows. |
| **Delivery Topology** | `CROSS_BORDER` (`Schedule F > $0`), `DOMESTIC_PASS_THROUGH` (`Schedule I > $0`), `DIRECT_OPERATIONS` | Selects the right `Mission_Outflow_Channel` and adjusts expense denominators (subtracting domestic Schedule I pass-throughs for conduit NGOs like CEPPS). |
| **Boundary Topology** | `STANDALONE_EIN`, `MULTI_ENTITY_CLUSTER` | When `Schedule R` discloses sister `(c)(3)`, `(c)(4)`, taxable corp, or disregarded LLC EINs, triggers mandatory cluster consolidation before testing Single Audits, LOE hours, or cost-shifting. |

> **Non-Federal Data Lake Unlock (Reverse-Indexing Redacted `Schedule B`):** Public Form 990s redact incoming `Schedule B` donor schedules. To reconstruct institutional inflows for privately funded domestic NGOs, index outbound grants by `recipient_ein` across *all* IRS e-filers' **`Form 990 Schedule I`** and **`Form 990-PF Part XIV`**—rebuilding grantor-to-grantee cash flows from the payer side of the ledger.

---

## 2. Five Abstract Semantic Slots & Domain Adapters

All runbook tests and workpapers bind to **five universal NGO conservation slots** rather than hardcoded agency tables. Step 0 binds concrete SQL views to each slot based on `entity_profile.json`:

| Abstract Slot | Universal Forensic Question | USAID / Federal Aid Binding | Domestic / Foundation-Funded NGO Binding |
| :--- | :--- | :--- | :--- |
| **`External_Inflow_Ledger`** | Do third-party payer disbursements reconcile with `Part VIII` reported revenue? | `usaspending_prime` + `unified_subawards` + `fac_single_audits` SEFA + `doge_receipts` | Reverse-indexed `990-PF Part XIV` & `Schedule I` grants + state/municipal Socrata checkbooks |
| **`Mission_Outflow_Channel`** | What share of net resources exits into verifiable program delivery? | `Schedule F` (`GREATEST(part1, part2)` to avoid double-count) net of `Schedule I` | `Schedule I` domestic sub-grants, `Part III` program outputs, or direct-service payroll |
| **`Friction_And_Leakage_Pool`** | Is administrative/consultant capture rising faster than peers after GAAP controls? | `Part IX Col C (M&G)` + separate `Line 11g` fees + `Schedule J` (`d01_v4` Arm A, `ASU 2016-14` adjusted, `object_id`-deduped `Sched I`) | Same `Part IX` / `Line 11g` / `Schedule J` longitudinal drift (`(ntee, asu_2016_14_active)` demeaned) |
| **`Insider_Counterparty_Graph`** | Are officers, relatives, or affiliates on the receiving end of vendor/loan flows? | `Part VII-A` + FFATA officers $\leftrightarrow$ `Schedule L` / `Schedule R` / `Part VII-B` | `Part VII-A` + Secretary of State LLC officers $\leftrightarrow$ `Schedule L` / `Schedule R` / `Part VII-B` |
| **`Harmless_Accounting_Checklist`** | Which benign rules must all 3 labs explicitly test & rule out before confirming? | `NICRA`, multi-year forward funding, in-kind commodities (`98.007`), group exemptions, `ASU 2016-14` | `ASU 2016-14` step-shift, endowment/donor restrictions, fiscal-sponsorship pass-throughs, capital campaigns |

---

## 3. Modular Runbook Architecture (`Core` vs. `Packs` vs. `Targets`)

To lift-and-shift cleanly to any new NGO without editing engine code, organize declarative workprograms into three layers:

```text
runbook/
├── core/                                 # Runs on every 990-filing nonprofit
│   ├── wp_01_entity_cluster_scope.yaml   # EIN/UEI/DUNS crosswalk, Schedule R cluster, BMF status
│   ├── wp_02_governance_and_loe.yaml     # Board independence, Schedule-R-collapsed >90 hr/wk LOE, Sched J
│   ├── wp_03_overhead_and_11g_drift.yaml # d01_v4 Arm A: cohort-demeaned M&G + Line 11g (ASU 2016-14 aware)
│   ├── wp_04_insider_transactions.yaml   # Schedule L Parts I-IV + Part VII-B >$100k contractor overlap
│   └── wp_05_table_integrity.yaml        # d05: non-round multi-field table clones & LZMA compressibility
├── packs/                                # Auto-mounted by Step 0 entity_profile.json
│   ├── federal_2cfr200.yaml              # SEFA vs. USAspending, d02 DOGE bridge, d04 Single Audit cliffs, NICRA
│   ├── cross_border_aid.yaml             # Schedule F, ForeignAssistance.gov deflators, d03 novation filter, IATI
│   ├── c3_c4_advocacy_boundary.yaml      # Shared staff/facilities cost allocation, Schedule C lobbying, Sched R Pt V
│   └── state_local_procurement.yaml      # State checkbooks, municipal contracts, Secretary of State LLC officers
├── protocol/
│   └── gagas_5cs_eqcr.yaml               # Immutable 3-lab blind -> Round-2 EQCR -> 5-Cs dossier & PR contract
└── targets/
    └── <target_slug>.yaml                # ~15-line brief for a new NGO engagement (only file needed per target)
```

### Example Core Workprogram Spec (`core/wp_03_overhead_and_11g_drift.yaml`)

```yaml
module_id: core.wp_03_overhead_and_11g_drift
applies_when: "profile.has_990_part_ix == true"
peer_stratum: ["ntee_major_group", "asu_2016_14_active"]
regime_cutover: "tax_period_end >= DATE '2018-12-15'"  # FASB ASU 2016-14 (FY beginning after 2017-12-15)
metrics_view: "v_d01_longitudinal_panel"
statistical_gate:
  type: "PERMUTATION_NULL"
  min_enrichment: 5.0
  max_empirical_fdr: 0.05
benign_hypotheses_to_test:
  - id: ASU_2016_14_RECLASS
    rule: "One-time M&G jump on first return with tax_period_end >= 2018-12-15 without post-adoption drift or Line 11g surge"
  - id: PASS_THROUGH_DENOMINATOR_SHIFT
    rule: "Apparent M&G ratio jump caused by winding down low-overhead Schedule I or in-kind commodity pass-throughs"
citation_contract:
  require: ["ein", "tax_period_end", "xml_xpath_or_pdf_sha256", "cohort_demeaned_jump_pp", "post_asu_drift_pp"]
```

### Example Target Brief (`targets/example_new_ngo.yaml`)

```yaml
target_slug: example_domestic_housing_ngo
ein: "XX-XXXXXXX"
display_name: "Example Metro Housing Alliance"
auto_profile: true
force_packs:
  - state_local_procurement
target_exceptions:
  - id: FY2021_HOSPITAL_MERGER
    scope: TARGET_EXCEPTION
    note: "Absorbed affiliated clinic EIN YY-YYYYYYY on 2021-07-01; treat FY2021 revenue spike as structural merger."
```

---

## 4. End-to-End Operational Execution Flow

### A. Horizontal Fleet Scan (All Entities in Parquet Lake)

```bash
# 1. Stage 1A -> Stage 1B bulk ingestion (idempotent, atomic .tmp -> .parquet)
.venv/bin/usaid-ingest foreign-assistance
.venv/bin/usaid-ingest fac
.venv/bin/usaid-ingest doge
.venv/bin/usaid-ingest usaspending --fy 2001-2026
.venv/bin/usaid-ingest irs-eo-bmf
.venv/bin/usaid-ingest build-seeds
.venv/bin/usaid-ingest irs990 --years 1987-2026

# 2. Phase 2 deterministic normalizer (DECIMAL(18,2) $0.00 internal control-sum diff, hard-edge crosswalk)
.venv/bin/usaid-normalize

# 3. Phase 3 zero-token detector tournament (fail-closed: only gate-passing detectors emit leads)
.venv/bin/usaid-detect

# 4. Phase 4-5 stratified 3-lab blind sweep + automatic Round-2 EQCR + #ngo-usaid-dossiers publishing
.venv/bin/python -m adjudicate.sweep50 --workers 3 --timeout 240
.venv/bin/python -m adjudicate.d01_minisweep --limit 7 --workers 2 --timeout 300

# 5. Local 4-pane forensic workbench + Hugging Face export (strictly excluding stage1c/)
.venv/bin/usaid-workbench --host 127.0.0.1 --port 8765
.venv/bin/usaid-ingest export-hf
```

### B. Single-NGO Big 4 Engagement Deep Dive (`engagement` Mode)

```bash
# Run a single-EIN cradle-to-grave engagement (PBC Workpaper Binder -> 3-Lab Blind -> GAGAS 5-Cs Memo)
.venv/bin/usaid-engagement --ein 132702768

# Or batch empirical Top-10 US_501C3 engagements + 20-year Overhead Capture Curves
.venv/bin/python -m adjudicate.top10_engagements --workers 2 --timeout 240
```

**Workpaper Binder Hygiene (Learned from `CWS` / `PHI` / `IRC` Runs):**
- Cap multi-year dense schedule arrays to top-15 material rows (`cap_schedule_rows()` in `src/adjudicate/packets.py`) alongside pre-aggregated annual 2009–2025 summary tables so prompts stay `< 24 KB`.
- Use `GREATEST(sched_f_part1_exp, sched_f_part2_grants)` instead of summing Parts I + II (Schedule F Part I regional expenditures already include Part II foreign grants).
- Keep `VerdictJSON.summary_note` max length at `8,000` chars and use newline-tolerant JSON extraction (`strict=False` fallback in `src/adjudicate/acp_client.py`).

### C. Routing & EQCR Consensus Protocol (`src/adjudicate/router.py`)

| Round-1 3-Lab Outcome | Automatic Action | Destination Channel |
| :--- | :--- | :--- |
| **`3/3` `DISCREPANCY_CONFIRMED`** + cent-exact arithmetic check | Render GAGAS 5-Cs dossier & promote immediately | `#ngo-usaid-dossiers` |
| **`1/3` or `2/3` split** | Trigger **Round-2 EQCR (`Cold Partner`)**: send confirming labs' exact cited spans/XPaths to dissenting lab(s) for targeted rebuttal | `#ngo-usaid-cross-exam` $\rightarrow$ re-route |
| **`0/3` confirmed** (`BENIGN_ACCOUNTING` / `ENTITY_HOMONYM_MISMATCH` / `INSUFFICIENT_EVIDENCE`) | Emit deterministic SQL/Python exclusion proposal + regression test fixture | `#ngo-usaid-detector-prs` |

### D. Local Wikipedia + Wikidata Person-of-Interest (POI) Graph (`Stage 1C` Pack)

To map multi-hop revolving-door, board-interlock, and kinship bridges (`Legislator / Agency Appointee ↔ Relative ↔ Funded NGO / Prime Contractor`) without scraping arbitrary web pages or risking homonym collisions, run the zero-token POI Graph builder strictly locally under `data/parquet/stage1c/` (`5 U.S.C. § 13107(c)` fenced—never exported to Hugging Face):

```bash
# 1. Build 2-hop Wikipedia + Wikidata + Form 990 + OPM PLUM Book POI Graph (pure httpx)
.venv/bin/python -m ingest.poi_graph

# 2. Explore interactively in the local 4-pane workbench (Pane 1 "POI Graph" + Pane 3 "Stage 1C: Wikipedia POI Paths")
#    API endpoints: /api/poi/summary, /api/poi/search?q=..., /api/poi/paths, /api/poi/graph?id=WD:Q...&hops=2
```

**POI Graph Architecture & Anti-Homonym Guardrails (`src/ingest/poi_graph.py`):**
1. **Three Seed Tiers:**
   - **Congress (`1980–2026`):** All post-1980 Members with Wikidata QIDs (`congress_committees.parquet`), flagging `SSFR`/`HSFA`/`SSAP`/`HSAP` oversight committees.
   - **Executive Appointees:** Filled USAID, State, DFC, MCC, and Peace Corps political appointees from the official OPM PLUM Book (`opm_plum_book.parquet`), batch-resolved to Wikidata QIDs via the English Wikipedia MediaWiki API (`50` titles/request).
   - **Top-60 NGO Leadership:** High-compensated (`>=$250k`) executives, CEOs, presidents, and board chairs across the top 60 funded `US_501C3` implementers (`irs990_schedules_part7.parquet`).
2. **2-Hop Wikidata SPARQL + `P31=Q5` Human Verification:**
   - **Hop 1** extracts kinship (`P22/P25/P26/P40/P3373/P1038`) and institutional/career edges (`P108` employer, `P463` member of/board, `P39` position held, `P69` educated at, `P102` party) strictly for verified human (`wd:Q5`) entities.
   - **Hop 2** expands every newly discovered relative's own employers, boards, positions, and alma mater.
3. **Immutable Wikipedia `oldid` Provenance:** Every Wikipedia-linked node stores its exact `wikipedia_revid` and `https://en.wikipedia.org/w/index.php?oldid=<revid>` URL, plus parsed infobox fields (`spouse`, `children`, `alma_mater`, `boards`) and foreign-aid org mentions for priority POIs.
4. **Biographical Lock & Compensation Tiering:** Joining POI nodes to `irs990_schedules_part7` or `opm_plum_book` requires exact `(first, last)` + non-conflicting middle initial + `>= 1` corroborating anchor (`MIDDLE_INITIAL`, `GEO_CONTINUITY`, or `DIRECT_NGO_EXEC_SEED`), and explicitly tags `$0` Part VII directors as `IRS990_PART7:BOARD_TRUSTEE_UNPAID` vs. `IRS990_PART7:PAID_COMPENSATION`.
5. **Materialized Tables (`data/parquet/stage1c/`):**
   - `poi_nodes.parquet` — `PERSON`, `ORG`, `COMMITTEE`, `AGENCY`, `UNIVERSITY`, `POSITION`, `POLITICAL_PARTY` nodes with `wikipedia_revid` and `usaid_exposure_const_2026`.
   - `poi_edges.parquet` — Directed kinship, career, board, committee, PLUM appointee, and Form 990 Part VII edges with provenance URLs and compensation amounts.
   - `poi_revolving_door_paths.parquet` — Precomputed 1-hop (`CONGRESS_TO_USAID_NGO`, `PLUM_AGENCY_TO_USAID_NGO`) and 2-hop (`KINSHIP_TO_USAID_NGO`, `KINSHIP_TO_FA_AGENCY`) multi-ledger paths.

### E. State EIN, Corporate Registry & SAM.gov Public V2 Traceability (`v1.5`)

To trace private contractors (`Part VII-B`), `Schedule L` counterparties, and `FOR_PROFIT` primes to physical street addresses, `CAGE` codes, federal `EIN`s, and Secretary of State corporate officers **without ever touching Cloudflare-403 (`sunbiz.org`) or HTTP-999 (`file.dos.pa.gov`) interactive search portals**, run the two-pronged zero-CAPTCHA traceability layer:

```bash
# 1. CC0 SAM.gov Public V2 + AuthoritativeEin bridge (streamed via DuckDB httpfs; CC0-safe)
.venv/bin/python -m ingest.sam_public_v2

# 2. Fenced local 7-state corporate registry traceability (PA, NY, CO, CT, OR, TX Socrata + FL SFTP 1,440-byte parser)
.venv/bin/python -m ingest.state_registries

# 3. Surgical per-NGO linked-corporation trace (Part VII-B + Schedule R + Schedule L -> SAM/SEC/DOL/Socrata/GLEIF -> warm zero-LLM Browser-Use v4 CDP fallback)
.venv/bin/usaid-harvest status
.venv/bin/usaid-harvest trace-ngo --ein 132702768 --allow-cdp-fallback
```

**Licensing & Anti-Bot Boundaries (`v1.5`):**
- **CC0 Federal/Address Bridge (`data/parquet/sam_public_v2/`):** Stream-filters `piercewetter3/irs-990-parsed` (`CC0-1.0`) `sam_entities.parquet` and `AuthoritativeEin.parquet` to attach exact physical street addresses + `CAGE` codes across federal `UEI`s, detect co-located vendor webs (`sam_shared_address_clusters.parquet`), and resolve unambiguous `EIN`s for `Part VII-B` contractors and `UNCLASSIFIED` crosswalk rows (quarantining multi-EIN collisions as `AMBIGUOUS_MULTI_EIN`). Explicitly skips the non-U.S. `Sophymarine/openregistry-snapshots` decoy.
- **Fenced Local State Registries (`data/parquet/state_registries/`):** Strictly excluded from public Hugging Face exports (`export_hf.py` hard fence) because several state portals omit explicit redistribution licenses (`NY`, `CT`, `OR`, `TX`, `FL`). Uses only keyless Socrata (`SODA`) endpoints (`$limit=50000&$offset=N&$order=:id` or targeted SoQL `$where`) and Florida's official public SFTP (`sftp.floridados.gov`, 1,440-byte fixed-width `FEI/EIN` + 6 officers via `bsdtar` Deflate64; logs `UNSCREENED_ARTIFACT_GAP` when FL DOS VShell reports `No Virtual Roots`).

### F. Wide-Net Scrutiny-Discounted Surprise, Double-Blind `Index = 100.00` & `EnterpriseScale` (`v1.7`)

To eliminate whale chasing (`exposure_usd` ranking) and RLHF entity-name priors across all ~100k crosswalk entities:
```bash
# 1. Hydrate public IRS Form 990 Schedules L/R/O + Part VI Line 2 + DOL Form 5500 plan migration (apps.irs.gov + askebsa.dol.gov)
.venv/bin/python -m ingest.xml_narratives

# 2. Compute F1..F7 Orthogonal Surprise rankings (with EnterpriseScale & decoupled uncapped Fisher BH-FDR vs capped B_max=6.0 S(i)) + M1/M2/M3 Closed Flow Triangles
.venv/bin/python -m detectors.wide_net_ranker

# 3. Run Double-Blind Common-Size (Index = 100.00) 3-lab mid-tier sweeps ($5M-$100M EnterpriseScale)
.venv/bin/python -m adjudicate.v17_sweeps --mode midtier --midtier-limit 6
```
- **Decoupled Significance vs. Leaderboard Diversity:** Cauchy Combination Test (`upper_winsor = 0.90`) -> **uncapped** Effective-DOF Fisher $\chi^2_{2m_i}$ -> per-archetype Benjamini-Hochberg FDR ($q < 0.05$), while capping per-family bits at $B_{\max} = 6.0$ strictly inside the post-gate ranking score $S(i)$.
- **`EnterpriseScale` Mid-Tier Guard:** Computes `MAX(FA_Exposure, max_990_total_rev, max_fac_all_agency_sefa, erisa_active * $150k)` so multi-billion domestic/DOE giants (`Battelle`, `Magee-Womens`) with a `$50M` USAID slice never occupy mid-tier `$5M–$100M` blind slots.
- **`M3` Undisclosed Shared-Officer Grant Triangles:** Ranks `Schedule I × Part VII-A` (zero `Schedule R`) triangles using `unreported_dual_pay_flag` (`comp_grantor > 0 AND comp_grantee > 0 AND related_org_comp_col_e == 0`) and `grantee_funding_dependency >= 0.25`.
- **Double-Blind Protocol (`src/adjudicate/double_blind.py`):** Hamilton-rounded `Index = 100.00` common-size scaling, longest-match homograph-safe Aho-Corasick trie redaction (`PATH`/`CARE`/`PLAN`/`ACT` exact-uppercase only), isolated ACP `sandbox_dir` (zero `REPO_ROOT` mount), `assert_zero_leakage()` CI gate, and deterministic post-lock USD + SHA-256 re-hydration.

### G. Multilateral / UN PIO (`IATI` Bulk XML + `UN-OCHA FTS`) Pack (`v1.7b`, `packs/multilateral_pio.yaml`)

```bash
# Stream curated 35-publisher IATI snapshot (iati-data.zip) + UN-OCHA FTS 2018-2026 into license-fenced ZSTD Parquet
.venv/bin/python -m ingest.iati --ocha-start-year 2018 --ocha-end-year 2026
```
- **Hard License Partition:** Public HF-safe licenses (`cc-zero`, `other-pd`, `odc-pddl`, `cc-by`, `odc-by`) write to `data/parquet/iati/`; `other-at` / restricted publishers (`worldbank`, `wbtf`, `unfpa`, `nrc`, `solidarites-international`) are hard-fenced to `data/parquet/iati_local/` (`export_hf.py` raises `RuntimeError` on any leak).
- **Aid-Accounting Deduplication (`src/detectors/d11_pio_transparency.py`):**
  1. **IATI Dual-Side Dedup:** Deduplicates bilateral donor `txn_type='3'` vs. PIO `txn_type IN ('1','11')` on `(provider_org_canon_ref, receiver_org_canon_ref, COALESCE(provider_activity_id, iati_identifier), txn_year)`.
  2. **UN-OCHA FTS Residual Parked Cash:** Evaluates `residual_parked_usd = MAX(0, fullParkedAmountUSD - SUM(childFlowIds))` rather than gross `fullParkedAmountUSD`.
  3. **Zero-Selection-Bias `F7` Non-Reporter Scoring:** Keeps Family `F7_IATI_OCHA` observable for every clean `FOREIGN_OR_MULTILATERAL` entity `>= $5M` even with zero IATI filings.

### H. Unified `RE2`-Safe Pattern Engine (`src/common/patterns/`)

All entity/person/address/ID normalizers and 4-tier academic-vs-commercial org classification live in `src/common/patterns/spec.py` (compiled into DuckDB SQL macros via `register_pattern_macros(conn)` with `'g'` enforced) and are locked by `tests/test_regex_contracts.py` (DuckDB native RE2 compile check, byte-for-byte Python $\leftrightarrow$ DuckDB parity, idempotence, GSA SAM UEI / IRS EIN lexical firewalls, 10-case academic/commercial golden matrix, and homograph-safe blinding).

---

## 5. Three-Tier Namespaced "Code-as-Memory" Governance

Every `#detector-prs` rule distilled from 3-lab reviews **must** carry an explicit portability scope tag and a unit-test regression in `tests/test_detectors.py` (or `tests/test_stage1c.py`) so false-positive fixes transfer safely across nonprofits without cross-contaminating unrelated domains:

| Tier | Scope Tag | Transfers To | Active Distilled Rules in `usaid-audit` |
| :--- | :--- | :--- | :--- |
| **Tier 1** | `SCOPE: CORE_IRS_GAAP` | **Every future NGO** (domestic or international) | 1. **`FASB ASU 2016-14` & `d01_v4` Arm A:** Key adoption break to `tax_period_end >= 2018-12-15` (not `tax_year >= 2018`); keep `Part IX Col C (M&G)` separate from `Line 11g`; demean by `(ntee, asu_active)` with unbiased per-permutation cohort medians (`tests/test_detectors.py`).<br>2. **XML Mirror Dedup (`d01` / `d05`):** Deduplicate `Schedule I` and `Schedule L` per `(ein, tax_year, year, object_id)` before aggregating, and canonicalize `object_id` (`OID-` / `_public`) in `d05`.<br>3. **Surname-Particle Homonym Lock (`d04` / `d06` / `poi_graph`):** Preserve `O`, `MC`, `MAC`, `DE`, `LA`, `VAN`, `VON`, etc. as surname particles (`KELLY O BRIEN`, `JAMES O BRIEN`); collapse Schedule R clusters before summing `>90 hr/wk`.<br>4. **Schedule R / Group-Exemption Exclusion (`d05`):** Exclude disclosed sister EINs and shared IRS `group_exemption_num` clusters via `O(1)` lookup.<br>5. **Schedule F Non-Double-Count:** Use `GREATEST(part1, part2)` rather than `part1 + part2`.<br>6. **Epistemic Boundary (`VERIFIED_DRIFT_PENDING_PBC`):** Require Round-2 dissenter confirmation + all 3 non-NICRA factors ruled out before promoting with an explicit FOIA/PBC schedule. |
| **Tier 2** | `SCOPE: PACK_<DOMAIN>` | **NGOs mounting the same Domain Pack** | 1. **`PACK_FEDERAL_2CFR200` (`d04`):** Gate Single Audit checks on `audit_year <= 2024` (9-month `§ 200.512` window), check full Schedule R cluster for parent consolidated audits, and use File C outlays / 3-yr rolling averages rather than Year-1 upfront obligations.<br>2. **`PACK_CROSS_BORDER_AID` (`d01_v4` Arm B & `d03`):** Apply Tier-1 domestic CFDA override (`19.510`, `19.009`, `19.400`, `19.401`) + Tier-2 valid non-USA ISO-3 POP filter (excluding blank POP & U.S. district codes) before applying the `0.40 * overseas_share` Schedule F floor; exclude transparent statutory interagency balance re-obligations (`RE-OBLIGATION OF REMAINING BALANCE` to identical UEI) and reject CSV-shifted fragments / redacted placeholder UEIs (`LN9PU5M2YZN5`, `KA5HQCLKUVW1`).<br>3. **`PACK_STAGE1C_ETHICS` (`d06_v2` / `d07_v2` / `poi_graph`, local only):** Enforce modern lifespan (`birth_year >= 1925`, `death_year >= start_year`) + occupation corroboration on bare-name Wikipedia lookups, strict `pstate` geo continuity, Hop-1 $\leftrightarrow$ Hop-2 FEC `RETIRED`/state consistency (`Henrietta Levin` fix), tag `$0` Part VII trustees as `BOARD_TRUSTEE_UNPAID`, and cap vendor arrival rates ($\lambda_i \le 12$/yr) + enforce buy/sell sign coherence. |
| **Tier 3** | `SCOPE: TARGET_EXCEPTION` | **Single target NGO only** (`targets/<slug>.yaml`) | Entity-specific mergers, court receiverships, fiscal-year-end changes, or religious group-exemption overrides (`FORM_990_EXEMPT_CHURCH_AFFILIATE`). Never hardcode into `src/detectors/`. |

---

## 6. Quality & Release Verification Checklist

Before tagging any dataset release (`hf upload-large-folder kylebamboo/usaid-full-history ./usaid --repo-type dataset`) or publishing final dossiers:

1. **Code & Tests:** `.venv/bin/ruff check src tests && .venv/bin/pytest -v` (`35/35` passing, zero lint warnings).
2. **Normalizer Integrity:** Verify `control_sum_diff_usd == $0.00` (`DECIMAL(18, 2)`), `100%` `US_501C3` `DUNS -> UEI` continuity, and `0` `.duckdb` files on disk.
3. **Fail-Closed M3 Gates:** Verify `data/parquet/detector_leads/validation_summary.json` confirms every emitted lead table passed its statistical null or cent-exact reconciliation gate (`FDR < 0.05` / `enrichment >= 5x` for permutation detectors; `0` placebo FPs for `d04`; `FDR < 0.01` for `d05`).
4. **Public Export Audit (`5 U.S.C. § 13107(c)`):** Verify `bad_sha == 0` across `usaid/manifest.json` and `stage1c_leaks == 0` before running `hf upload-large-folder`.
5. **Workbench & Fleet Telemetry:** Verify `http://127.0.0.1:8765/api/health` returns `{"status":"ok"}` and refresh `~/.local/bin/buzz-dashboard --force`.
