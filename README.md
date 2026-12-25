# `ngo-audits` — Full-History Forensic NGO & Foreign-Assistance Audit Engine

An autonomous, zero-token-first forensic accounting pipeline covering multi-decade U.S. foreign-assistance inflows, prime/sub-award pass-throughs, IRS Form 990 filings, Single Audits (`FAC`), and termination receipts (`1946–2026`), paired with a reusable Big 4-style Single-NGO engagement runbook and local 4-pane interactive workbench.

## Architecture Highlights

- **Immutable ZSTD Parquet Lake + Ephemeral DuckDB + PostgreSQL State:** Stream-filters multi-decade federal & IRS bulk archives in memory (`ForeignAssistance.gov`, `USAspending` FY2001–2026, `FAC` 1998–2026, `IRS Form 990` 1987–2026, `IRS EO BMF`, `api.doge.gov`) into sorted ZSTD Parquet tables queried in place via `:memory:` DuckDB, while mutable workflow state and budget tripwires live in PostgreSQL 16+.
- **Historical Fault-Line Normalizer (`src/normalize/`):** Bridges the `DUNS -> UEI` transition via 28-year FAC co-occurrence, enforces `DECIMAL(18, 2)` cent-exact rollups, splits master IDV ceilings from child orders and standalone awards, backfills pre-FFATA (`1998–2010`) sub-awards, and computes cross-ledger macro reconciliations.
- **Fail-Closed Zero-Token Detector Tournament (`src/detectors/`):**
  - `d01_v3` — Longitudinal overhead capture drift (`2009–2025`, Schedule I adjusted, `FASB ASU 2016-14` regime controlled at `tax_period_end >= 2018-12-15`)
  - `d02` — Cent-exact `DOGE` vs. `USAspending` termination reconciliation
  - `d03` — Terminated award successor/reincarnation matching (excluding transparent statutory balance re-obligations)
  - `d04` — Uncensored federal Single Audit cliff bunching, missing Single Audit detection, and Schedule-R-collapsed `>90 hr/wk` Part VII LOE screening
  - `d05` — Non-round multi-field Form 990 table-clone & LZMA compressibility outlier detection
- **3-Lab Blind Adjudication & Round-2 EQCR (`src/adjudicate/`):** Independent blind review across 3 isolated ACP reviewers, automatic adversarial Round-2 EQCR on `1/3` or `2/3` splits, GAGAS 5-Cs memoranda, and Code-as-Memory regression PRs.
- **Local 4-Pane Forensic Workbench (`src/workbench/`):** Interactive Cytoscape entity graph, 20-year overhead capture curves, detector lead explorer, and dossier viewer at `http://127.0.0.1:8765/`.
- **Public Parquet Dataset:** Published on Hugging Face at [`kylebamboo/usaid-full-history`](https://huggingface.co/datasets/kylebamboo/usaid-full-history) (strictly excluding local `stage1c/` personal financial disclosures per `5 U.S.C. § 13107(c)`).

## Documentation

- [SPEC.md](SPEC.md) — Full technical specification, phase DAG, and evidentiary guardrails
- [RUNBOOK.md](RUNBOOK.md) — Reusable Big 4 lift-and-shift runbook (`Step 0` entity profiler, 5 abstract slots, `Core` vs. `Packs`, and 3-tier Code-as-Memory governance)
- [docs/stage1c_research.md](docs/stage1c_research.md) — Stage 1C statutory compliance & research notes

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

# Run lint & full regression suite (30 tests)
ruff check src tests
pytest -v

# Start local 4-pane workbench (after populating data/parquet/)
usaid-workbench --host 127.0.0.1 --port 8765
```

## Responsible Use

This repository produces documentary comparisons across public government and nonprofit filings for reproducible empirical research and accounting reconciliation. Numerical differences across federal ledgers frequently reflect standard accounting mechanics (NICRA indirect rates, multi-year forward funding, `FASB ASU 2016-14` functional reclassifications, in-kind commodities, consolidated parent audits, or reporting lags) and do not imply wrongdoing.
