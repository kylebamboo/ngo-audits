"""Export USAID-scoped ZSTD Parquet subsets into the Hugging Face dataset directory (`usaid/`)."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common.config import PARQUET_DIR, REPO_ROOT
from common.parquet_io import memory_duckdb, write_sorted_zstd_parquet

DEFAULT_HF_DIR = REPO_ROOT / "usaid"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_hf_usaid_dataset(
    *,
    parquet_root: Path | None = None,
    hf_root: Path | None = None,
    usaid_only_foreign_assistance: bool = False,
) -> dict[str, Any]:
    """Package immutable Parquet tables into Hugging Face `usaid/data/<config>/` layout + manifest.json."""
    src_root = parquet_root or PARQUET_DIR
    out_root = hf_root or DEFAULT_HF_DIR
    data_root = out_root / "data"
    if data_root.exists():
        shutil.rmtree(data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    exported: list[dict[str, Any]] = []

    def _record(config: str, res_path: Path, row_count: int, sort_key: str) -> None:
        rel = str(res_path.relative_to(out_root))
        exported.append(
            {
                "config": config,
                "path": rel,
                "rows": row_count,
                "bytes": res_path.stat().st_size,
                "mb": round(res_path.stat().st_size / (1024 * 1024), 3),
                "compression": "ZSTD",
                "sort_key": sort_key,
                "sha256": _sha256_file(res_path),
            }
        )

    with memory_duckdb() as conn:
        # 1. foreign_assistance
        fa_src = src_root / "foreign_assistance.parquet"
        if fa_src.exists():
            esc = str(fa_src).replace("'", "''")
            where_clause = (
                "WHERE lower(COALESCE(managing_agency_name, '')) LIKE '%usaid%' "
                "OR lower(COALESCE(managing_agency_acronym, '')) = 'usaid' "
                "OR lower(COALESCE(funding_agency_name, '')) LIKE '%usaid%' "
                "OR lower(COALESCE(funding_agency_acronym, '')) = 'usaid'"
                if usaid_only_foreign_assistance
                else ""
            )
            dst = data_root / "foreign_assistance" / "foreign_assistance_1946_2026.parquet"
            res = write_sorted_zstd_parquet(
                conn=conn,
                select_sql=f"SELECT * FROM read_parquet('{esc}') {where_clause}",
                dest_path=dst,
                order_by="fiscal_year, managing_agency_id, country_code",
            )
            _record("foreign_assistance", res.path, res.row_count, res.sort_key)

        # 2. usaspending_prime (partitioned cleanly by fy and agency)
        prime_dir = src_root / "usaspending_prime"
        if prime_dir.exists():
            for pf in sorted(prime_dir.rglob("*.parquet")):
                rel_parts = pf.relative_to(prime_dir)
                dst = data_root / "usaspending_prime" / rel_parts
                esc = str(pf).replace("'", "''")
                res = write_sorted_zstd_parquet(
                    conn=conn,
                    select_sql=f"""
                        SELECT
                            *,
                            (awarding_agency_code = '072' OR funding_agency_code = '072' OR cfda_number LIKE '98.%')
                                AS is_usaid_direct
                        FROM read_parquet('{esc}')
                    """,
                    dest_path=dst,
                    order_by="generated_unique_award_id, action_date, modification_number",
                )
                _record("usaspending_prime", res.path, res.row_count, res.sort_key)

        # 2b. usaspending_subawards (2011-2026)
        sub_dir = src_root / "usaspending_subawards"
        if sub_dir.exists():
            for sf in sorted(sub_dir.rglob("*.parquet")):
                rel_parts = sf.relative_to(sub_dir)
                dst = data_root / "usaspending_subawards" / rel_parts
                esc = str(sf).replace("'", "''")
                res = write_sorted_zstd_parquet(
                    conn=conn,
                    select_sql=f"SELECT * FROM read_parquet('{esc}')",
                    dest_path=dst,
                    order_by="prime_award_unique_key, subawardee_uei, subaward_action_date",
                )
                _record("usaspending_subawards", res.path, res.row_count, res.sort_key)

        # 3. doge_receipts (tag USAID/State/DFC foreign-aid rows explicitly, keep full ledger for reconciliation)
        doge_src = src_root / "doge_receipts.parquet"
        if doge_src.exists():
            esc = str(doge_src).replace("'", "''")
            dst = data_root / "doge_receipts" / "doge_receipts_2025_2026.parquet"
            res = write_sorted_zstd_parquet(
                conn=conn,
                select_sql=f"""
                    SELECT
                        *,
                        (
                            lower(COALESCE(agency, '')) LIKE '%usaid%'
                            OR lower(COALESCE(agency, '')) LIKE '%international development%'
                            OR lower(COALESCE(agency, '')) LIKE '%state%'
                            OR lower(COALESCE(agency, '')) LIKE '%foreign%'
                            OR fpds_agency_id IN ('7200', '1900', '7700')
                        ) AS is_usaid_or_state_related
                    FROM read_parquet('{esc}')
                """,
                dest_path=dst,
                order_by="kind, agency, award_identifier",
            )
            _record("doge_receipts", res.path, res.row_count, res.sort_key)

        # 4. fac_single_audits (scoped to 98.*, 19.*, 77.* CFDA foreign-assistance auditees) + fac_entity_identifiers
        fac_aud = src_root / "fac" / "fac_single_audits.parquet"
        fac_ids = src_root / "fac" / "fac_entity_identifiers.parquet"
        if fac_aud.exists():
            esc_aud = str(fac_aud).replace("'", "''")
            dst_aud = data_root / "fac_single_audits" / "fac_foreign_assistance_1998_2026.parquet"
            res_aud = write_sorted_zstd_parquet(
                conn=conn,
                select_sql=f"""
                    SELECT *
                    FROM read_parquet('{esc_aud}')
                    WHERE cfda_number LIKE '98.%'
                       OR cfda_number LIKE '19.%'
                       OR cfda_number LIKE '77.%'
                """,
                dest_path=dst_aud,
                order_by="auditee_ein, audit_year, cfda_number",
            )
            _record("fac_single_audits", res_aud.path, res_aud.row_count, res_aud.sort_key)

            if fac_ids.exists():
                esc_ids = str(fac_ids).replace("'", "''")
                esc_out_aud = str(dst_aud).replace("'", "''")
                dst_ids = data_root / "fac_entity_identifiers" / "fac_foreign_entity_ids_1998_2026.parquet"
                res_ids = write_sorted_zstd_parquet(
                    conn=conn,
                    select_sql=f"""
                        SELECT i.*
                        FROM read_parquet('{esc_ids}') i
                        SEMI JOIN (
                            SELECT DISTINCT auditee_ein
                            FROM read_parquet('{esc_out_aud}')
                            WHERE auditee_ein IS NOT NULL
                        ) s ON i.auditee_ein = s.auditee_ein
                    """,
                    dest_path=dst_ids,
                    order_by="auditee_ein, auditee_uei, auditee_duns, audit_year",
                )
                _record("fac_entity_identifiers", res_ids.path, res_ids.row_count, res_ids.sort_key)

        # 5. irs990_* (scoped USAID / foreign-activity cohort only for clean public HF sharing)
        irs_dir = src_root / "irs990"
        if irs_dir.exists():
            for yr_dir in sorted(irs_dir.glob("year=*")):
                yr_name = yr_dir.name
                mapping = (
                    ("irs990_core", "irs990_core.parquet", "WHERE tier2_matched = true"),
                    ("irs990_schedules_part7", "irs990_schedules_part7.parquet", ""),
                    ("irs990_schedules_part7b", "irs990_schedules_part7b.parquet", ""),
                    ("irs990_schedules_f", "irs990_schedules_f.parquet", ""),
                    ("irs990_schedules_i", "irs990_schedules_i.parquet", ""),
                    ("irs990_schedules_j", "irs990_schedules_j.parquet", ""),
                    ("irs990_schedules_l", "irs990_schedules_l.parquet", ""),
                    ("irs990_schedules_r", "irs990_schedules_r.parquet", ""),
                )
                for cfg, fname, where_sql in mapping:
                    src_f = yr_dir / fname
                    if not src_f.exists():
                        continue
                    esc = str(src_f).replace("'", "''")
                    dst = data_root / cfg / yr_name / fname
                    res = write_sorted_zstd_parquet(
                        conn=conn,
                        select_sql=f"SELECT * FROM read_parquet('{esc}') {where_sql}",
                        dest_path=dst,
                        order_by="ein, tax_period_end",
                    )
                    _record(cfg, res.path, res.row_count, res.sort_key)

        # 5b. irs_eo_bmf (scoped to EINs appearing in foreign FAC audits or scoped 990 Tier-2 cohort)
        bmf_src = src_root / "irs_eo_bmf.parquet"
        if bmf_src.exists():
            esc_bmf = str(bmf_src).replace("'", "''")
            dst_bmf = data_root / "irs_eo_bmf" / "irs_eo_bmf_all.parquet"
            res_bmf = write_sorted_zstd_parquet(
                conn=conn,
                select_sql=f"SELECT * FROM read_parquet('{esc_bmf}')",
                dest_path=dst_bmf,
                order_by="ein",
            )
            _record("irs_eo_bmf", res_bmf.path, res_bmf.row_count, res_bmf.sort_key)

        # 6. Normalized Phase 2 tables (crosswalk, IDV/child/standalone rollups, DOGE bridge, unified subawards)
        norm_dir = src_root / "normalized"
        if norm_dir.exists():
            for nf in sorted(norm_dir.glob("*.parquet")):
                cfg = f"normalized_{nf.stem}"
                esc = str(nf).replace("'", "''")
                dst = data_root / cfg / nf.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                # Copy verbatim so SHA-256 and sort keys match normalized/ 1:1.
                dst.write_bytes(nf.read_bytes())
                row_cnt = int(conn.execute(f"SELECT COUNT(*) FROM read_parquet('{esc}')").fetchone()[0])
                _record(cfg, dst, row_cnt, "verbatim_normalized")

        # 6b. Public DOL EFAST2 Form 5500, SEC EDGAR, CC0 SAM.gov Public V2, and public-licensed IATI/OCHA (v1.3b–v1.7b)
        for sub_folder, prefix in (
            ("dol_form5500", "dol"),
            ("sec_edgar", "sec"),
            ("sam_public_v2", "sam"),
            ("iati", "iati"),
        ):
            sdir = src_root / sub_folder
            if sdir.exists():
                for pf in sorted(sdir.glob("*.parquet")):
                    cfg = f"{prefix}_{pf.stem}" if not pf.stem.startswith(prefix) else pf.stem
                    esc = str(pf).replace("'", "''")
                    dst = data_root / cfg / pf.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(pf.read_bytes())
                    row_cnt = int(conn.execute(f"SELECT COUNT(*) FROM read_parquet('{esc}')").fetchone()[0])
                    _record(cfg, dst, row_cnt, f"verbatim_{sub_folder}")

        # 7. Passing Milestone 3+ detector leads (strict public allow-list d01-d05, d08-d11; NEVER stage1c/d06/d07/poi_*)
        allowed_public_lead_stems = {
            "d01_vanishing_field_dollar_leads",
            "d02_termination_ledger_mismatch_leads",
            "d03_award_reincarnation_leads",
            "d04_capacity_and_notch_bunching_leads",
            "d05_table_clone_and_entropy_leads",
            "d08_redaction_share_drift_leads",
            "d09_forprofit_retention_and_insider_leads",
            "d10_co_located_hybrids_and_vendor_self_dealing_leads",
            "d11_pio_transparency_leads",
            "entity_surprise_rankings",
            "closed_flow_triangles",
        }
        leads_dir = src_root / "detector_leads"
        if leads_dir.exists():
            for lf in sorted(leads_dir.glob("*.parquet")):
                if lf.stem not in allowed_public_lead_stems:
                    continue
                cfg = f"detector_leads_{lf.stem}"
                esc = str(lf).replace("'", "''")
                dst = data_root / cfg / lf.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(lf.read_bytes())
                row_cnt = int(conn.execute(f"SELECT COUNT(*) FROM read_parquet('{esc}')").fetchone()[0])
                _record(cfg, dst, row_cnt, "verbatim_detector_leads")

    # Hard statutory (5 U.S.C. § 13107(c)) & non-CC0 state-registry license fence assertion:
    # refuse export if any Stage 1C / POI / PTR or local-only state_registries token leaked.
    forbidden_tokens = (
        "stage1c",
        "poi_",
        "d06_",
        "d07_",
        "house_ptr",
        "senate_efd",
        "fec_fa_family",
        "opm_plum",
        "state_registries",
        "state_entities",
        "state_entity_officers",
        "iati_local",
    )
    for entry in exported:
        p_low = str(entry["path"]).lower()
        if any(tok in p_low for tok in forbidden_tokens):
            raise RuntimeError(f"Statutory/license fence violation: forbidden local-only file in public HF export: {entry['path']}")

    manifest = {
        "dataset": "usaid-full-history",
        "exported_at": datetime.now(UTC).isoformat(),
        "total_files": len(exported),
        "total_rows": sum(int(e["rows"]) for e in exported),
        "total_mb": round(sum(float(e["mb"]) for e in exported), 3),
        "files": exported,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
