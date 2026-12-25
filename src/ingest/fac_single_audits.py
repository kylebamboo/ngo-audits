"""Stage 1A ingester: FAC Single Audits unified across Census Historic (1998-2015) and GSA (2016-2026)."""

from __future__ import annotations

import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.config import PARQUET_DIR, ensure_data_dirs
from common.parquet_io import ParquetWriteResult, memory_duckdb, write_sorted_zstd_parquet
from ingest.checkpoints import record_ingestion_run, stream_download_tempfile

FAC_GSA_BASE = "https://app.fac.gov/dissemination/public-data/gsa/full"
FAC_HISTORIC_ZIP = "https://app.fac.gov/dissemination/public-data/census/csv/census-1998-2015.zip"
FAC_HISTORIC_YEAR_FMT = "https://app.fac.gov/dissemination/public-data/census/csv/census-{year}.zip"

GSA_REQUIRED_TABLES = (
    "general.csv",
    "federal_awards.csv",
    "passthrough.csv",
    "additional_eins.csv",
    "additional_ueis.csv",
)


def _norm_sql_ein(col: str) -> str:
    return (
        f"CASE WHEN length(regexp_replace(COALESCE({col}, ''), '[^0-9]', '', 'g')) BETWEEN 1 AND 9 "
        f"AND lpad(regexp_replace(COALESCE({col}, ''), '[^0-9]', '', 'g'), 9, '0') <> '000000000' "
        f"THEN lpad(regexp_replace(COALESCE({col}, ''), '[^0-9]', '', 'g'), 9, '0') ELSE NULL END"
    )


def _norm_sql_duns(col: str) -> str:
    return _norm_sql_ein(col)


def _norm_sql_uei(col: str) -> str:
    return (
        f"CASE WHEN length(upper(regexp_replace(COALESCE({col}, ''), '[^A-Za-z0-9]', '', 'g'))) = 12 "
        f"THEN upper(regexp_replace(COALESCE({col}, ''), '[^A-Za-z0-9]', '', 'g')) ELSE NULL END"
    )


def _norm_sql_name(col: str) -> str:
    return (
        f"trim(regexp_replace(regexp_replace("
        f"replace(upper(COALESCE({col}, '')), '&', ' AND '), "
        f"'[^A-Z0-9 ]', ' ', 'g'), '\\s+', ' ', 'g'))"
    )


def _extract_historic_tables(zip_path: Path, extract_dir: Path) -> dict[str, list[Path]]:
    """Extract only needed Census SF-SAC CSV/TXT tables from historic ZIP."""
    buckets: dict[str, list[Path]] = {
        "header": [],
        "audits": [],
        "passthrough": [],
        "eins": [],
        "ueis": [],
    }
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            upper = Path(member).name.upper()
            if member.endswith("/") or not (upper.endswith(".CSV") or upper.endswith(".TXT")):
                continue
            target_bucket: str | None = None
            if "AUDITHEADER" in upper or upper.startswith("GEN"):
                target_bucket = "header"
            elif "PASSTHROUGH" in upper:
                target_bucket = "passthrough"
            elif "ELECEIN" in upper or "EINS" in upper:
                target_bucket = "eins"
            elif "ELECUEI" in upper or "UEIS" in upper or "DUNS" in upper:
                target_bucket = "ueis"
            elif "ELECAUDITS" in upper or upper.startswith("CFDA"):
                target_bucket = "audits"

            if target_bucket is None:
                continue
            safe_name = member.replace("/", "_").replace("\\", "_")
            out = extract_dir / safe_name
            with zf.open(member) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            buckets[target_bucket].append(out)
    return buckets


def _safe_col(existing: set[str], candidates: tuple[str, ...], cast: str = "VARCHAR") -> str:
    for cand in candidates:
        if cand in existing:
            return f'CAST("{cand}" AS {cast})'
    return f"CAST(NULL AS {cast})"


def _load_union_view(
    conn,
    view_name: str,
    paths: list[Path],
    column_specs: dict[str, tuple[str, ...]],
) -> bool:
    """Create a normalized UNION ALL view across heterogeneous historic CSV schemas."""
    if not paths:
        return False
    select_parts: list[str] = []
    for idx, path in enumerate(paths):
        escaped = str(path).replace("'", "''")
        tmp_v = f"_raw_{view_name}_{idx}"
        conn.execute(
            f"""
            CREATE TEMP VIEW {tmp_v} AS
            SELECT * FROM read_csv_auto(
                '{escaped}',
                header=true,
                all_varchar=true,
                ignore_errors=true,
                strict_mode=false,
                null_padding=true,
                parallel=false,
                sample_size=20000
            )
            """
        )
        cols = {r[0] for r in conn.execute(f"DESCRIBE {tmp_v}").fetchall()}
        exprs = [f"{_safe_col(cols, cands)} AS {alias}" for alias, cands in column_specs.items()]
        select_parts.append(f"SELECT {', '.join(exprs)} FROM {tmp_v}")

    conn.execute(f"CREATE TEMP VIEW {view_name} AS " + " UNION ALL ".join(select_parts))
    return True


def ingest_fac_single_audits(
    *,
    include_gsa: bool = True,
    include_historic: bool = True,
    historic_years: list[int] | None = None,
    dest_dir: Path | None = None,
    record_db: bool = True,
) -> tuple[ParquetWriteResult, ParquetWriteResult]:
    """Ingest FAC Single Audits (1998-2026) -> fac_single_audits.parquet + fac_entity_identifiers.parquet."""
    ensure_data_dirs()
    out_dir = dest_dir or (PARQUET_DIR / "fac")
    out_dir.mkdir(parents=True, exist_ok=True)
    audits_out = out_dir / "fac_single_audits.parquet"
    ids_out = out_dir / "fac_entity_identifiers.parquet"

    work_dir = PARQUET_DIR.parent / ".cache" / "fac_stage"
    work_dir.mkdir(parents=True, exist_ok=True)
    cleanup_cache = False
    try:
        gsa_paths: dict[str, Path] = {}
        hist_buckets: dict[str, list[Path]] = {
            "header": [],
            "audits": [],
            "passthrough": [],
            "eins": [],
            "ueis": [],
        }

        def _download_gsa(fname: str) -> tuple[str, Path]:
            dst = work_dir / f"gsa_{fname}"
            if dst.exists() and dst.stat().st_size > 0:
                return fname, dst
            url = f"{FAC_GSA_BASE}/{fname}"
            with stream_download_tempfile(url, suffix=f"_{fname}", timeout=600.0) as tmp:
                shutil.copy2(tmp, dst)
                return fname, dst

        def _download_hist_zip(url: str, tag: str) -> Path:
            dst = work_dir / f"hist_{tag}.zip"
            if dst.exists() and dst.stat().st_size > 0:
                return dst
            with stream_download_tempfile(url, suffix=f"_{tag}.zip", timeout=600.0) as tmp:
                shutil.copy2(tmp, dst)
                return dst

        with ThreadPoolExecutor(max_workers=6) as pool:
            gsa_futures = (
                [pool.submit(_download_gsa, fn) for fn in GSA_REQUIRED_TABLES]
                if include_gsa
                else []
            )
            hist_futures = []
            if include_historic:
                if historic_years:
                    for yr in historic_years:
                        hist_futures.append(
                            pool.submit(
                                _download_hist_zip,
                                FAC_HISTORIC_YEAR_FMT.format(year=yr),
                                f"census_{yr}",
                            )
                        )
                else:
                    hist_futures.append(
                        pool.submit(_download_hist_zip, FAC_HISTORIC_ZIP, "census_all")
                    )

            for fut in gsa_futures:
                fname, dst = fut.result()
                gsa_paths[fname] = dst

            if hist_futures:
                hist_extract = work_dir / "historic_csvs"
                hist_extract.mkdir(parents=True, exist_ok=True)
                for fut in hist_futures:
                    zpath = fut.result()
                    b = _extract_historic_tables(zpath, hist_extract)
                    for k, v in b.items():
                        hist_buckets[k].extend(v)
                    zpath.unlink(missing_ok=True)

        with memory_duckdb() as conn:
            audit_unions: list[str] = []
            id_unions: list[str] = []

            if include_gsa and "general.csv" in gsa_paths and "federal_awards.csv" in gsa_paths:
                for fname, p in gsa_paths.items():
                    vname = "gsa_" + fname.replace(".csv", "")
                    esc = str(p).replace("'", "''")
                    conn.execute(
                        f"""
                        CREATE TEMP VIEW {vname} AS
                        SELECT * FROM read_csv_auto(
                            '{esc}',
                            header=true,
                            all_varchar=true,
                            ignore_errors=true,
                            strict_mode=false,
                            null_padding=true,
                            parallel=false,
                            sample_size=20000
                        )
                        """
                    )

                # Aggregate passthrough names/IDs per (report_id, award_reference) to avoid row fanout.
                conn.execute(
                    """
                    CREATE TEMP VIEW gsa_pt_agg AS
                    SELECT
                        report_id,
                        award_reference,
                        string_agg(DISTINCT passthrough_name, ' | ') AS passthrough_name,
                        string_agg(DISTINCT passthrough_id, ' | ') AS passthrough_id
                    FROM gsa_passthrough
                    GROUP BY report_id, award_reference
                    """
                )

                gsa_gen_cols = {r[0] for r in conn.execute("DESCRIBE gsa_general").fetchall()}
                gsa_awd_cols = {r[0] for r in conn.execute("DESCRIBE gsa_federal_awards").fetchall()}

                ein_col = "g.auditee_ein" if "auditee_ein" in gsa_gen_cols else "NULL"
                duns_col = "g.auditee_duns" if "auditee_duns" in gsa_gen_cols else "NULL"
                uei_col = "g.auditee_uei" if "auditee_uei" in gsa_gen_cols else "NULL"
                auditor_ein_col = "g.auditor_ein" if "auditor_ein" in gsa_gen_cols else "NULL"
                cfda_expr = (
                    "a.federal_agency_prefix || '.' || a.federal_award_extension"
                    if {"federal_agency_prefix", "federal_award_extension"} <= gsa_awd_cols
                    else ("a.cfda" if "cfda" in gsa_awd_cols else "NULL")
                )
                amt_col = "a.amount_expended" if "amount_expended" in gsa_awd_cols else "NULL"
                direct_col = "a.is_direct" if "is_direct" in gsa_awd_cols else "NULL"
                pt_flag_col = "a.is_passthrough_award" if "is_passthrough_award" in gsa_awd_cols else "NULL"
                pt_amt_col = "a.passthrough_amount" if "passthrough_amount" in gsa_awd_cols else "NULL"
                mw_col = "g.is_sp_framework_required" if "is_sp_framework_required" in gsa_gen_cols else "NULL"
                for cand in (
                    "is_internal_control_material_weakness_disclosed",
                    "sp_framework_material_weakness",
                    "gaap_results_material_weakness",
                    "is_material_weakness",
                ):
                    if cand in gsa_gen_cols:
                        mw_col = f"g.{cand}"
                        break

                audit_unions.append(
                    f"""
                    SELECT
                        'GSA_2016_PLUS' AS source_era,
                        a.report_id AS report_id,
                        TRY_CAST(g.audit_year AS INTEGER) AS audit_year,
                        {_norm_sql_ein(ein_col)} AS auditee_ein,
                        {_norm_sql_duns(duns_col)} AS auditee_duns,
                        {_norm_sql_uei(uei_col)} AS auditee_uei,
                        g.auditee_name AS auditee_name,
                        {_norm_sql_name('g.auditee_name')} AS auditee_name_norm,
                        upper(trim(g.auditee_state)) AS auditee_state,
                        substr(regexp_replace(COALESCE(g.auditee_zip, ''), '[^0-9]', '', 'g'), 1, 5) AS auditee_zip5,
                        {_norm_sql_ein(auditor_ein_col)} AS auditor_ein,
                        trim({cfda_expr}) AS cfda_number,
                        a.federal_program_name AS program_name,
                        TRY_CAST({amt_col} AS DOUBLE) AS award_amount,
                        TRY_CAST({pt_amt_col} AS DOUBLE) AS passthrough_amount,
                        upper(COALESCE({direct_col}, '')) IN ('Y', 'YES', 'TRUE', 'T', '1') AS is_direct,
                        upper(COALESCE({pt_flag_col}, '')) IN ('Y', 'YES', 'TRUE', 'T', '1') AS is_passthrough_out,
                        pt.passthrough_name AS passthrough_name,
                        pt.passthrough_id AS passthrough_id,
                        COALESCE(a.findings_count, '0') AS findings_count_raw,
                        {mw_col} AS material_weakness_raw
                    FROM gsa_federal_awards a
                    LEFT JOIN gsa_general g ON a.report_id = g.report_id
                    LEFT JOIN gsa_pt_agg pt
                        ON a.report_id = pt.report_id AND a.award_reference = pt.award_reference
                    """
                )

                id_unions.append(
                    f"""
                    SELECT
                        'GSA_GENERAL' AS source_era,
                        g.report_id AS report_id,
                        TRY_CAST(g.audit_year AS INTEGER) AS audit_year,
                        {_norm_sql_ein(ein_col)} AS auditee_ein,
                        {_norm_sql_duns(duns_col)} AS auditee_duns,
                        {_norm_sql_uei(uei_col)} AS auditee_uei,
                        {_norm_sql_name('g.auditee_name')} AS auditee_name_norm,
                        upper(trim(g.auditee_state)) AS auditee_state,
                        substr(regexp_replace(COALESCE(g.auditee_zip, ''), '[^0-9]', '', 'g'), 1, 5) AS auditee_zip5
                    FROM gsa_general g
                    """
                )
                if "additional_eins.csv" in gsa_paths:
                    id_unions.append(
                        f"""
                        SELECT
                            'GSA_ADDITIONAL_EIN' AS source_era,
                            ae.report_id AS report_id,
                            TRY_CAST(g.audit_year AS INTEGER) AS audit_year,
                            {_norm_sql_ein('ae.additional_ein')} AS auditee_ein,
                            {_norm_sql_duns(duns_col)} AS auditee_duns,
                            {_norm_sql_uei(uei_col)} AS auditee_uei,
                            {_norm_sql_name('g.auditee_name')} AS auditee_name_norm,
                            upper(trim(g.auditee_state)) AS auditee_state,
                            substr(regexp_replace(COALESCE(g.auditee_zip, ''), '[^0-9]', '', 'g'), 1, 5) AS auditee_zip5
                        FROM gsa_additional_eins ae
                        LEFT JOIN gsa_general g ON ae.report_id = g.report_id
                        """
                    )
                if "additional_ueis.csv" in gsa_paths:
                    id_unions.append(
                        f"""
                        SELECT
                            'GSA_ADDITIONAL_UEI' AS source_era,
                            au.report_id AS report_id,
                            TRY_CAST(g.audit_year AS INTEGER) AS audit_year,
                            {_norm_sql_ein(ein_col)} AS auditee_ein,
                            {_norm_sql_duns(duns_col)} AS auditee_duns,
                            {_norm_sql_uei('au.additional_uei')} AS auditee_uei,
                            {_norm_sql_name('g.auditee_name')} AS auditee_name_norm,
                            upper(trim(g.auditee_state)) AS auditee_state,
                            substr(regexp_replace(COALESCE(g.auditee_zip, ''), '[^0-9]', '', 'g'), 1, 5) AS auditee_zip5
                        FROM gsa_additional_ueis au
                        LEFT JOIN gsa_general g ON au.report_id = g.report_id
                        """
                    )

            if include_historic and hist_buckets["header"] and hist_buckets["audits"]:
                _load_union_view(
                    conn,
                    "hist_header",
                    hist_buckets["header"],
                    {
                        "audit_year": ("AUDITYEAR", "audityear", "AUDIT_YEAR"),
                        "dbkey": ("DBKEY", "dbkey"),
                        "ein": ("EIN", "ein", "AUDITEE_EIN"),
                        "duns": ("DUNS", "duns", "AUDITEE_DUNS"),
                        "uei": ("UEI", "uei", "AUDITEE_UEI"),
                        "auditee_name": ("AUDITEENAME", "auditeename", "AUDITEE_NAME"),
                        "state": ("STATE", "state", "AUDITEE_STATE"),
                        "zipcode": ("ZIPCODE", "zipcode", "AUDITEE_ZIP"),
                        "auditor_ein": ("CPA_EIN", "AUDITOR_EIN", "CPAEIN"),
                        "material_weakness": ("MATERIALWEAKNESS", "materialweakness"),
                    },
                )
                _load_union_view(
                    conn,
                    "hist_audits",
                    hist_buckets["audits"],
                    {
                        "audit_year": ("AUDITYEAR", "audityear"),
                        "dbkey": ("DBKEY", "dbkey"),
                        "elecauditsid": ("ELECAUDITSID", "elecauditsid"),
                        "cfda": ("CFDA", "cfda"),
                        "program_name": ("FEDERALPROGRAMNAME", "CFDA_PROGRAM_NAME", "federalprogramname"),
                        "amount": ("AMOUNT", "amount"),
                        "direct": ("DIRECT", "direct"),
                        "passthroughaward": ("PASSTHROUGHAWARD", "passthroughaward"),
                        "passthroughamount": ("PASSTHROUGHAMOUNT", "passthroughamount"),
                        "findings_count": ("FINDINGSCOUNT", "findingscount"),
                    },
                )
                has_hist_pt = _load_union_view(
                    conn,
                    "hist_pt_raw",
                    hist_buckets["passthrough"],
                    {
                        "audit_year": ("AUDITYEAR", "audityear"),
                        "dbkey": ("DBKEY", "dbkey"),
                        "elecauditsid": ("ELECAUDITSID", "elecauditsid"),
                        "pt_name": ("PASSTHROUGHNAME", "passthroughname"),
                        "pt_id": ("PASSTHROUGHID", "passthroughid"),
                    },
                )
                if has_hist_pt:
                    conn.execute(
                        """
                        CREATE TEMP VIEW hist_pt_agg AS
                        SELECT
                            audit_year,
                            dbkey,
                            elecauditsid,
                            string_agg(DISTINCT pt_name, ' | ') AS passthrough_name,
                            string_agg(DISTINCT pt_id, ' | ') AS passthrough_id
                        FROM hist_pt_raw
                        GROUP BY audit_year, dbkey, elecauditsid
                        """
                    )
                    pt_join = (
                        "LEFT JOIN hist_pt_agg pt ON a.audit_year = pt.audit_year "
                        "AND a.dbkey = pt.dbkey AND a.elecauditsid = pt.elecauditsid"
                    )
                    pt_cols = "pt.passthrough_name AS passthrough_name, pt.passthrough_id AS passthrough_id"
                else:
                    pt_join = ""
                    pt_cols = "CAST(NULL AS VARCHAR) AS passthrough_name, CAST(NULL AS VARCHAR) AS passthrough_id"

                audit_unions.append(
                    f"""
                    SELECT
                        'CENSUS_1998_2015' AS source_era,
                        a.audit_year || '-' || a.dbkey AS report_id,
                        TRY_CAST(a.audit_year AS INTEGER) AS audit_year,
                        {_norm_sql_ein('h.ein')} AS auditee_ein,
                        {_norm_sql_duns('h.duns')} AS auditee_duns,
                        {_norm_sql_uei('h.uei')} AS auditee_uei,
                        h.auditee_name AS auditee_name,
                        {_norm_sql_name('h.auditee_name')} AS auditee_name_norm,
                        upper(trim(h.state)) AS auditee_state,
                        substr(regexp_replace(COALESCE(h.zipcode, ''), '[^0-9]', '', 'g'), 1, 5) AS auditee_zip5,
                        {_norm_sql_ein('h.auditor_ein')} AS auditor_ein,
                        trim(a.cfda) AS cfda_number,
                        a.program_name AS program_name,
                        TRY_CAST(a.amount AS DOUBLE) AS award_amount,
                        TRY_CAST(a.passthroughamount AS DOUBLE) AS passthrough_amount,
                        upper(COALESCE(a.direct, '')) IN ('Y', 'YES', 'TRUE', 'T', '1') AS is_direct,
                        upper(COALESCE(a.passthroughaward, '')) IN ('Y', 'YES', 'TRUE', 'T', '1') AS is_passthrough_out,
                        {pt_cols},
                        COALESCE(a.findings_count, '0') AS findings_count_raw,
                        h.material_weakness AS material_weakness_raw
                    FROM hist_audits a
                    LEFT JOIN hist_header h
                        ON a.audit_year = h.audit_year AND a.dbkey = h.dbkey
                    {pt_join}
                    """
                )

                id_unions.append(
                    f"""
                    SELECT
                        'CENSUS_HEADER' AS source_era,
                        h.audit_year || '-' || h.dbkey AS report_id,
                        TRY_CAST(h.audit_year AS INTEGER) AS audit_year,
                        {_norm_sql_ein('h.ein')} AS auditee_ein,
                        {_norm_sql_duns('h.duns')} AS auditee_duns,
                        {_norm_sql_uei('h.uei')} AS auditee_uei,
                        {_norm_sql_name('h.auditee_name')} AS auditee_name_norm,
                        upper(trim(h.state)) AS auditee_state,
                        substr(regexp_replace(COALESCE(h.zipcode, ''), '[^0-9]', '', 'g'), 1, 5) AS auditee_zip5
                    FROM hist_header h
                    """
                )

                if hist_buckets["eins"]:
                    _load_union_view(
                        conn,
                        "hist_eins",
                        hist_buckets["eins"],
                        {
                            "audit_year": ("AUDITYEAR", "audityear"),
                            "dbkey": ("DBKEY", "dbkey"),
                            "ein": ("EIN", "ein"),
                        },
                    )
                    id_unions.append(
                        f"""
                        SELECT
                            'CENSUS_ELECEINS' AS source_era,
                            e.audit_year || '-' || e.dbkey AS report_id,
                            TRY_CAST(e.audit_year AS INTEGER) AS audit_year,
                            {_norm_sql_ein('e.ein')} AS auditee_ein,
                            {_norm_sql_duns('h.duns')} AS auditee_duns,
                            {_norm_sql_uei('h.uei')} AS auditee_uei,
                            {_norm_sql_name('h.auditee_name')} AS auditee_name_norm,
                            upper(trim(h.state)) AS auditee_state,
                            substr(regexp_replace(COALESCE(h.zipcode, ''), '[^0-9]', '', 'g'), 1, 5) AS auditee_zip5
                        FROM hist_eins e
                        LEFT JOIN hist_header h
                            ON e.audit_year = h.audit_year AND e.dbkey = h.dbkey
                        """
                    )
                if hist_buckets["ueis"]:
                    _load_union_view(
                        conn,
                        "hist_ueis",
                        hist_buckets["ueis"],
                        {
                            "audit_year": ("AUDITYEAR", "audityear"),
                            "dbkey": ("DBKEY", "dbkey"),
                            "duns": ("DUNS", "duns"),
                            "uei": ("UEI", "uei"),
                        },
                    )
                    id_unions.append(
                        f"""
                        SELECT
                            'CENSUS_ELECUEIS' AS source_era,
                            u.audit_year || '-' || u.dbkey AS report_id,
                            TRY_CAST(u.audit_year AS INTEGER) AS audit_year,
                            {_norm_sql_ein('h.ein')} AS auditee_ein,
                            {_norm_sql_duns('COALESCE(u.duns, h.duns)')} AS auditee_duns,
                            {_norm_sql_uei('COALESCE(u.uei, h.uei)')} AS auditee_uei,
                            {_norm_sql_name('h.auditee_name')} AS auditee_name_norm,
                            upper(trim(h.state)) AS auditee_state,
                            substr(regexp_replace(COALESCE(h.zipcode, ''), '[^0-9]', '', 'g'), 1, 5) AS auditee_zip5
                        FROM hist_ueis u
                        LEFT JOIN hist_header h
                            ON u.audit_year = h.audit_year AND u.dbkey = h.dbkey
                        """
                    )

            if not audit_unions:
                raise RuntimeError("No FAC tables were loaded (both GSA and historic empty).")

            audits_result = write_sorted_zstd_parquet(
                conn=conn,
                select_sql=" UNION ALL ".join(audit_unions),
                dest_path=audits_out,
                order_by="auditee_ein, audit_year, cfda_number",
            )
            ids_result = write_sorted_zstd_parquet(
                conn=conn,
                select_sql=f"SELECT DISTINCT * FROM ({' UNION ALL '.join(id_unions)})",
                dest_path=ids_out,
                order_by="auditee_ein, auditee_uei, auditee_duns, audit_year",
            )
        cleanup_cache = True
    finally:
        if cleanup_cache:
            shutil.rmtree(work_dir, ignore_errors=True)

    if record_db:
        key = (
            f"gsa_{int(include_gsa)}_hist_{'all' if not historic_years else '_'.join(map(str, historic_years))}"
        )
        record_ingestion_run(
            stage="1A",
            dataset_name="fac_single_audits",
            partition_key=key,
            source_url=FAC_GSA_BASE,
            result=audits_result,
        )
        record_ingestion_run(
            stage="1A",
            dataset_name="fac_entity_identifiers",
            partition_key=key,
            source_url=FAC_GSA_BASE,
            result=ids_result,
        )
    return audits_result, ids_result
