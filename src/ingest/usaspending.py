"""Stage 1A ingester: USAspending Prime & Sub-Awards (FY2008-2026 ZIPs + FY2001-2007 API chunks)."""

from __future__ import annotations

import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Literal

import httpx

from common.config import PARQUET_DIR, ensure_data_dirs
from common.parquet_io import ParquetWriteResult, memory_duckdb, write_sorted_zstd_parquet
from ingest.checkpoints import record_ingestion_run, stream_download_tempfile

USASPENDING_API_BASE = "https://api.usaspending.gov"

# Verified via POST /api/v2/bulk_download/list_agencies/
TARGET_AGENCIES: dict[str, dict[str, str | int]] = {
    "072": {"toptier_agency_id": 65, "name": "Agency for International Development", "acronym": "USAID"},
    "019": {"toptier_agency_id": 21, "name": "Department of State", "acronym": "DOS"},
    "077": {
        "toptier_agency_id": 196,
        "name": "U.S. International Development Finance Corporation",
        "acronym": "DFC",
    },
}

AwardKind = Literal["contracts", "assistance"]


def _first_present(cols: set[str], candidates: tuple[str, ...], cast: str = "VARCHAR") -> str:
    for cand in candidates:
        if cand in cols:
            return f'TRY_CAST("{cand}" AS {cast})' if cast != "VARCHAR" else f'CAST("{cand}" AS VARCHAR)'
    return f"CAST(NULL AS {cast})"


def _normalize_prime_zip_to_parquet(
    zip_path: Path,
    *,
    award_kind: AwardKind,
    fiscal_year: int,
    dest_path: Path,
) -> ParquetWriteResult:
    """Extract CSVs from a USAspending ZIP in temp scratch, stream-filter, and write sorted ZSTD Parquet."""
    extract_dir = Path(tempfile.mkdtemp(prefix="usaid_audit_usasp_"))
    try:
        csv_files: list[Path] = []
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if name.lower().endswith(".csv") and not name.endswith("/"):
                    out = extract_dir / Path(name).name
                    with zf.open(name) as src, out.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
                    csv_files.append(out)

        if not csv_files:
            raise RuntimeError(f"No CSV files found inside {zip_path}")

        with memory_duckdb() as conn:
            select_parts: list[str] = []
            for idx, csv_file in enumerate(csv_files):
                esc = str(csv_file).replace("'", "''")
                vname = f"_raw_usasp_{idx}"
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
                cols = {r[0] for r in conn.execute(f"DESCRIBE {vname}").fetchall()}

                unique_id = _first_present(
                    cols,
                    ("contract_award_unique_key", "assistance_award_unique_key", "generated_unique_award_id"),
                )
                parent_unique_id = _first_present(cols, ("parent_award_id_unique_key", "parent_generated_unique_award_id"))
                piid = _first_present(cols, ("award_id_piid",))
                parent_piid = _first_present(cols, ("parent_award_id_piid", "parent_award_piid"))
                fain = _first_present(cols, ("award_id_fain",))
                uri = _first_present(cols, ("award_id_uri",))
                mod_num = _first_present(cols, ("modification_number",))
                action_date = _first_present(cols, ("action_date",))
                fy_expr = _first_present(cols, ("action_date_fiscal_year",), "INTEGER")
                awarding_code = _first_present(cols, ("awarding_agency_code",))
                awarding_sub_code = _first_present(cols, ("awarding_sub_agency_code",))
                funding_code = _first_present(cols, ("funding_agency_code",))
                cfda_num = _first_present(cols, ("cfda_number", "assistance_listing_number"))
                award_type_code = _first_present(cols, ("award_type_code",))
                idv_type_code = _first_present(cols, ("idv_type_code", "type_of_idc_code"))
                action_type_code = _first_present(cols, ("action_type_code",))
                obligation = _first_present(cols, ("federal_action_obligation",), "DOUBLE")
                ceiling = _first_present(
                    cols,
                    ("base_and_all_options_value", "potential_total_value_of_award", "total_funding_amount"),
                    "DOUBLE",
                )
                outlay = _first_present(
                    cols,
                    (
                        "total_outlayed_amount_for_overall_award",
                        "total_outlayed_amount",
                        "total_outlays",
                    ),
                    "DOUBLE",
                )
                pop_start = _first_present(cols, ("period_of_performance_start_date",))
                pop_end = _first_present(
                    cols,
                    ("period_of_performance_current_end_date", "period_of_performance_potential_end_date"),
                )
                uei = _first_present(cols, ("recipient_uei",))
                duns = _first_present(cols, ("recipient_duns",))
                rec_name = _first_present(cols, ("recipient_name",))
                rec_country = _first_present(cols, ("recipient_country_code",))
                rec_state = _first_present(cols, ("recipient_state_code",))
                rec_zip = _first_present(cols, ("recipient_zip_4_code", "recipient_zip_code"))
                pop_country = _first_present(cols, ("primary_place_of_performance_country_code",))
                desc = _first_present(cols, ("transaction_description", "award_description", "prime_award_base_transaction_description"))
                psc = _first_present(cols, ("product_or_service_code",))
                naics = _first_present(cols, ("naics_code",))
                parent_uei = _first_present(cols, ("recipient_parent_uei",))
                parent_duns = _first_present(cols, ("recipient_parent_duns",))
                parent_name = _first_present(cols, ("recipient_parent_name",))
                awd_off_code = _first_present(cols, ("awarding_office_code",))
                awd_off_name = _first_present(cols, ("awarding_office_name",))
                fnd_off_code = _first_present(cols, ("funding_office_code",))
                fnd_off_name = _first_present(cols, ("funding_office_name",))
                ext_comp_code = _first_present(cols, ("extent_competed_code",))
                ext_comp = _first_present(cols, ("extent_competed",))
                num_offers = _first_present(cols, ("number_of_offers_received",), "INTEGER")
                hco_exprs = []
                for idx_o in range(1, 6):
                    oname = _first_present(cols, (f"highly_compensated_officer_{idx_o}_name",))
                    oamt = _first_present(cols, (f"highly_compensated_officer_{idx_o}_amount",), "DOUBLE")
                    hco_exprs.append(f"{oname} AS highly_compensated_officer_{idx_o}_name")
                    hco_exprs.append(f"{oamt} AS highly_compensated_officer_{idx_o}_amount")
                hco_sql = ",\n                        ".join(hco_exprs)

                select_parts.append(
                    f"""
                    SELECT
                        '{award_kind}' AS award_kind,
                        COALESCE({unique_id}, {awarding_code} || '_' || COALESCE({piid}, {fain}, {uri}, '')) AS generated_unique_award_id,
                        {parent_unique_id} AS parent_generated_unique_award_id,
                        {piid} AS award_id_piid,
                        {parent_piid} AS parent_award_piid,
                        {fain} AS award_id_fain,
                        {uri} AS award_id_uri,
                        {mod_num} AS modification_number,
                        {action_date} AS action_date,
                        COALESCE({fy_expr}, {int(fiscal_year)}) AS fiscal_year,
                        lpad(trim(COALESCE({awarding_code}, '')), 3, '0') AS awarding_agency_code,
                        trim(COALESCE({awarding_sub_code}, '')) AS awarding_sub_agency_code,
                        lpad(trim(COALESCE({funding_code}, '')), 3, '0') AS funding_agency_code,
                        trim(COALESCE({cfda_num}, '')) AS cfda_number,
                        {award_type_code} AS award_type_code,
                        {idv_type_code} AS idv_type_code,
                        {action_type_code} AS action_type_code,
                        {obligation} AS federal_action_obligation,
                        {ceiling} AS base_and_all_options_value,
                        {outlay} AS total_outlayed_amount,
                        {pop_start} AS period_of_performance_start_date,
                        {pop_end} AS period_of_performance_current_end_date,
                        CASE WHEN length(upper(regexp_replace(COALESCE({uei}, ''), '[^A-Za-z0-9]', '', 'g'))) = 12
                             THEN upper(regexp_replace(COALESCE({uei}, ''), '[^A-Za-z0-9]', '', 'g'))
                             ELSE NULL END AS recipient_uei,
                        CASE WHEN length(regexp_replace(COALESCE({duns}, ''), '[^0-9]', '', 'g')) BETWEEN 1 AND 9
                             THEN lpad(regexp_replace(COALESCE({duns}, ''), '[^0-9]', '', 'g'), 9, '0')
                             ELSE NULL END AS recipient_duns,
                        {rec_name} AS recipient_name,
                        trim(regexp_replace(regexp_replace(replace(upper(COALESCE({rec_name}, '')), '&', ' AND '), '[^A-Z0-9 ]', ' ', 'g'), '\\s+', ' ', 'g')) AS recipient_name_norm,
                        upper(trim(COALESCE({rec_country}, ''))) AS recipient_country_code,
                        upper(trim(COALESCE({rec_state}, ''))) AS recipient_state_code,
                        substr(regexp_replace(COALESCE({rec_zip}, ''), '[^0-9]', '', 'g'), 1, 5) AS recipient_zip5,
                        upper(trim(COALESCE({pop_country}, ''))) AS pop_country_code,
                        trim(COALESCE({psc}, '')) AS product_or_service_code,
                        trim(COALESCE({naics}, '')) AS naics_code,
                        CASE WHEN length(upper(regexp_replace(COALESCE({parent_uei}, ''), '[^A-Za-z0-9]', '', 'g'))) = 12
                             THEN upper(regexp_replace(COALESCE({parent_uei}, ''), '[^A-Za-z0-9]', '', 'g'))
                             ELSE NULL END AS recipient_parent_uei,
                        CASE WHEN length(regexp_replace(COALESCE({parent_duns}, ''), '[^0-9]', '', 'g')) BETWEEN 1 AND 9
                             THEN lpad(regexp_replace(COALESCE({parent_duns}, ''), '[^0-9]', '', 'g'), 9, '0')
                             ELSE NULL END AS recipient_parent_duns,
                        {parent_name} AS recipient_parent_name,
                        trim(regexp_replace(regexp_replace(replace(upper(COALESCE({parent_name}, '')), '&', ' AND '), '[^A-Z0-9 ]', ' ', 'g'), '\\s+', ' ', 'g')) AS recipient_parent_name_norm,
                        {awd_off_code} AS awarding_office_code,
                        {awd_off_name} AS awarding_office_name,
                        {fnd_off_code} AS funding_office_code,
                        {fnd_off_name} AS funding_office_name,
                        {ext_comp_code} AS extent_competed_code,
                        {ext_comp} AS extent_competed,
                        {num_offers} AS number_of_offers_received,
                        {hco_sql},
                        {desc} AS award_description
                    FROM {vname}
                    WHERE
                        lpad(trim(COALESCE({awarding_code}, '')), 3, '0') IN ('072', '019', '077')
                        OR lpad(trim(COALESCE({funding_code}, '')), 3, '0') IN ('072', '019', '077')
                        OR trim(COALESCE({cfda_num}, '')) LIKE '98.%'
                        OR trim(COALESCE({cfda_num}, '')) LIKE '19.%'
                        OR trim(COALESCE({cfda_num}, '')) LIKE '77.%'
                    """
                )

            return write_sorted_zstd_parquet(
                conn=conn,
                select_sql=" UNION ALL ".join(select_parts),
                dest_path=dest_path,
                order_by="generated_unique_award_id, action_date, modification_number",
            )
    finally:
        shutil.rmtree(extract_dir, ignore_errors=True)


def _usaspending_post_with_backoff(client: httpx.Client, path: str, body: dict[str, object]) -> httpx.Response:
    """POST to api.usaspending.gov with polite backoff on CloudFront 403/429 throttling."""
    last_resp: httpx.Response | None = None
    for attempt in range(1, 6):
        resp = client.post(path, json=body)
        if resp.status_code in (403, 429, 502, 503, 504):
            last_resp = resp
            time.sleep(min(45.0, 5.0 * attempt))
            continue
        resp.raise_for_status()
        return resp
    assert last_resp is not None
    last_resp.raise_for_status()
    return last_resp


def list_agency_archive_url(agency_code: str, fiscal_year: int, award_kind: AwardKind) -> str | None:
    """Resolve the latest pre-built per-agency Full Award Data Archive ZIP URL for an exact FY."""
    info = TARGET_AGENCIES[agency_code]
    headers = {"User-Agent": "usaid-audit/0.1 (public-record bulk ingestion)"}
    with httpx.Client(base_url=USASPENDING_API_BASE, timeout=30.0, headers=headers) as client:
        resp = _usaspending_post_with_backoff(
            client,
            "/api/v2/bulk_download/list_monthly_files/",
            {
                "agency": info["toptier_agency_id"],
                "fiscal_year": int(fiscal_year),
                "type": award_kind,
            },
        )
        files = resp.json().get("monthly_files") or []
    return select_full_archive_url(files, fiscal_year)


def select_full_archive_url(files: list[dict[str, object]], fiscal_year: int) -> str | None:
    """Strictly select a Full archive matching fiscal_year (never FY(All) Delta files)."""
    exact_full = [
        f
        for f in files
        if f.get("fiscal_year") == int(fiscal_year)
        and "Full" in str(f.get("file_name", ""))
        and "Delta" not in str(f.get("file_name", ""))
    ]
    if not exact_full:
        return None
    exact_full.sort(key=lambda f: str(f.get("updated_date", "")))
    url = exact_full[-1].get("url")
    return str(url) if url else None


def request_api_chunk_zip_url(
    *,
    agency_code: str,
    fiscal_year: int,
    award_kind: AwardKind,
    agency_type: Literal["awarding", "funding"] = "awarding",
    start_date: str | None = None,
    end_date: str | None = None,
    poll_timeout_seconds: float = 900.0,
) -> str:
    """Request an async bulk_download ZIP via POST /api/v2/bulk_download/awards/ (used for FY2001-2007)."""
    info = TARGET_AGENCIES[agency_code]
    s_date = start_date or f"{fiscal_year - 1}-10-01"
    e_date = end_date or f"{fiscal_year}-09-30"
    award_types = (
        [
            "A",
            "B",
            "C",
            "D",
            "IDV_A",
            "IDV_B",
            "IDV_B_A",
            "IDV_B_B",
            "IDV_B_C",
            "IDV_C",
            "IDV_D",
            "IDV_E",
        ]
        if award_kind == "contracts"
        else ["02", "03", "04", "05", "06", "07", "08", "09", "10", "11"]
    )
    body = {
        "filters": {
            "prime_award_types": award_types,
            "date_type": "action_date",
            "date_range": {"start_date": s_date, "end_date": e_date},
            "agency": info["toptier_agency_id"],
        },
        "file_format": "csv",
    }
    if agency_type == "funding":
        body["filters"]["agency_type"] = "funding"

    headers = {"User-Agent": "usaid-audit/0.1 (public-record bulk ingestion)"}
    with httpx.Client(base_url=USASPENDING_API_BASE, timeout=45.0, headers=headers) as client:
        req = _usaspending_post_with_backoff(client, "/api/v2/bulk_download/awards/", body)
        meta = req.json()
        file_name = meta["file_name"]
        file_url = meta["file_url"]
        status_url = meta.get("status_url") or f"{USASPENDING_API_BASE}/api/v2/download/status?file_name={file_name}"

        deadline = time.monotonic() + poll_timeout_seconds
        while time.monotonic() < deadline:
            st = client.get(status_url)
            if st.status_code in (403, 429, 502, 503, 504):
                time.sleep(20.0)
                continue
            st.raise_for_status()
            sdata = st.json()
            status = sdata.get("status")
            if status == "finished":
                return str(sdata.get("file_url") or file_url)
            if status == "failed":
                raise RuntimeError(f"USAspending bulk_download failed: {sdata.get('message')}")
            time.sleep(12.0)
    raise TimeoutError(f"Timed out waiting for USAspending bulk_download {file_name}")


def ingest_usaspending_prime_year(
    *,
    fiscal_year: int,
    agency_codes: tuple[str, ...] = ("072", "019", "077"),
    award_kinds: tuple[AwardKind, ...] = ("contracts", "assistance"),
    dest_root: Path | None = None,
    record_db: bool = True,
    force: bool = False,
) -> list[ParquetWriteResult]:
    """Ingest one fiscal year of USAspending prime awards (FY2008+ archive ZIPs, FY2001-2007 API chunks)."""
    ensure_data_dirs()
    out_root = dest_root or (PARQUET_DIR / "usaspending_prime")
    decade = f"{(fiscal_year // 10) * 10}s"
    results: list[ParquetWriteResult] = []

    for agency_code in agency_codes:
        for award_kind in award_kinds:
            dest_path = (
                out_root
                / f"decade={decade}"
                / f"fy={fiscal_year}"
                / f"agency={agency_code}_{award_kind}.parquet"
            )
            if dest_path.exists() and not force:
                continue
            zip_url = list_agency_archive_url(agency_code, fiscal_year, award_kind)
            if not zip_url:
                if fiscal_year < 2008:
                    zip_url = request_api_chunk_zip_url(
                        agency_code=agency_code,
                        fiscal_year=fiscal_year,
                        award_kind=award_kind,
                    )
                else:
                    continue

            with stream_download_tempfile(
                zip_url,
                suffix=f"_fy{fiscal_year}_{agency_code}_{award_kind}.zip",
                timeout=300.0,
            ) as ztmp:
                res = _normalize_prime_zip_to_parquet(
                    ztmp,
                    award_kind=award_kind,
                    fiscal_year=fiscal_year,
                    dest_path=dest_path,
                )
            results.append(res)
            if record_db:
                record_ingestion_run(
                    stage="1A",
                    dataset_name="usaspending_prime",
                    partition_key=f"fy{fiscal_year}_{agency_code}_{award_kind}",
                    source_url=zip_url,
                    result=res,
                )
    return results


def request_subaward_zip_url(
    *,
    agency_code: str,
    fiscal_year: int,
    poll_timeout_seconds: float = 900.0,
) -> str:
    """Request async USAspending sub-awards bulk download ZIP for an agency and fiscal year."""
    info = TARGET_AGENCIES[agency_code]
    body = {
        "filters": {
            "sub_award_types": ["procurement", "grant"],
            "date_type": "action_date",
            "date_range": {
                "start_date": f"{fiscal_year - 1}-10-01",
                "end_date": f"{fiscal_year}-09-30",
            },
            "agency": info["toptier_agency_id"],
        },
        "file_format": "csv",
    }
    headers = {"User-Agent": "usaid-audit/0.1 (public-record bulk ingestion)"}
    with httpx.Client(base_url=USASPENDING_API_BASE, timeout=45.0, headers=headers) as client:
        req = _usaspending_post_with_backoff(client, "/api/v2/bulk_download/awards/", body)
        meta = req.json()
        file_name = meta["file_name"]
        file_url = meta["file_url"]
        status_url = meta.get("status_url") or f"{USASPENDING_API_BASE}/api/v2/download/status?file_name={file_name}"

        deadline = time.monotonic() + poll_timeout_seconds
        while time.monotonic() < deadline:
            st = client.get(status_url)
            if st.status_code in (403, 429, 502, 503, 504):
                time.sleep(20.0)
                continue
            st.raise_for_status()
            sdata = st.json()
            status = sdata.get("status")
            if status == "finished":
                return str(sdata.get("file_url") or file_url)
            if status == "failed":
                raise RuntimeError(f"USAspending subaward download failed: {sdata.get('message')}")
            time.sleep(12.0)
    raise TimeoutError(f"Timed out waiting for USAspending subaward download {file_name}")


def _normalize_subaward_zip_to_parquet(
    zip_path: Path,
    *,
    fiscal_year: int,
    dest_path: Path,
    prime_keys_parquet_glob: Path | None = None,
) -> ParquetWriteResult:
    """Extract sub-award CSVs from ZIP, normalize, filter to retained primes, and write ZSTD Parquet."""
    extract_dir = Path(tempfile.mkdtemp(prefix="usaid_audit_sub_"))
    try:
        csv_files: list[Path] = []
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if name.lower().endswith(".csv") and not name.endswith("/"):
                    out = extract_dir / Path(name).name
                    with zf.open(name) as src, out.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
                    csv_files.append(out)

        if not csv_files:
            raise RuntimeError(f"No CSV files inside subaward ZIP {zip_path}")

        with memory_duckdb() as conn:
            has_prime_filter = False
            if prime_keys_parquet_glob is not None:
                pfiles = list(prime_keys_parquet_glob.parent.rglob("*.parquet"))
                if pfiles:
                    esc_p = str(prime_keys_parquet_glob).replace("'", "''")
                    conn.execute(
                        f"CREATE TEMP VIEW _retained_primes AS "
                        f"SELECT DISTINCT generated_unique_award_id FROM read_parquet('{esc_p}', union_by_name=true)"
                    )
                    has_prime_filter = True

            select_parts: list[str] = []
            for idx, csv_file in enumerate(csv_files):
                esc = str(csv_file).replace("'", "''")
                vname = f"_raw_sub_{idx}"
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
                cols = {r[0] for r in conn.execute(f"DESCRIBE {vname}").fetchall()}

                prime_key = _first_present(cols, ("prime_award_unique_key",))
                prime_piid = _first_present(cols, ("prime_award_piid", "prime_award_fain"))
                prime_agency = _first_present(cols, ("prime_award_awarding_agency_code",))
                prime_funding = _first_present(cols, ("prime_award_funding_agency_code",))
                prime_uei = _first_present(cols, ("prime_awardee_uei",))
                prime_duns = _first_present(cols, ("prime_awardee_duns",))
                prime_name = _first_present(cols, ("prime_awardee_name",))
                sub_num = _first_present(cols, ("subaward_number",))
                sub_amt = _first_present(cols, ("subaward_amount",), "DOUBLE")
                sub_date = _first_present(cols, ("subaward_action_date",))
                sub_fy = _first_present(cols, ("subaward_action_date_fiscal_year",), "INTEGER")
                sub_type = _first_present(cols, ("subaward_type",))
                sub_uei = _first_present(cols, ("subawardee_uei",))
                sub_duns = _first_present(cols, ("subawardee_duns",))
                sub_name = _first_present(cols, ("subawardee_name",))
                sub_country = _first_present(cols, ("subawardee_country_code",))
                sub_state = _first_present(cols, ("subawardee_state_code",))
                sub_zip = _first_present(cols, ("subawardee_zip_code",))
                sub_desc = _first_present(cols, ("subaward_description",))
                prime_parent_uei = _first_present(cols, ("prime_awardee_parent_uei",))
                sub_parent_uei = _first_present(cols, ("subawardee_parent_uei",))
                sub_parent_name = _first_present(cols, ("subawardee_parent_name",))
                prime_naics = _first_present(cols, ("prime_award_naics_code",))
                prime_awd_off_code = _first_present(cols, ("prime_award_awarding_office_code",))
                prime_awd_off_name = _first_present(cols, ("prime_award_awarding_office_name",))
                prime_fnd_off_code = _first_present(cols, ("prime_award_funding_office_code",))
                prime_fnd_off_name = _first_present(cols, ("prime_award_funding_office_name",))
                sub_hco_exprs = []
                for idx_o in range(1, 6):
                    oname = _first_present(
                        cols,
                        (
                            f"subawardee_highly_compensated_officer_{idx_o}_name",
                            f"highly_compensated_officer_{idx_o}_name",
                        ),
                    )
                    oamt = _first_present(
                        cols,
                        (
                            f"subawardee_highly_compensated_officer_{idx_o}_amount",
                            f"highly_compensated_officer_{idx_o}_amount",
                        ),
                        "DOUBLE",
                    )
                    sub_hco_exprs.append(f"{oname} AS highly_compensated_officer_{idx_o}_name")
                    sub_hco_exprs.append(f"{oamt} AS highly_compensated_officer_{idx_o}_amount")
                sub_hco_sql = ",\n                        ".join(sub_hco_exprs)

                filter_sql = (
                    f"WHERE ({prime_key} IN (SELECT generated_unique_award_id FROM _retained_primes) "
                    f"OR lpad(trim(COALESCE({prime_agency}, '')), 3, '0') IN ('072', '019', '077') "
                    f"OR lpad(trim(COALESCE({prime_funding}, '')), 3, '0') IN ('072', '019', '077'))"
                    if has_prime_filter
                    else (
                        f"WHERE lpad(trim(COALESCE({prime_agency}, '')), 3, '0') IN ('072', '019', '077') "
                        f"OR lpad(trim(COALESCE({prime_funding}, '')), 3, '0') IN ('072', '019', '077')"
                    )
                )

                select_parts.append(
                    f"""
                    SELECT
                        {prime_key} AS prime_award_unique_key,
                        {prime_piid} AS prime_award_id,
                        lpad(trim(COALESCE({prime_agency}, '')), 3, '0') AS prime_awarding_agency_code,
                        lpad(trim(COALESCE({prime_funding}, '')), 3, '0') AS prime_funding_agency_code,
                        {prime_uei} AS prime_awardee_uei,
                        {prime_duns} AS prime_awardee_duns,
                        {prime_name} AS prime_awardee_name,
                        {sub_type} AS subaward_type,
                        {sub_num} AS subaward_number,
                        {sub_amt} AS subaward_amount,
                        {sub_date} AS subaward_action_date,
                        COALESCE({sub_fy}, {int(fiscal_year)}) AS fiscal_year,
                        CASE WHEN length(upper(regexp_replace(COALESCE({sub_uei}, ''), '[^A-Za-z0-9]', '', 'g'))) = 12
                             THEN upper(regexp_replace(COALESCE({sub_uei}, ''), '[^A-Za-z0-9]', '', 'g'))
                             ELSE NULL END AS subawardee_uei,
                        CASE WHEN length(regexp_replace(COALESCE({sub_duns}, ''), '[^0-9]', '', 'g')) BETWEEN 1 AND 9
                             THEN lpad(regexp_replace(COALESCE({sub_duns}, ''), '[^0-9]', '', 'g'), 9, '0')
                             ELSE NULL END AS subawardee_duns,
                        COALESCE(
                            CASE WHEN length(upper(regexp_replace(COALESCE({sub_uei}, ''), '[^A-Za-z0-9]', '', 'g'))) = 12
                                 THEN upper(regexp_replace(COALESCE({sub_uei}, ''), '[^A-Za-z0-9]', '', 'g')) ELSE NULL END,
                            CASE WHEN length(regexp_replace(COALESCE({sub_duns}, ''), '[^0-9]', '', 'g')) BETWEEN 1 AND 9
                                 THEN lpad(regexp_replace(COALESCE({sub_duns}, ''), '[^0-9]', '', 'g'), 9, '0') ELSE NULL END
                        ) AS subawardee_uei_or_duns,
                        {sub_name} AS subawardee_name,
                        trim(regexp_replace(regexp_replace(replace(upper(COALESCE({sub_name}, '')), '&', ' AND '), '[^A-Z0-9 ]', ' ', 'g'), '\\s+', ' ', 'g')) AS subawardee_name_norm,
                        upper(trim(COALESCE({sub_country}, ''))) AS subawardee_country_code,
                        upper(trim(COALESCE({sub_state}, ''))) AS subawardee_state_code,
                        substr(regexp_replace(COALESCE({sub_zip}, ''), '[^0-9]', '', 'g'), 1, 5) AS subawardee_zip5,
                        CASE WHEN length(upper(regexp_replace(COALESCE({prime_parent_uei}, ''), '[^A-Za-z0-9]', '', 'g'))) = 12
                             THEN upper(regexp_replace(COALESCE({prime_parent_uei}, ''), '[^A-Za-z0-9]', '', 'g'))
                             ELSE NULL END AS prime_awardee_parent_uei,
                        CASE WHEN length(upper(regexp_replace(COALESCE({sub_parent_uei}, ''), '[^A-Za-z0-9]', '', 'g'))) = 12
                             THEN upper(regexp_replace(COALESCE({sub_parent_uei}, ''), '[^A-Za-z0-9]', '', 'g'))
                             ELSE NULL END AS subawardee_parent_uei,
                        {sub_parent_name} AS subawardee_parent_name,
                        trim(regexp_replace(regexp_replace(replace(upper(COALESCE({sub_parent_name}, '')), '&', ' AND '), '[^A-Z0-9 ]', ' ', 'g'), '\\s+', ' ', 'g')) AS subawardee_parent_name_norm,
                        trim(COALESCE({prime_naics}, '')) AS prime_award_naics_code,
                        {prime_awd_off_code} AS awarding_office_code,
                        {prime_awd_off_name} AS awarding_office_name,
                        {prime_fnd_off_code} AS funding_office_code,
                        {prime_fnd_off_name} AS funding_office_name,
                        {sub_hco_sql},
                        {sub_desc} AS subaward_description
                    FROM {vname}
                    {filter_sql}
                    """
                )

            return write_sorted_zstd_parquet(
                conn=conn,
                select_sql=" UNION ALL ".join(select_parts),
                dest_path=dest_path,
                order_by="prime_award_unique_key, subawardee_uei_or_duns, subaward_action_date",
            )
    finally:
        shutil.rmtree(extract_dir, ignore_errors=True)


def ingest_usaspending_subawards_year(
    *,
    fiscal_year: int,
    agency_codes: tuple[str, ...] = ("072", "019", "077"),
    dest_root: Path | None = None,
    prime_root: Path | None = None,
    record_db: bool = True,
    force: bool = False,
) -> list[ParquetWriteResult]:
    """Ingest one fiscal year of USAspending sub-awards for target foreign-assistance agencies."""
    ensure_data_dirs()
    out_root = dest_root or (PARQUET_DIR / "usaspending_subawards")
    p_glob = (prime_root or (PARQUET_DIR / "usaspending_prime")) / "**" / "*.parquet"
    results: list[ParquetWriteResult] = []

    for agency_code in agency_codes:
        dest_path = out_root / f"fy={fiscal_year}" / f"agency={agency_code}_subawards.parquet"
        if dest_path.exists() and not force:
            continue
        zip_url = request_subaward_zip_url(agency_code=agency_code, fiscal_year=fiscal_year)
        with stream_download_tempfile(
            zip_url, suffix=f"_sub_fy{fiscal_year}_{agency_code}.zip", timeout=300.0
        ) as ztmp:
            res = _normalize_subaward_zip_to_parquet(
                ztmp,
                fiscal_year=fiscal_year,
                dest_path=dest_path,
                prime_keys_parquet_glob=p_glob,
            )
        results.append(res)
        if record_db:
            record_ingestion_run(
                stage="1A",
                dataset_name="usaspending_subawards",
                partition_key=f"fy{fiscal_year}_{agency_code}",
                source_url=zip_url,
                result=res,
            )
    return results
