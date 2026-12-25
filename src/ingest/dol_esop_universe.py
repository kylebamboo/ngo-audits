"""Nationwide U.S. EBSA Form 5500 ESOP Universe Baseline (2019–2025, `< 3 MB` ZSTD).

Streams DOL EBSA `Latest` FOIA ZIPs (`F_5500`, `F_SCH_H`, `F_SCH_C_PART1_ITEM2`) for 2019–2025,
retaining ALL U.S. ESOP sponsors nationwide (~6,500 active ESOPs/year) with full Schedule H
decomposition (`emplr_sec_boy_amt`, `emplr_sec_eoy_amt`, `net_income_amt`, `tot_distrib_bnft_amt`,
`tot_transfers_to_amt`, `tot_transfers_from_amt`, `acquis_indbt_eoy_amt`) plus Schedule C fees,
per-year `(asset_decile, participant_decile)` strata, and `is_foreign_aid_contractor` flags.
Solves the small-N denominator ceiling (`N = 44 -> N ~ 6,500`) for `d09c_esop_peer_stress`.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow as pa

from common.config import PARQUET_DIR, normalize_name, normalize_zip5
from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet
from ingest.dol_form5500 import (
    _HEADERS,
    DOL_FOIA_BASE,
    _clean_ein,
    _is_esop_plan,
    _to_bool_ind,
    _to_float,
    _to_int,
)

ESOP_UNIVERSE_SCHEMA = pa.schema(
    [
        pa.field("spons_dfe_ein", pa.string(), nullable=False),
        pa.field("spons_dfe_pn", pa.string(), nullable=False),
        pa.field("plan_year", pa.int32(), nullable=False),
        pa.field("ack_id", pa.string(), nullable=False),
        pa.field("sponsor_name_norm", pa.string(), nullable=True),
        pa.field("sponsor_state", pa.string(), nullable=True),
        pa.field("sponsor_zip5", pa.string(), nullable=True),
        pa.field("plan_name", pa.string(), nullable=True),
        pa.field("is_leveraged_esop", pa.bool_(), nullable=False),
        pa.field("tot_active_partcp_cnt", pa.int64(), nullable=True),
        pa.field("rtd_sep_partcp_fut_cnt", pa.int64(), nullable=True),
        pa.field("emplr_sec_boy_amt", pa.float64(), nullable=True),
        pa.field("emplr_sec_eoy_amt", pa.float64(), nullable=True),
        pa.field("acquis_indbt_eoy_amt", pa.float64(), nullable=True),
        pa.field("tot_assets_eoy_amt", pa.float64(), nullable=True),
        pa.field("net_income_amt", pa.float64(), nullable=True),
        pa.field("tot_distrib_bnft_amt", pa.float64(), nullable=True),
        pa.field("tot_transfers_to_amt", pa.float64(), nullable=True),
        pa.field("tot_transfers_from_amt", pa.float64(), nullable=True),
        pa.field("has_compliance_flag", pa.bool_(), nullable=False),
        pa.field("schedule_c_direct_fees_usd", pa.float64(), nullable=True),
        pa.field("asset_decile", pa.int32(), nullable=False),
        pa.field("participant_decile", pa.int32(), nullable=False),
        pa.field("is_foreign_aid_contractor", pa.bool_(), nullable=False),
        pa.field("fa_anchor_label", pa.string(), nullable=True),
    ]
)


def _process_esop_year(year: int) -> list[dict[str, Any]]:
    """Stream one plan year of EBSA F_5500 + F_SCH_H + F_SCH_C_PART1_ITEM2 keeping all ESOP plans."""
    f5500_url = f"{DOL_FOIA_BASE}/{year}/Latest/F_5500_{year}_Latest.zip"
    sch_h_url = f"{DOL_FOIA_BASE}/{year}/Latest/F_SCH_H_{year}_Latest.zip"
    sch_c2_url = f"{DOL_FOIA_BASE}/{year}/Latest/F_SCH_C_PART1_ITEM2_{year}_Latest.zip"

    # First stream Schedule H to identify EVERY filing with EMPLR_SEC_EOY_AMT > 0 or BOY > 0
    sch_h_map: dict[str, dict[str, Any]] = {}
    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=120.0) as client:
        rh = client.get(sch_h_url)
        if rh.status_code != 200:
            return []
        with zipfile.ZipFile(io.BytesIO(rh.content)) as zf:
            cname = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
            with zf.open(cname) as fh:
                for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline="")):
                    ack_id = (row.get("ACK_ID") or "").strip()
                    if not ack_id:
                        continue
                    s_boy = _to_float(row.get("EMPLR_SEC_BOY_AMT"))
                    s_eoy = _to_float(row.get("EMPLR_SEC_EOY_AMT"))
                    if (s_boy is not None and s_boy > 0) or (s_eoy is not None and s_eoy > 0):
                        sch_h_map[ack_id] = {
                            "emplr_sec_boy_amt": s_boy,
                            "emplr_sec_eoy_amt": s_eoy,
                            "acquis_indbt_eoy_amt": _to_float(row.get("ACQUIS_INDBT_EOY_AMT")),
                            "tot_assets_eoy_amt": _to_float(row.get("TOT_ASSETS_EOY_AMT")),
                            "net_income_amt": _to_float(row.get("NET_INCOME_AMT")),
                            "tot_distrib_bnft_amt": _to_float(row.get("TOT_DISTRIB_BNFT_AMT")),
                            "tot_transfers_to_amt": _to_float(row.get("TOT_TRANSFERS_TO_AMT")),
                            "tot_transfers_from_amt": _to_float(row.get("TOT_TRANSFERS_FROM_AMT")),
                            "has_compliance_flag": (
                                _to_bool_ind(row.get("LOANS_IN_DEFAULT_IND"))
                                or _to_bool_ind(row.get("PARTY_IN_INT_NOT_RPTD_IND"))
                                or _to_bool_ind(row.get("LOSS_DISCV_DUR_YEAR_IND"))
                            ),
                        }

        # Stream F_5500 and keep any ESOP plan (by pension code 2O/2P, plan name, OR Schedule H employer stock)
        rf = client.get(f5500_url)
        if rf.status_code != 200:
            return []
        by_ack: dict[str, dict[str, Any]] = {}
        with zipfile.ZipFile(io.BytesIO(rf.content)) as zf:
            cname = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
            with zf.open(cname) as fh:
                for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline="")):
                    ack_id = (row.get("ACK_ID") or "").strip()
                    if not ack_id:
                        continue
                    tp = (row.get("TYPE_PENSION_BNFT_CODE") or "").strip().upper()
                    pname = (row.get("PLAN_NAME") or "").strip()
                    h_rec = sch_h_map.get(ack_id)
                    if h_rec is None and not _is_esop_plan(tp, pname, None):
                        continue
                    ein = _clean_ein(row.get("SPONS_DFE_EIN"))
                    if not ein:
                        continue
                    pn = (row.get("SPONS_DFE_PN") or "001").strip().zfill(3)
                    sname = (row.get("SPONSOR_DFE_NAME") or "").strip()
                    by_ack[ack_id] = {
                        "spons_dfe_ein": ein,
                        "spons_dfe_pn": pn,
                        "plan_year": int(year),
                        "ack_id": ack_id,
                        "sponsor_name_norm": normalize_name(sname) if sname else None,
                        "sponsor_state": (row.get("SPONS_DFE_MAIL_US_STATE") or row.get("SPONS_DFE_LOC_US_STATE") or "").strip()[:2] or None,
                        "sponsor_zip5": normalize_zip5(row.get("SPONS_DFE_MAIL_US_ZIP") or row.get("SPONS_DFE_LOC_US_ZIP")),
                        "plan_name": pname or None,
                        "is_leveraged_esop": ("2P" in tp) or bool(h_rec and (h_rec.get("acquis_indbt_eoy_amt") or 0.0) > 0),
                        "tot_active_partcp_cnt": _to_int(row.get("TOT_ACTIVE_PARTCP_CNT")),
                        "rtd_sep_partcp_fut_cnt": _to_int(row.get("RTD_SEP_PARTCP_FUT_CNT")),
                        "emplr_sec_boy_amt": h_rec["emplr_sec_boy_amt"] if h_rec else None,
                        "emplr_sec_eoy_amt": h_rec["emplr_sec_eoy_amt"] if h_rec else None,
                        "acquis_indbt_eoy_amt": h_rec["acquis_indbt_eoy_amt"] if h_rec else None,
                        "tot_assets_eoy_amt": h_rec["tot_assets_eoy_amt"] if h_rec else None,
                        "net_income_amt": h_rec["net_income_amt"] if h_rec else None,
                        "tot_distrib_bnft_amt": h_rec["tot_distrib_bnft_amt"] if h_rec else None,
                        "tot_transfers_to_amt": h_rec["tot_transfers_to_amt"] if h_rec else None,
                        "tot_transfers_from_amt": h_rec["tot_transfers_from_amt"] if h_rec else None,
                        "has_compliance_flag": bool(h_rec["has_compliance_flag"]) if h_rec else False,
                        "schedule_c_direct_fees_usd": 0.0,
                    }

        # Stream Schedule C Part 1 Item 2 direct fees for matched ESOP ack_ids
        rc = client.get(sch_c2_url)
        if rc.status_code == 200 and by_ack:
            with zipfile.ZipFile(io.BytesIO(rc.content)) as zf:
                cname = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
                with zf.open(cname) as fh:
                    for row in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline="")):
                        ack_id = (row.get("ACK_ID") or "").strip()
                        rec = by_ack.get(ack_id)
                        if rec is None:
                            continue
                        fee = _to_float(row.get("PROVIDER_OTHER_DIRECT_COMP_AMT"))
                        if fee is not None and fee > 0:
                            rec["schedule_c_direct_fees_usd"] = round(float(rec["schedule_c_direct_fees_usd"]) + fee, 2)

    return list(by_ack.values())


def ingest_all_us_esop_baseline(
    *,
    years: tuple[int, ...] = tuple(range(2019, 2026)),
    parquet_root: Path = PARQUET_DIR,
    out_dir: Path | None = None,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Build compact nationwide U.S. ESOP baseline (`ebsa_all_us_esops_annual.parquet`, <3 MB ZSTD)."""
    dest = out_dir or (parquet_root / "dol_form5500")
    dest.mkdir(parents=True, exist_ok=True)

    # Identify known foreign-assistance ESOP sponsor EINs from our scoped forprofit_erisa_annual table
    fa_ein_to_anchor: dict[str, str] = {}
    fp_p = dest / "forprofit_erisa_annual.parquet"
    if fp_p.exists():
        with memory_duckdb() as conn:
            for ein, anc in conn.execute(
                f"SELECT DISTINCT spons_dfe_ein, COALESCE(match_anchor, 'FA_PRIME') FROM read_parquet('{str(fp_p).replace(chr(39), chr(39)*2)}') WHERE has_esop_plan = TRUE"
            ).fetchall():
                fa_ein_to_anchor[str(ein)] = str(anc)

    raw_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_process_esop_year, yr): yr for yr in years}
        for fut in as_completed(futs):
            raw_rows.extend(fut.result())

    # Deduplicate amended filings per (ein, pn, plan_year) to latest ack_id
    dedup: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in raw_rows:
        key = (row["spons_dfe_ein"], row["spons_dfe_pn"], int(row["plan_year"]))
        prev = dedup.get(key)
        if prev is None or str(row["ack_id"]) > str(prev["ack_id"]):
            dedup[key] = row

    rows = list(dedup.values())

    # Assign per-year (asset_decile, participant_decile) strata (1..10) across all U.S. ESOPs
    by_yr: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_yr.setdefault(int(r["plan_year"]), []).append(r)

    for _yr, yr_rows in by_yr.items():
        assets = np.array([float(r["tot_assets_eoy_amt"] or r["emplr_sec_eoy_amt"] or 0.0) for r in yr_rows])
        parts = np.array([float(r["tot_active_partcp_cnt"] or 0.0) for r in yr_rows])
        a_edges = np.quantile(assets, np.linspace(0.1, 0.9, 9)) if len(yr_rows) >= 10 else np.array([])
        p_edges = np.quantile(parts, np.linspace(0.1, 0.9, 9)) if len(yr_rows) >= 10 else np.array([])
        for r, a_val, p_val in zip(yr_rows, assets, parts, strict=True):
            r["asset_decile"] = int(np.searchsorted(a_edges, a_val) + 1) if len(a_edges) else 1
            r["participant_decile"] = int(np.searchsorted(p_edges, p_val) + 1) if len(p_edges) else 1
            anc = fa_ein_to_anchor.get(r["spons_dfe_ein"])
            r["is_foreign_aid_contractor"] = anc is not None
            r["fa_anchor_label"] = anc

    out_p = dest / "ebsa_all_us_esops_annual.parquet"
    res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(rows, schema=ESOP_UNIVERSE_SCHEMA),
        dest_path=out_p,
        order_by="spons_dfe_ein, plan_year, spons_dfe_pn",
    )

    return {
        "years": list(years),
        "total_plan_year_rows": res.row_count,
        "unique_us_esop_sponsors": len({r["spons_dfe_ein"] for r in rows}),
        "foreign_aid_esop_sponsors_matched": len({r["spons_dfe_ein"] for r in rows if r["is_foreign_aid_contractor"]}),
        "mb_on_disk": round(res.bytes_on_disk / (1024 * 1024), 3),
        "output_path": str(out_p),
    }


if __name__ == "__main__":
    print(json.dumps(ingest_all_us_esop_baseline(), indent=2))
