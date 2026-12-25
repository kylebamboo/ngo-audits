"""Targeted TY2016-2019 Part X FASB ASU 2016-14 (ASC 958) Early-Adopter XML Scanner.

Detects exact per-EIN adoption year by scanning Form 990 Part X balance-sheet XML tags:
- Post-ASU 2016-14 two-class tags: BOTH the literal IRS MeF XSD typo `NoDonorRstrNetAssestsEOYAmt`
  / `DonorRstrNetAssestsEOYAmt` (`Assests`) AND corrected `NoDonorRstrNetAssetsEOYAmt` /
  `DonorRstrNetAssetsEOYAmt` (`Assets`) / `NetAssetsWithoutDonorRestrictionsGrp`.
- Pre-ASU 2016-14 three-class tags: `UnrestrictedNetAssetsEOYAmt`, `TemporarilyRestrictedNetAssetsEOYAmt`,
  `UnrestrictedNetAssetsGrp`.
"""

from __future__ import annotations

import csv
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa

from common.config import PARQUET_DIR
from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet
from ingest.irs990 import discover_teos_zip_urls
from runbook.domestic_cohort import _HttpRangeFile

_HEADERS = {
    "User-Agent": "NgoAuditsResearch/1.3a (https://github.com/kylebamboo/ngo-audits; public-records)",
    "Accept": "application/xml, text/csv, */*;q=0.8",
}

# Match BOTH IRS MeF XSD typo `Assests`, corrected `Assets`, and 2018+ `NoDonorRestrictionNetAssetsGrp`!
_PART_X_TWO_CLASS_RE = re.compile(
    rb"<(?:[A-Za-z0-9_]+:)?("
    rb"NoDonorRestrictionNetAssetsGrp|DonorRestrictionNetAssetsGrp|"
    rb"NoDonorRstrNetAssestsEOYAmt|NoDonorRstrNetAssetsEOYAmt|"
    rb"NoDonorRstrNetAssestsBOYAmt|NoDonorRstrNetAssetsBOYAmt|"
    rb"DonorRstrNetAssestsEOYAmt|DonorRstrNetAssetsEOYAmt|"
    rb"NoDonorRstrNetAssestsGrp|DonorRstrNetAssestsGrp|"
    rb"NetAssetsWithoutDonorRestrictionsGrp|NetAssetsWithDonorRestrictionsGrp"
    rb")\b"
)
_PART_X_THREE_CLASS_RE = re.compile(
    rb"<(?:[A-Za-z0-9_]+:)?("
    rb"UnrestrictedNetAssetsGrp|TemporarilyRstrNetAssetsGrp|PermanentlyRstrNetAssetsGrp|"
    rb"UnrestrictedNetAssetsEOYAmt|TemporarilyRestrictedNetAssetsEOYAmt|"
    rb"TemporarilyRestrictedNetAssetsGrp|PermanentlyRestrictedNetAssetsGrp|"
    rb"UnrestrictedNetAssets"
    rb")\b"
)

ASU_OVERRIDE_SCHEMA = pa.schema(
    [
        pa.field("ein", pa.string(), nullable=False),
        pa.field("first_two_class_tax_year", pa.int32(), nullable=False),
        pa.field("last_three_class_tax_year", pa.int32(), nullable=True),
        pa.field("is_early_adopter", pa.bool_(), nullable=False),
        pa.field("matched_tag_sample", pa.string(), nullable=True),
        pa.field("adoption_source", pa.string(), nullable=False),
    ]
)


def classify_part_x_xml_bytes(raw_xml: bytes) -> tuple[bool | None, str | None]:
    """Return (True, tag) if two-class ASC 958 Part X tags appear, (False, tag) if legacy 3-class, else (None, None)."""
    m2 = _PART_X_TWO_CLASS_RE.search(raw_xml)
    if m2:
        return True, m2.group(1).decode("ascii", errors="ignore")
    m3 = _PART_X_THREE_CLASS_RE.search(raw_xml)
    if m3:
        return False, m3.group(1).decode("ascii", errors="ignore")
    return None, None


def scan_part_x_asu_early_adopters(
    target_eins: list[str] | None = None,
    *,
    parquet_root: Path = PARQUET_DIR,
    out_dir: Path | None = None,
    irs_index_years: tuple[int, ...] = (2019, 2020),
    max_eins: int = 260,
) -> dict[str, Any]:
    """Scan TY2016-2019 Form 990 XMLs for eligible d01 EINs via IRS TEOS HTTP Range ZIP reads."""
    norm_dir = out_dir or (parquet_root / "normalized")
    norm_dir.mkdir(parents=True, exist_ok=True)

    # Default to the eligible d01 US_501C3 cohort (>=$10M career FA)
    if target_eins is None:
        esc_norm = str(norm_dir).replace("'", "''")
        with memory_duckdb() as conn:
            rows = conn.execute(
                f"""
                SELECT cw.ein, SUM(CAST(a.net_obligated_const_2026 AS DOUBLE)) AS tot
                FROM (
                    SELECT recipient_uei, awarding_agency_code, net_obligated_const_2026 FROM read_parquet('{esc_norm}/awards_standalone.parquet')
                    UNION ALL
                    SELECT recipient_uei, awarding_agency_code, net_obligated_const_2026 FROM read_parquet('{esc_norm}/awards_child_orders.parquet')
                ) a
                JOIN read_parquet('{esc_norm}/entity_crosswalk.parquet') cw ON a.recipient_uei = cw.uei
                WHERE a.awarding_agency_code IN ('072', '019', '077') AND cw.entity_class = 'US_501C3' AND cw.ein IS NOT NULL
                GROUP BY cw.ein
                HAVING SUM(CAST(a.net_obligated_const_2026 AS DOUBLE)) >= 10000000.0
                ORDER BY tot DESC
                LIMIT ?
                """,
                [max_eins],
            ).fetchall()
            target_eins = [str(r[0]) for r in rows]

    ein_set = {e.strip().zfill(9) for e in target_eins if e.strip()}
    by_zip: dict[tuple[int, str], list[tuple[str, int, str]]] = defaultdict(list)
    by_year_oids: dict[int, dict[str, tuple[str, int]]] = defaultdict(dict)

    with httpx.Client(headers=_HEADERS, follow_redirects=True, timeout=45.0) as client:
        for idx_yr in irs_index_years:
            idx_url = f"https://apps.irs.gov/pub/epostcard/990/xml/{idx_yr}/index_{idx_yr}.csv"
            try:
                with client.stream("GET", idx_url) as resp:
                    if resp.status_code != 200:
                        continue
                    for row in csv.DictReader(resp.iter_lines()):
                        ein_raw = (row.get("EIN") or "").strip().zfill(9)
                        if ein_raw not in ein_set:
                            continue
                        rtype = (row.get("RETURN_TYPE") or "").strip().upper()
                        if rtype not in ("990", "990EO"):
                            continue
                        tp = (row.get("TAX_PERIOD") or "").strip()
                        if len(tp) < 4 or not tp[:4].isdigit():
                            continue
                        ty = int(tp[:4])
                        if not (2016 <= ty <= 2019):
                            continue
                        oid = (row.get("OBJECT_ID") or "").strip()
                        batch_id = (row.get("XML_BATCH_ID") or "").strip()
                        if oid and batch_id:
                            by_zip[(idx_yr, batch_id)].append((ein_raw, ty, oid))
                        elif oid:
                            by_year_oids[idx_yr][f"{oid}_public.xml"] = (ein_raw, ty)
            except Exception:
                continue

        # Range-extract ONLY the exact matched XMLs (zero full-ZIP download!)
        ein_observations: dict[str, list[tuple[int, bool, str]]] = defaultdict(list)
        xmls_scanned = 0
        for (idx_yr, batch_id), members in sorted(by_zip.items()):
            zurl = f"https://apps.irs.gov/pub/epostcard/990/xml/{idx_yr}/{batch_id}.zip"
            try:
                rf = _HttpRangeFile(client, zurl)
                with zipfile.ZipFile(rf) as zf:
                    names = set(zf.namelist())
                    for ein_val, ty, oid in members:
                        mname = f"{oid}_public.xml"
                        if mname not in names:
                            continue
                        raw = zf.read(mname)
                        is_two, tag = classify_part_x_xml_bytes(raw)
                        if is_two is not None:
                            ein_observations[ein_val].append((ty, is_two, tag or ""))
                            xmls_scanned += 1
            except Exception:
                continue

        # 2019-2020 IRS TEOS indices omit XML_BATCH_ID: scan ZIP central directories via Range reads!
        for idx_yr, wanted_map in sorted(by_year_oids.items()):
            if not wanted_map:
                continue
            remaining = dict(wanted_map)
            for zurl in discover_teos_zip_urls(idx_yr):
                if not remaining:
                    break
                try:
                    rf = _HttpRangeFile(client, zurl)
                    with zipfile.ZipFile(rf) as zf:
                        for name in zf.namelist():
                            base = Path(name).name
                            hit = remaining.pop(base, None)
                            if hit is None:
                                continue
                            ein_val, ty = hit
                            raw = zf.read(name)
                            is_two, tag = classify_part_x_xml_bytes(raw)
                            if is_two is not None:
                                ein_observations[ein_val].append((ty, is_two, tag or ""))
                                xmls_scanned += 1
                except Exception:
                    continue

    override_rows: list[dict[str, Any]] = []
    early_adopters = 0
    for ein_val, obs in sorted(ein_observations.items()):
        two_yrs = sorted({ty for ty, flag, _ in obs if flag})
        three_yrs = sorted({ty for ty, flag, _ in obs if not flag})
        if not two_yrs:
            continue
        first_two = two_yrs[0]
        last_three = three_yrs[-1] if three_yrs else None
        is_early = first_two <= 2017
        if is_early:
            early_adopters += 1
        tag_sample = next((tag for ty, flag, tag in obs if flag and ty == first_two), "")
        override_rows.append(
            {
                "ein": ein_val,
                "first_two_class_tax_year": first_two,
                "last_three_class_tax_year": last_three,
                "is_early_adopter": is_early,
                "matched_tag_sample": tag_sample,
                "adoption_source": "PART_X_XML_TAG_SCAN",
            }
        )

    out_p = norm_dir / "asu_2016_14_adoption_overrides.parquet"
    if override_rows:
        write_arrow_sorted_zstd_parquet(
            pa.Table.from_pylist(override_rows, schema=ASU_OVERRIDE_SCHEMA),
            dest_path=out_p,
            order_by="ein",
        )
    else:
        write_arrow_sorted_zstd_parquet(
            pa.Table.from_pylist([], schema=ASU_OVERRIDE_SCHEMA),
            dest_path=out_p,
            order_by="ein",
        )

    return {
        "target_eins": len(ein_set),
        "xmls_scanned": xmls_scanned,
        "eins_with_part_x_override": len(override_rows),
        "early_adopters_ty2016_2017": early_adopters,
        "output_path": "data/parquet/normalized/asu_2016_14_adoption_overrides.parquet",
    }


if __name__ == "__main__":
    print(json.dumps(scan_part_x_asu_early_adopters(), indent=2))
