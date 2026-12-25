"""Phase 6 / v1.7b: Curated IATI Bulk XML + UN-OCHA FTS Multilateral/PIO Ingester.

Streams keyless, zero-CAPTCHA cached IATI v2.03 XML archives from
`https://bulk-data.iatistandard.org/` and UN-OCHA FTS pass-through flows from
`https://api.hpc.tools/v1/public/fts/flow`, partitioning outputs by license:

- Public HF-safe licenses (`cc-zero`, `other-pd`, `odc-pddl`, `cc-by`, `odc-by`)
  -> `data/parquet/iati/`
- Local-only fenced licenses (`other-at`, `cc-by-nc`, `other`, `none`, `notspecified`, ...)
  -> `data/parquet/iati_local/` (strictly excluded from Hugging Face export!)
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
from lxml import etree

from common.config import PARQUET_DIR
from common.parquet_io import write_arrow_sorted_zstd_parquet

IATI_DATASETS_URL = "https://bulk-data.iatistandard.org/datasets-minimal"
IATI_ORGS_URL = "https://bulk-data.iatistandard.org/reporting-orgs"
IATI_GLOBAL_ZIP_URL = "https://bulk-data.iatistandard.org/iati-data.zip"
OCHA_FTS_FLOW_URL = "https://api.hpc.tools/v1/public/fts/flow"

PUBLIC_HF_LICENSES: frozenset[str] = frozenset({"cc-zero", "other-pd", "odc-pddl", "cc-by", "odc-by"})

# Curated 35-publisher multilateral / U.S. foreign-aid / major foreign INGO pack (~215-375 MB ZSTD)
CURATED_IATI_PUBLISHERS: tuple[str, ...] = (
    # U.S. Bilateral Foreign Aid Donors (CC0 / US PD)
    "usaid",
    "state",
    "millenniumchallenge",
    # Major UN & Multilateral PIOs (CC-BY / ODC-BY / PDDL)
    "wfp",
    "unicef",
    "theglobalfund",
    "gavi",
    "undp",
    "unhcr",
    "who",
    "iom",
    "fao",
    "unops",
    "unrwa",
    "unaids",
    "icrc",
    "cgiar",
    "ilo",
    "unesco",
    "unocha",
    "unocha-cbpf",
    # Local-only fenced PIOs (`other-at` -> data/parquet/iati_local/)
    "worldbank",
    "wbtf",
    "unfpa",
    # Top Foreign INGOs implementing U.S. & multilateral aid
    "drc",
    "goal",
    "concern_worldwide",
    "acted",
    "halo",
    "nrc",
    "solidarites-international",
    "oxfamgb",
    "msf-hol",
    "mercycorps_europe",
    "actionaid_uk",
)

# Canonical IATI org-ID alias normalizer (merges bare numeric & legacy DAC codes)
IATI_ORG_ALIAS_MAP: dict[str, str] = {
    "US-1": "US-GOV-1",
    "US-GOV-1": "US-GOV-1",
    "US-GOV-11": "US-GOV-11",
    "US-GOV-18": "US-GOV-18",
    "41140": "XM-DAC-41140",
    "XM-DAC-41140": "XM-DAC-41140",
    "41122": "XM-DAC-41122",
    "XM-DAC-41122": "XM-DAC-41122",
    "47045": "XM-DAC-47045",
    "XM-DAC-47045": "XM-DAC-47045",
    "47122": "XM-DAC-47122",
    "XM-DAC-47122": "XM-DAC-47122",
    "41114": "XM-DAC-41114",
    "XM-DAC-41114": "XM-DAC-41114",
    "41121": "XM-DAC-41121",
    "XM-DAC-41121": "XM-DAC-41121",
    "928": "XM-DAC-928",
    "XM-DAC-928": "XM-DAC-928",
    "XM-DAC-41307": "XM-DAC-928",
    "47066": "XM-DAC-47066",
    "XM-DAC-47066": "XM-DAC-47066",
    "41301": "XM-DAC-41301",
    "XM-DAC-41301": "XM-DAC-41301",
    "41AAA": "XM-DAC-41128",
    "XM-DAC-41AAA": "XM-DAC-41128",
    "XM-DAC-41128": "XM-DAC-41128",
    "41130": "XM-DAC-41130",
    "XM-DAC-41130": "XM-DAC-41130",
    "41110": "XM-DAC-41110",
    "XM-DAC-41110": "XM-DAC-41110",
    "21016": "XM-DAC-21016",
    "XM-DAC-21016": "XM-DAC-21016",
    "47015": "XM-DAC-47015",
    "XM-DAC-47015": "XM-DAC-47015",
    "41302": "XM-DAC-41302",
    "XM-DAC-41302": "XM-DAC-41302",
    "41304": "XM-DAC-41304",
    "XM-DAC-41304": "XM-DAC-41304",
    "41127": "XM-DAC-41127",
    "XM-DAC-41127": "XM-DAC-41127",
    "XM-OCHA-CBPF": "XM-OCHA-CBPF",
    "44000": "XM-DAC-44000",
    "XM-DAC-44000": "XM-DAC-44000",
    "XI-IATI-WBTF": "XI-IATI-WBTF",
    "41119": "XM-DAC-41119",
    "XM-DAC-41119": "XM-DAC-41119",
}

KNOWN_PIO_CANON_REFS: frozenset[str] = frozenset(
    {
        "XM-DAC-41140",
        "XM-DAC-41122",
        "XM-DAC-47045",
        "XM-DAC-47122",
        "XM-DAC-41114",
        "XM-DAC-41121",
        "XM-DAC-928",
        "XM-DAC-47066",
        "XM-DAC-41301",
        "XM-DAC-41128",
        "XM-DAC-41130",
        "XM-DAC-41110",
        "XM-DAC-21016",
        "XM-DAC-47015",
        "XM-DAC-41302",
        "XM-DAC-41304",
        "XM-DAC-41127",
        "XM-OCHA-CBPF",
        "XM-DAC-44000",
        "XI-IATI-WBTF",
        "XM-DAC-41119",
    }
)

_US_GOV_PREFIX_RE = re.compile(r"^US-GOV-\d+-", re.IGNORECASE)
_ALNUM_RE = re.compile(r"[^A-Z0-9]+")

IATI_ACTIVITIES_SCHEMA = pa.schema(
    [
        pa.field("iati_identifier", pa.string(), nullable=False),
        pa.field("publisher_slug", pa.string(), nullable=False),
        pa.field("reporting_org_ref", pa.string(), nullable=True),
        pa.field("reporting_org_canon_ref", pa.string(), nullable=True),
        pa.field("reporting_org_name", pa.string(), nullable=True),
        pa.field("source_license", pa.string(), nullable=False),
        pa.field("norm_award_code", pa.string(), nullable=True),
        pa.field("default_currency", pa.string(), nullable=True),
        pa.field("activity_status_code", pa.string(), nullable=True),
        pa.field("title", pa.string(), nullable=True),
        pa.field("start_date", pa.string(), nullable=True),
        pa.field("end_date", pa.string(), nullable=True),
        pa.field("recipient_countries_csv", pa.string(), nullable=True),
        pa.field("total_budget_amount", pa.float64(), nullable=False),
        pa.field("has_results_indicators", pa.bool_(), nullable=False),
    ]
)

IATI_PARTICIPATING_ORGS_SCHEMA = pa.schema(
    [
        pa.field("iati_identifier", pa.string(), nullable=False),
        pa.field("publisher_slug", pa.string(), nullable=False),
        pa.field("reporting_org_canon_ref", pa.string(), nullable=True),
        pa.field("role_code", pa.string(), nullable=True),
        pa.field("org_ref", pa.string(), nullable=True),
        pa.field("org_canon_ref", pa.string(), nullable=True),
        pa.field("org_type_code", pa.string(), nullable=True),
        pa.field("org_name", pa.string(), nullable=True),
        pa.field("crs_channel_code", pa.string(), nullable=True),
        pa.field("source_license", pa.string(), nullable=False),
    ]
)

IATI_TRANSACTIONS_SCHEMA = pa.schema(
    [
        pa.field("iati_identifier", pa.string(), nullable=False),
        pa.field("publisher_slug", pa.string(), nullable=False),
        pa.field("reporting_org_canon_ref", pa.string(), nullable=True),
        pa.field("txn_type_code", pa.string(), nullable=False),
        pa.field("txn_date", pa.string(), nullable=True),
        pa.field("txn_year", pa.int32(), nullable=True),
        pa.field("value_amount", pa.float64(), nullable=False),
        pa.field("currency", pa.string(), nullable=True),
        pa.field("provider_org_ref", pa.string(), nullable=True),
        pa.field("provider_org_canon_ref", pa.string(), nullable=True),
        pa.field("provider_org_name", pa.string(), nullable=True),
        pa.field("provider_activity_id", pa.string(), nullable=True),
        pa.field("receiver_org_ref", pa.string(), nullable=True),
        pa.field("receiver_org_canon_ref", pa.string(), nullable=True),
        pa.field("receiver_org_name", pa.string(), nullable=True),
        pa.field("receiver_activity_id", pa.string(), nullable=True),
        pa.field("receiver_org_type_code", pa.string(), nullable=True),
        pa.field("humanitarian", pa.bool_(), nullable=False),
        pa.field("source_license", pa.string(), nullable=False),
    ]
)

OCHA_FTS_SCHEMA = pa.schema(
    [
        pa.field("flow_id", pa.int64(), nullable=False),
        pa.field("year", pa.int32(), nullable=False),
        pa.field("flow_type", pa.string(), nullable=True),
        pa.field("status", pa.string(), nullable=True),
        pa.field("boundary", pa.string(), nullable=True),
        pa.field("method", pa.string(), nullable=True),
        pa.field("amount_usd", pa.float64(), nullable=False),
        pa.field("full_parked_amount_usd", pa.float64(), nullable=False),
        pa.field("child_flow_count", pa.int32(), nullable=False),
        pa.field("child_flow_sum_usd", pa.float64(), nullable=False),
        pa.field("residual_parked_usd", pa.float64(), nullable=False),
        pa.field("child_flow_ids_json", pa.string(), nullable=False),
        pa.field("source_org_names", pa.string(), nullable=True),
        pa.field("dest_org_names", pa.string(), nullable=True),
        pa.field("source_org_types", pa.string(), nullable=True),
        pa.field("dest_org_types", pa.string(), nullable=True),
        pa.field("dest_country_iso3", pa.string(), nullable=True),
        pa.field("earmarking_type", pa.string(), nullable=True),
        pa.field("date_iso", pa.string(), nullable=True),
    ]
)


def canonicalize_iati_org_ref(raw_ref: str | None) -> str | None:
    if not raw_ref:
        return None
    cleaned = raw_ref.strip().upper()
    if not cleaned:
        return None
    if cleaned in IATI_ORG_ALIAS_MAP:
        return IATI_ORG_ALIAS_MAP[cleaned]
    if cleaned.startswith("XM-DAC-"):
        bare = cleaned[len("XM-DAC-") :]
        if bare in IATI_ORG_ALIAS_MAP:
            return IATI_ORG_ALIAS_MAP[bare]
    return cleaned


def is_public_hf_license(license_id: str | None) -> bool:
    return (license_id or "").strip().lower() in PUBLIC_HF_LICENSES


def _local_tag(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _text(el: Any) -> str | None:
    if el is None:
        return None
    txt = "".join(el.itertext()).strip()
    return txt or None


def _narrative_text(parent: Any) -> str | None:
    if parent is None:
        return None
    for ch in parent:
        if _local_tag(ch.tag) == "narrative":
            t = _text(ch)
            if t:
                return t
    return _text(parent)


def _safe_float(val: str | None) -> float:
    if not val:
        return 0.0
    try:
        return float(val.strip().replace(",", ""))
    except ValueError:
        return 0.0


def _extract_year(iso_date: str | None) -> int | None:
    if not iso_date or len(iso_date) < 4:
        return None
    try:
        yr = int(iso_date[:4])
        return yr if 1946 <= yr <= 2035 else None
    except ValueError:
        return None


def _norm_award_code(iati_id: str, other_ids: list[str]) -> str | None:
    if _US_GOV_PREFIX_RE.match(iati_id):
        stripped = _US_GOV_PREFIX_RE.sub("", iati_id).strip().upper()
        code = _ALNUM_RE.sub("", stripped)
        if len(code) >= 6:
            return code
    for oid in other_ids:
        code = _ALNUM_RE.sub("", oid.strip().upper())
        if len(code) >= 6:
            return code
    return None


def parse_iati_xml_bytes(
    xml_bytes: bytes,
    *,
    publisher_slug: str,
    source_license: str,
    fallback_reporting_org_ref: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream-parse one IATI XML document (namespace-safe, recover=True) into activities, orgs, and transactions."""
    activities: list[dict[str, Any]] = []
    part_orgs: list[dict[str, Any]] = []
    txns: list[dict[str, Any]] = []

    if not xml_bytes or b"<" not in xml_bytes[:4096]:
        return activities, part_orgs, txns

    lic = (source_license or "notspecified").strip().lower()
    ctx = etree.iterparse(io.BytesIO(xml_bytes), events=("end",), recover=True, huge_tree=True)

    for _ev, elem in ctx:
        if _local_tag(elem.tag) != "iati-activity":
            continue

        default_ccy = (elem.attrib.get("default-currency") or "USD").strip().upper()
        iati_id: str | None = None
        rep_ref: str | None = fallback_reporting_org_ref
        rep_name: str | None = None
        act_status: str | None = None
        title: str | None = None
        start_date: str | None = None
        end_date: str | None = None
        countries: set[str] = set()
        other_ids: list[str] = []
        budget_sum = 0.0
        has_results = False
        local_orgs: list[dict[str, Any]] = []
        local_txns: list[dict[str, Any]] = []

        for ch in elem:
            tag = _local_tag(ch.tag)
            if tag == "iati-identifier":
                iati_id = _text(ch)
            elif tag == "reporting-org":
                rep_ref = (ch.attrib.get("ref") or rep_ref or "").strip() or None
                rep_name = _narrative_text(ch)
            elif tag == "title":
                title = (_narrative_text(ch) or "")[:240] or None
            elif tag == "activity-status":
                act_status = (ch.attrib.get("code") or "").strip() or None
            elif tag == "activity-date":
                dt_type = (ch.attrib.get("type") or "").strip()
                iso = (ch.attrib.get("iso-date") or "").strip() or None
                if dt_type in ("1", "2") and iso and (not start_date or dt_type == "2"):
                    start_date = iso
                elif dt_type in ("3", "4") and iso and (not end_date or dt_type == "4"):
                    end_date = iso
            elif tag == "recipient-country":
                cc = (ch.attrib.get("code") or "").strip().upper()
                if cc:
                    countries.add(cc)
            elif tag == "other-identifier":
                oid = (ch.attrib.get("ref") or "").strip()
                if oid:
                    other_ids.append(oid)
            elif tag == "budget":
                for bch in ch:
                    if _local_tag(bch.tag) == "value":
                        budget_sum += _safe_float(_text(bch))
            elif tag == "result":
                has_results = True
            elif tag == "participating-org":
                oref = (ch.attrib.get("ref") or "").strip() or None
                local_orgs.append(
                    {
                        "role_code": (ch.attrib.get("role") or "").strip() or None,
                        "org_ref": oref,
                        "org_canon_ref": canonicalize_iati_org_ref(oref),
                        "org_type_code": (ch.attrib.get("type") or "").strip() or None,
                        "org_name": (_narrative_text(ch) or "")[:200] or None,
                        "crs_channel_code": (ch.attrib.get("crs-channel-code") or "").strip() or None,
                    }
                )
            elif tag == "transaction":
                t_type: str | None = None
                t_date: str | None = None
                t_val = 0.0
                t_ccy = default_ccy
                p_ref: str | None = None
                p_name: str | None = None
                p_act: str | None = None
                r_ref: str | None = None
                r_name: str | None = None
                r_act: str | None = None
                r_type: str | None = None
                hum = str(ch.attrib.get("humanitarian") or "").strip().lower() in ("1", "true")
                for tch in ch:
                    ttag = _local_tag(tch.tag)
                    if ttag == "transaction-type":
                        t_type = (tch.attrib.get("code") or "").strip() or None
                    elif ttag == "transaction-date":
                        t_date = (tch.attrib.get("iso-date") or "").strip() or None
                    elif ttag == "value":
                        t_val = _safe_float(_text(tch))
                        if tch.attrib.get("currency"):
                            t_ccy = tch.attrib["currency"].strip().upper()
                        if not t_date and tch.attrib.get("value-date"):
                            t_date = tch.attrib["value-date"].strip()
                    elif ttag == "provider-org":
                        p_ref = (tch.attrib.get("ref") or "").strip() or None
                        p_act = (tch.attrib.get("provider-activity-id") or "").strip() or None
                        p_name = (_narrative_text(tch) or "")[:200] or None
                    elif ttag == "receiver-org":
                        r_ref = (tch.attrib.get("ref") or "").strip() or None
                        r_act = (tch.attrib.get("receiver-activity-id") or "").strip() or None
                        r_type = (tch.attrib.get("type") or "").strip() or None
                        r_name = (_narrative_text(tch) or "")[:200] or None
                if t_type and t_val != 0.0:
                    local_txns.append(
                        {
                            "txn_type_code": t_type,
                            "txn_date": t_date,
                            "txn_year": _extract_year(t_date),
                            "value_amount": t_val,
                            "currency": t_ccy,
                            "provider_org_ref": p_ref,
                            "provider_org_canon_ref": canonicalize_iati_org_ref(p_ref),
                            "provider_org_name": p_name,
                            "provider_activity_id": p_act,
                            "receiver_org_ref": r_ref,
                            "receiver_org_canon_ref": canonicalize_iati_org_ref(r_ref),
                            "receiver_org_name": r_name,
                            "receiver_activity_id": r_act,
                            "receiver_org_type_code": r_type,
                            "humanitarian": hum,
                        }
                    )

        if iati_id:
            rep_canon = canonicalize_iati_org_ref(rep_ref)
            activities.append(
                {
                    "iati_identifier": iati_id,
                    "publisher_slug": publisher_slug,
                    "reporting_org_ref": rep_ref,
                    "reporting_org_canon_ref": rep_canon,
                    "reporting_org_name": (rep_name or "")[:200] or None,
                    "source_license": lic,
                    "norm_award_code": _norm_award_code(iati_id, other_ids),
                    "default_currency": default_ccy,
                    "activity_status_code": act_status,
                    "title": title,
                    "start_date": start_date,
                    "end_date": end_date,
                    "recipient_countries_csv": ",".join(sorted(countries)) if countries else None,
                    "total_budget_amount": round(budget_sum, 2),
                    "has_results_indicators": has_results,
                }
            )
            for o in local_orgs:
                part_orgs.append(
                    {
                        "iati_identifier": iati_id,
                        "publisher_slug": publisher_slug,
                        "reporting_org_canon_ref": rep_canon,
                        "source_license": lic,
                        **o,
                    }
                )
            for t in local_txns:
                txns.append(
                    {
                        "iati_identifier": iati_id,
                        "publisher_slug": publisher_slug,
                        "reporting_org_canon_ref": rep_canon,
                        "source_license": lic,
                        **t,
                    }
                )

        elem.clear()
        while elem.getprevious() is not None:
            try:
                del elem.getparent()[0]
            except Exception:
                break

    return activities, part_orgs, txns


def _download_dataset_xml(client: httpx.Client, ds: dict[str, Any]) -> bytes | None:
    lkg = ds.get("last_known_good_dataset") or {}
    zip_url = lkg.get("cached_dataset_url_zip") or lkg.get("cached_dataset_zip_url")
    xml_url = lkg.get("cached_dataset_url_xml") or lkg.get("cached_dataset_xml_url")

    for url, is_zip in ((zip_url, True), (xml_url, False)):
        if not url:
            continue
        for attempt in range(2):
            try:
                resp = client.get(url)
                if resp.status_code == 200 and resp.content:
                    if is_zip:
                        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                            xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
                            if xml_names:
                                return zf.read(xml_names[0])
                    else:
                        return resp.content
            except Exception:
                time.sleep(0.5 * (attempt + 1))
    return None


@dataclass(frozen=True)
class IATIIngestSummary:
    publishers_matched: int
    datasets_fetched: int
    datasets_failed: int
    public_activities: int
    public_participating_orgs: int
    public_transactions: int
    local_activities: int
    local_participating_orgs: int
    local_transactions: int
    public_dir: Path
    local_dir: Path


def ingest_iati_bulk_pack(
    *,
    parquet_root: Path | None = None,
    publishers: tuple[str, ...] = CURATED_IATI_PUBLISHERS,
    max_datasets_per_publisher: int | None = None,
    max_workers: int = 8,
    use_global_zip: bool = True,
) -> IATIIngestSummary:
    """Download & stream-parse curated IATI publishers into license-fenced ZSTD Parquet tables.

    When `use_global_zip=True` (default), downloads the single 805 MB `iati-data.zip` snapshot
    once to a temporary file, parses only the XML members belonging to `publishers` (skipping
    4,500+ individual TLS handshakes), writes license-fenced ZSTD Parquet, and removes the temp ZIP.
    """
    import tempfile

    p_root = parquet_root or PARQUET_DIR
    pub_dir = p_root / "iati"
    loc_dir = p_root / "iati_local"
    pub_dir.mkdir(parents=True, exist_ok=True)
    loc_dir.mkdir(parents=True, exist_ok=True)

    wanted = {p.strip().lower() for p in publishers}

    with httpx.Client(timeout=60.0, follow_redirects=True, headers={"User-Agent": "usaid-audit/1.7b"}) as client:
        ds_resp = client.get(IATI_DATASETS_URL)
        ds_resp.raise_for_status()
        datasets_all: list[dict[str, Any]] = ds_resp.json().get("datasets") or []

        org_resp = client.get(IATI_ORGS_URL)
        org_resp.raise_for_status()
        orgs_all: list[dict[str, Any]] = org_resp.json().get("reporting_orgs") or []

    org_by_short: dict[str, dict[str, Any]] = {
        str(o.get("short_name") or "").strip().lower(): o for o in orgs_all if o.get("short_name")
    }

    by_pub: dict[str, list[dict[str, Any]]] = {}
    ds_lic_by_short: dict[tuple[str, str], str] = {}
    for ds in datasets_all:
        slug = str(ds.get("reporting_org_short_name") or "").strip().lower()
        if slug not in wanted:
            continue
        by_pub.setdefault(slug, []).append(ds)
        org_meta = org_by_short.get(slug) or {}
        default_lic = str(org_meta.get("default_licence_id") or "notspecified").strip().lower()
        ds_lic = str(ds.get("licence_id") or default_lic or "notspecified").strip().lower()
        if ds_lic in ("", "none", "null"):
            ds_lic = default_lic
        ds_short = str(ds.get("short_name") or "").strip().lower()
        if ds_short:
            ds_lic_by_short[(slug, ds_short)] = ds_lic

    pub_acts: list[dict[str, Any]] = []
    pub_orgs: list[dict[str, Any]] = []
    pub_txns: list[dict[str, Any]] = []
    loc_acts: list[dict[str, Any]] = []
    loc_orgs: list[dict[str, Any]] = []
    loc_txns: list[dict[str, Any]] = []
    fetched = 0
    failed = 0

    if use_global_zip and max_datasets_per_publisher is None:
        tmp_zip = Path(tempfile.gettempdir()) / "usaid_audit_iati_data.zip"
        try:
            with httpx.Client(timeout=300.0, follow_redirects=True, headers={"User-Agent": "usaid-audit/1.7b"}) as dl:
                with dl.stream("GET", IATI_GLOBAL_ZIP_URL) as resp:
                    resp.raise_for_status()
                    with tmp_zip.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            fh.write(chunk)
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                for member in zf.namelist():
                    if not member.lower().endswith(".xml"):
                        continue
                    parts = [p for p in member.split("/") if p]
                    # Support either `slug/file.xml` or `iati-data/slug/file.xml`
                    slug = None
                    for seg in parts[:-1]:
                        if seg.lower() in wanted:
                            slug = seg.lower()
                            break
                    if not slug:
                        continue
                    stem = Path(parts[-1]).stem.lower()
                    org_meta = org_by_short.get(slug) or {}
                    default_lic = str(org_meta.get("default_licence_id") or "notspecified").strip().lower()
                    lic = ds_lic_by_short.get((slug, stem), default_lic)
                    fallback_ref = org_meta.get("iati_identifier") or org_meta.get("organisation_identifier")
                    try:
                        raw = zf.read(member)
                        a, o, t = parse_iati_xml_bytes(
                            raw,
                            publisher_slug=slug,
                            source_license=lic,
                            fallback_reporting_org_ref=fallback_ref,
                        )
                        fetched += 1
                        if is_public_hf_license(lic):
                            pub_acts.extend(a)
                            pub_orgs.extend(o)
                            pub_txns.extend(t)
                        else:
                            loc_acts.extend(a)
                            loc_orgs.extend(o)
                            loc_txns.extend(t)
                    except Exception:
                        failed += 1
        finally:
            if tmp_zip.exists():
                tmp_zip.unlink(missing_ok=True)
    else:
        work_items: list[tuple[str, str, str | None, dict[str, Any]]] = []
        for slug, ds_list in sorted(by_pub.items()):
            org_meta = org_by_short.get(slug) or {}
            default_lic = str(org_meta.get("default_licence_id") or "notspecified").strip().lower()
            org_iati_id = org_meta.get("iati_identifier") or org_meta.get("organisation_identifier")
            subset = ds_list[:max_datasets_per_publisher] if max_datasets_per_publisher else ds_list
            for ds in subset:
                ds_lic = str(ds.get("licence_id") or default_lic or "notspecified").strip().lower()
                if ds_lic in ("", "none", "null"):
                    ds_lic = default_lic
                work_items.append((slug, ds_lic, org_iati_id, ds))

        def _worker(
            item: tuple[str, str, str | None, dict[str, Any]],
        ) -> tuple[bool, bool, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
            slug, lic, fallback_ref, ds = item
            with httpx.Client(timeout=60.0, follow_redirects=True, headers={"User-Agent": "usaid-audit/1.7b"}) as c:
                raw = _download_dataset_xml(c, ds)
            if not raw:
                return False, is_public_hf_license(lic), [], [], []
            a, o, t = parse_iati_xml_bytes(
                raw,
                publisher_slug=slug,
                source_license=lic,
                fallback_reporting_org_ref=fallback_ref,
            )
            return True, is_public_hf_license(lic), a, o, t

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_worker, it) for it in work_items]
            for fut in as_completed(futs):
                ok, is_pub, a, o, t = fut.result()
                if ok:
                    fetched += 1
                else:
                    failed += 1
                if is_pub:
                    pub_acts.extend(a)
                    pub_orgs.extend(o)
                    pub_txns.extend(t)
                else:
                    loc_acts.extend(a)
                    loc_orgs.extend(o)
                    loc_txns.extend(t)

    # Write public HF-safe tables (`data/parquet/iati/`)
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(pub_acts, schema=IATI_ACTIVITIES_SCHEMA),
        dest_path=pub_dir / "iati_activities.parquet",
        order_by="publisher_slug, iati_identifier",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(pub_orgs, schema=IATI_PARTICIPATING_ORGS_SCHEMA),
        dest_path=pub_dir / "iati_participating_orgs.parquet",
        order_by="publisher_slug, iati_identifier, role_code",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(pub_txns, schema=IATI_TRANSACTIONS_SCHEMA),
        dest_path=pub_dir / "iati_transactions.parquet",
        order_by="reporting_org_canon_ref, iati_identifier, txn_date",
    )

    # Write local-only fenced tables (`data/parquet/iati_local/`, strictly excluded from HF!)
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(loc_acts, schema=IATI_ACTIVITIES_SCHEMA),
        dest_path=loc_dir / "iati_activities.parquet",
        order_by="publisher_slug, iati_identifier",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(loc_orgs, schema=IATI_PARTICIPATING_ORGS_SCHEMA),
        dest_path=loc_dir / "iati_participating_orgs.parquet",
        order_by="publisher_slug, iati_identifier, role_code",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(loc_txns, schema=IATI_TRANSACTIONS_SCHEMA),
        dest_path=loc_dir / "iati_transactions.parquet",
        order_by="reporting_org_canon_ref, iati_identifier, txn_date",
    )

    # Emit attribution manifest for CC-BY / ODC-BY publishers
    attrib = []
    for slug in sorted(by_pub.keys()):
        meta = org_by_short.get(slug) or {}
        lic = str(meta.get("default_licence_id") or "notspecified").strip().lower()
        attrib.append(
            {
                "publisher_slug": slug,
                "human_readable_name": meta.get("human_readable_name") or slug,
                "iati_identifier": meta.get("iati_identifier"),
                "default_licence_id": lic,
                "public_hf_exported": is_public_hf_license(lic),
                "dataset_count": len(by_pub[slug]),
            }
        )
    (pub_dir / "iati_attribution.json").write_text(json.dumps(attrib, indent=2) + "\n", encoding="utf-8")

    return IATIIngestSummary(
        publishers_matched=len(by_pub),
        datasets_fetched=fetched,
        datasets_failed=failed,
        public_activities=len(pub_acts),
        public_participating_orgs=len(pub_orgs),
        public_transactions=len(pub_txns),
        local_activities=len(loc_acts),
        local_participating_orgs=len(loc_orgs),
        local_transactions=len(loc_txns),
        public_dir=pub_dir,
        local_dir=loc_dir,
    )


def compute_ocha_fts_residual_parked_rows(raw_flows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize UN-OCHA FTS flows and compute exact residual parked cash net of childFlowIds.

    Prevents flagging already-disbursed multi-year or softly-earmarked parent flows where
    `fullParkedAmountUSD` still echoes the original gross grant even after child flows disbursed it:
        residual_parked_usd = MAX(0.0, fullParkedAmountUSD - SUM(child.amountUSD + child.fullParkedAmountUSD))
    """
    flow_value_map: dict[int, float] = {}
    for fl in raw_flows:
        fid_raw = fl.get("id")
        if fid_raw is None:
            continue
        try:
            fid = int(fid_raw)
        except (TypeError, ValueError):
            continue
        amt = float(fl.get("amountUSD") or 0.0)
        prk = float(fl.get("fullParkedAmountUSD") or 0.0)
        flow_value_map[fid] = amt + prk

    rows: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for fl in raw_flows:
        fid_raw = fl.get("id")
        if fid_raw is None:
            continue
        try:
            fid = int(fid_raw)
        except (TypeError, ValueError):
            continue
        if fid in seen_ids:
            continue
        seen_ids.add(fid)

        amt = float(fl.get("amountUSD") or 0.0)
        full_parked = float(fl.get("fullParkedAmountUSD") or 0.0)
        child_ids = [int(c) for c in (fl.get("childFlowIds") or []) if str(c).isdigit()]
        child_sum = sum(flow_value_map.get(cid, 0.0) for cid in child_ids)
        residual_parked = max(0.0, round(full_parked - child_sum, 2))

        src_objs = fl.get("sourceObjects") or []
        dst_objs = fl.get("destinationObjects") or []
        src_orgs = sorted({str(o.get("name") or "").strip() for o in src_objs if o.get("type") == "Organization" and o.get("name")})
        dst_orgs = sorted({str(o.get("name") or "").strip() for o in dst_objs if o.get("type") == "Organization" and o.get("name")})
        src_types = sorted({str(o.get("organizationTypes") or "") for o in src_objs if o.get("organizationTypes")})
        dst_types = sorted({str(o.get("organizationTypes") or "") for o in dst_objs if o.get("organizationTypes")})
        dst_iso3 = next(
            (str(o.get("name") or "").strip().upper() for o in dst_objs if o.get("type") == "Location" and o.get("name")),
            None,
        )
        yr = fl.get("_query_year") or _extract_year(fl.get("date")) or 0
        earmark = fl.get("grandBargainEarmarkingType")
        earmark_s = ",".join(str(x) for x in earmark) if isinstance(earmark, list) else (str(earmark) if earmark else None)

        rows.append(
            {
                "flow_id": fid,
                "year": int(yr),
                "flow_type": str(fl.get("flowType") or "") or None,
                "status": str(fl.get("status") or "") or None,
                "boundary": str(fl.get("boundary") or "") or None,
                "method": str(fl.get("method") or "") or None,
                "amount_usd": round(amt, 2),
                "full_parked_amount_usd": round(full_parked, 2),
                "child_flow_count": len(child_ids),
                "child_flow_sum_usd": round(child_sum, 2),
                "residual_parked_usd": residual_parked,
                "child_flow_ids_json": json.dumps(child_ids, separators=(",", ":")),
                "source_org_names": " | ".join(src_orgs)[:300] if src_orgs else None,
                "dest_org_names": " | ".join(dst_orgs)[:300] if dst_orgs else None,
                "source_org_types": " | ".join(src_types)[:160] if src_types else None,
                "dest_org_types": " | ".join(dst_types)[:160] if dst_types else None,
                "dest_country_iso3": dst_iso3[:64] if dst_iso3 else None,
                "earmarking_type": earmark_s[:120] if earmark_s else None,
                "date_iso": str(fl.get("date") or "")[:10] or None,
            }
        )
    return rows


def ingest_ocha_fts_flows(
    *,
    parquet_root: Path | None = None,
    years: range = range(2016, 2027),
    page_limit: int = 1000,
    max_pages_per_year: int = 50,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Ingest keyless UN-OCHA FTS pass-through flows concurrently by year into `data/parquet/iati/ocha_fts_flows.parquet`."""
    p_root = parquet_root or PARQUET_DIR
    pub_dir = p_root / "iati"
    pub_dir.mkdir(parents=True, exist_ok=True)

    def _fetch_year(yr: int) -> tuple[int, list[dict[str, Any]]]:
        yr_flows: list[dict[str, Any]] = []
        pgs = 0
        with httpx.Client(timeout=45.0, follow_redirects=True, headers={"User-Agent": "usaid-audit/1.7b"}) as client:
            next_url: str | None = OCHA_FTS_FLOW_URL
            params: dict[str, Any] | None = {"year": yr, "limit": page_limit}
            for _pg in range(max_pages_per_year):
                if not next_url:
                    break
                try:
                    resp = client.get(next_url, params=params)
                except Exception:
                    break
                if resp.status_code != 200:
                    break
                pgs += 1
                payload = resp.json()
                data = payload.get("data") or {}
                batch = data.get("flows") or []
                for fl in batch:
                    fl["_query_year"] = yr
                    yr_flows.append(fl)
                next_link = (payload.get("meta") or {}).get("nextLink")
                if not next_link or not batch:
                    break
                next_url = str(next_link)
                params = None
        return pgs, yr_flows

    raw_flows: list[dict[str, Any]] = []
    pages_fetched = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for pgs, batch in pool.map(_fetch_year, list(years)):
            pages_fetched += pgs
            raw_flows.extend(batch)

    rows = compute_ocha_fts_residual_parked_rows(raw_flows)
    dest = pub_dir / "ocha_fts_flows.parquet"
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(rows, schema=OCHA_FTS_SCHEMA),
        dest_path=dest,
        order_by="year, flow_id",
    )
    gross_parked = sum(r["full_parked_amount_usd"] for r in rows)
    residual_parked = sum(r["residual_parked_usd"] for r in rows)
    return {
        "rows": len(rows),
        "pages_fetched": pages_fetched,
        "gross_full_parked_usd": round(gross_parked, 2),
        "residual_net_parked_usd": round(residual_parked, 2),
        "parquet_path": str(dest),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ingest-iati")
    parser.add_argument("--skip-iati", action="store_true")
    parser.add_argument("--skip-ocha", action="store_true")
    parser.add_argument("--max-datasets-per-publisher", type=int, default=None)
    parser.add_argument("--ocha-start-year", type=int, default=2018)
    parser.add_argument("--ocha-end-year", type=int, default=2026)
    args = parser.parse_args(argv)
    out: dict[str, Any] = {}
    if not args.skip_iati:
        res = ingest_iati_bulk_pack(max_datasets_per_publisher=args.max_datasets_per_publisher)
        out["iati"] = {
            "publishers_matched": res.publishers_matched,
            "datasets_fetched": res.datasets_fetched,
            "datasets_failed": res.datasets_failed,
            "public_activities": res.public_activities,
            "public_participating_orgs": res.public_participating_orgs,
            "public_transactions": res.public_transactions,
            "local_activities": res.local_activities,
            "local_participating_orgs": res.local_participating_orgs,
            "local_transactions": res.local_transactions,
        }
    if not args.skip_ocha:
        out["ocha_fts"] = ingest_ocha_fts_flows(years=range(args.ocha_start_year, args.ocha_end_year + 1))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
