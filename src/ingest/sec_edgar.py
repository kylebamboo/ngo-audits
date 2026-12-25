"""Scoped SEC EDGAR Ingestion for Beltway Public For-Profit Primes (10-K XBRL, Exhibit 21, DEF 14A, Form 4).

Enforces SEC Fair Access User-Agent and <= 5 req/s rate limiting against data.sec.gov / www.sec.gov.
Produces four immutable ZSTD Parquet tables under `data/parquet/sec_edgar/`:
  1. `sec_prime_entities.parquet` (hard CIK <-> EIN entity anchors)
  2. `sec_prime_financials.parquet` (10-K XBRL financials, ecd:PeoTotalCompAmt DEF 14A CEO pay, FA share)
  3. `sec_exhibit21_subsidiaries.parquet` (10-K Exhibit 21 parent -> subsidiary unrolling)
  4. `sec_form4_insider_trades.parquet` (2021-2026 Form 4 XML with Code 'S' vs 'F' & aff10b5One flags)
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
from lxml import etree
from lxml import html as lxml_html

from common.config import PARQUET_DIR, normalize_name
from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet

SEC_HEADERS = {
    "User-Agent": "NgoAuditsResearch kylebamboo@ngoaudits.org",
    "Accept": "application/json, application/xml, text/html, */*;q=0.8",
}

# Flagship SEC-registered public Beltway / foreign-assistance primes (verified CIKs)
PUBLIC_PRIME_SEED_CIKS: dict[str, str] = {
    "TTEK": "0000831641",  # Tetra Tech Inc (owns MSI, ARD, Tetra Tech ES)
    "ICFI": "0001362004",  # ICF International Inc (ICF Macro, ICF Incorporated LLC)
    "MMS": "0001032220",   # Maximus Inc
    "BAH": "0001443646",   # Booz Allen Hamilton Holding Corp
    "LDOS": "0001336920",  # Leidos Holdings Inc
    "ACM": "0000868857",   # AECOM
    "AMTM": "0002011286",  # Amentum Holdings Inc (owns DynCorp, PAE)
    "KBR": "0001357615",   # KBR Inc
    "PSN": "0000275880",   # Parsons Corp
    "ACN": "0001467373",   # Accenture plc (Accenture Federal Services)
    "GIB": "0001061574",   # CGI Inc (CGI Federal)
    "SAIC": "0001571123",  # Science Applications International Corp
    "CACI": "0000016058",  # CACI International Inc
    "J": "0000052988",     # Jacobs Solutions Inc
    "FLR": "0001124198",   # Fluor Corp
}

# XBRL concept fallback chains (US-GAAP + IFRS for foreign private issuers like GIB)
_REVENUE_TAGS = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "Revenue",
)
_SGA_TAGS = (
    "SellingGeneralAndAdministrativeExpense",
    "GeneralAndAdministrativeExpense",
    "OperatingExpenses",
    "AdministrativeExpense",
)
_OPINC_TAGS = (
    "OperatingIncomeLoss",
    "ProfitLossFromOperatingActivities",
)
_NETINC_TAGS = (
    "NetIncomeLoss",
    "ProfitLoss",
)
_BUYBACK_TAGS = (
    "PaymentsForRepurchaseOfCommonStock",
    "StockRepurchasedDuringPeriodValue",
    "PaymentsForRepurchaseOfEquity",
)
_DIVIDEND_TAGS = (
    "PaymentsOfDividendsCommonStock",
    "PaymentsOfDividends",
    "DividendsCommonStockCash",
)

ENTITIES_SCHEMA = pa.schema(
    [
        pa.field("cik", pa.string(), nullable=False),
        pa.field("ein", pa.string(), nullable=True),
        pa.field("ticker", pa.string(), nullable=True),
        pa.field("entity_name", pa.string(), nullable=False),
        pa.field("entity_name_norm", pa.string(), nullable=False),
        pa.field("sic", pa.string(), nullable=True),
        pa.field("sic_description", pa.string(), nullable=True),
        pa.field("state_of_inc", pa.string(), nullable=True),
        pa.field("fiscal_year_end", pa.string(), nullable=True),
        pa.field("latest_10k_date", pa.string(), nullable=True),
        pa.field("latest_def14a_date", pa.string(), nullable=True),
    ]
)

FINANCIALS_SCHEMA = pa.schema(
    [
        pa.field("cik", pa.string(), nullable=False),
        pa.field("ein", pa.string(), nullable=True),
        pa.field("ticker", pa.string(), nullable=True),
        pa.field("entity_name_norm", pa.string(), nullable=False),
        pa.field("fiscal_year", pa.int32(), nullable=False),
        pa.field("period_end", pa.string(), nullable=True),
        pa.field("gross_revenue_usd", pa.float64(), nullable=True),
        pa.field("sga_expense_usd", pa.float64(), nullable=True),
        pa.field("operating_income_usd", pa.float64(), nullable=True),
        pa.field("net_income_usd", pa.float64(), nullable=True),
        pa.field("share_repurchases_usd", pa.float64(), nullable=True),
        pa.field("dividends_paid_usd", pa.float64(), nullable=True),
        pa.field("def14a_ceo_total_comp_usd", pa.float64(), nullable=True),
        pa.field("def14a_ceo_actually_paid_usd", pa.float64(), nullable=True),
        pa.field("usaspending_fa_obligations_usd", pa.float64(), nullable=True),
        pa.field("usaspending_fa_eff_outlays_usd", pa.float64(), nullable=True),
        pa.field("fsrs_subawards_usd", pa.float64(), nullable=True),
        pa.field("federal_fa_revenue_share", pa.float64(), nullable=True),
        pa.field("subaward_passthrough_ratio", pa.float64(), nullable=True),
    ]
)

EXHIBIT21_SCHEMA = pa.schema(
    [
        pa.field("parent_cik", pa.string(), nullable=False),
        pa.field("parent_ein", pa.string(), nullable=True),
        pa.field("parent_ticker", pa.string(), nullable=True),
        pa.field("parent_name_norm", pa.string(), nullable=False),
        pa.field("subsidiary_name", pa.string(), nullable=False),
        pa.field("subsidiary_name_norm", pa.string(), nullable=False),
        pa.field("jurisdiction", pa.string(), nullable=True),
        pa.field("filing_date", pa.string(), nullable=True),
        pa.field("accession_number", pa.string(), nullable=False),
    ]
)

FORM4_SCHEMA = pa.schema(
    [
        pa.field("cik", pa.string(), nullable=False),
        pa.field("ein", pa.string(), nullable=True),
        pa.field("ticker", pa.string(), nullable=True),
        pa.field("accession_number", pa.string(), nullable=False),
        pa.field("filing_date", pa.string(), nullable=False),
        pa.field("transaction_date", pa.string(), nullable=True),
        pa.field("insider_name", pa.string(), nullable=True),
        pa.field("insider_name_norm", pa.string(), nullable=True),
        pa.field("insider_title", pa.string(), nullable=True),
        pa.field("is_officer", pa.bool_(), nullable=False),
        pa.field("is_director", pa.bool_(), nullable=False),
        pa.field("is_ten_percent_owner", pa.bool_(), nullable=False),
        pa.field("transaction_code", pa.string(), nullable=False),
        pa.field("acquired_disposed", pa.string(), nullable=True),
        pa.field("aff_10b5_1", pa.bool_(), nullable=False),
        pa.field("is_open_market_sale", pa.bool_(), nullable=False),
        pa.field("shares", pa.float64(), nullable=True),
        pa.field("price_per_share", pa.float64(), nullable=True),
        pa.field("transaction_value_usd", pa.float64(), nullable=True),
    ]
)


class _SecRateLimitedClient:
    """HTTP client strictly enforcing <= 5 req/s (0.21s min interval) and SEC Fair Access User-Agent."""

    def __init__(self, min_interval_sec: float = 0.21) -> None:
        self._min_interval = min_interval_sec
        self._last_ts = 0.0
        self._client = httpx.Client(headers=SEC_HEADERS, follow_redirects=True, timeout=30.0)

    def __enter__(self) -> _SecRateLimitedClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self._client.close()

    def get(self, url: str) -> httpx.Response:
        now = time.monotonic()
        wait = self._min_interval - (now - self._last_ts)
        if wait > 0:
            time.sleep(wait)
        self._last_ts = time.monotonic()
        resp = self._client.get(url)
        if resp.status_code == 429:
            time.sleep(2.0)
            self._last_ts = time.monotonic()
            resp = self._client.get(url)
        return resp


def _clean_ein(val: Any) -> str | None:
    digits = re.sub(r"[^0-9]", "", str(val or ""))
    if len(digits) != 9 or digits == "000000000":
        return None
    return digits


def _extract_annual_xbrl_series(
    facts: dict[str, Any],
    concept_names: tuple[str, ...],
    namespaces: tuple[str, ...] = ("us-gaap", "ifrs-full"),
    min_year: int = 2014,
) -> dict[int, tuple[float, str]]:
    """Extract annual 10-K/20-F USD series keyed by fiscal year (end-year) from SEC companyfacts JSON."""
    out: dict[int, tuple[float, str, str]] = {}  # yr -> (val, end_date, filed_date)
    all_facts = facts.get("facts") or {}
    for ns in namespaces:
        ns_dict = all_facts.get(ns) or {}
        for concept in concept_names:
            c_obj = ns_dict.get(concept)
            if not c_obj:
                continue
            units = (c_obj.get("units") or {}).get("USD") or []
            for item in units:
                form = str(item.get("form") or "").upper()
                if form not in ("10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"):
                    continue
                val = item.get("val")
                end_dt = str(item.get("end") or "")
                start_dt = str(item.get("start") or "")
                filed_dt = str(item.get("filed") or "")
                if val is None or len(end_dt) < 10:
                    continue
                # Ensure duration is roughly a full fiscal year (>= 330 days) when start is present
                if len(start_dt) >= 10:
                    try:
                        y1, m1, d1 = int(start_dt[:4]), int(start_dt[5:7]), int(start_dt[8:10])
                        y2, m2, d2 = int(end_dt[:4]), int(end_dt[5:7]), int(end_dt[8:10])
                        approx_days = (y2 - y1) * 365 + (m2 - m1) * 30 + (d2 - d1)
                        if approx_days < 300 or approx_days > 410:
                            continue
                    except ValueError:
                        continue
                yr = int(end_dt[:4])
                if yr < min_year:
                    continue
                prev = out.get(yr)
                # Prefer latest filed 10-K value for that fiscal year
                if prev is None or filed_dt > prev[2]:
                    out[yr] = (float(val), end_dt, filed_dt)
            if out:
                break
        if out:
            break
    return {yr: (v, ed) for yr, (v, ed, _) in out.items()}


def _extract_ecd_ceo_comp(facts: dict[str, Any]) -> tuple[dict[int, float], dict[int, float]]:
    """Extract Pay-Versus-Performance CEO Summary Comp (`ecd:PeoTotalCompAmt`) from DEF 14A XBRL facts."""
    ecd = (facts.get("facts") or {}).get("ecd") or {}
    total_map: dict[int, float] = {}
    paid_map: dict[int, float] = {}
    for concept, dest in (("PeoTotalCompAmt", total_map), ("PeoActuallyPaidCompAmt", paid_map)):
        units = ((ecd.get(concept) or {}).get("units") or {}).get("USD") or []
        for item in units:
            end_dt = str(item.get("end") or "")
            val = item.get("val")
            if val is None or len(end_dt) < 4 or not end_dt[:4].isdigit():
                continue
            yr = int(end_dt[:4])
            # Take max if multiple PEOs served during transition year
            cur = dest.get(yr)
            if cur is None or float(val) > cur:
                dest[yr] = float(val)
    return total_map, paid_map


def parse_exhibit21_html(raw_bytes: bytes) -> list[tuple[str, str | None]]:
    """Parse SEC 10-K Exhibit 21 HTML/text into deduplicated (subsidiary_name, jurisdiction) pairs."""
    text_preview = raw_bytes.decode("utf-8", errors="ignore")
    results: list[tuple[str, str | None]] = []
    seen: set[str] = set()

    skip_re = re.compile(
        r"^(EXHIBITS?|EXHIBIT\s+21|SUBSIDIARIES|LIST\s+OF\s+SUBSIDIARIES|NAME\s+OF\s+SUBSIDIARY|"
        r"ENTITY\s+NAME|JURISDICTION|STATE\s+OR\s+(OTHER\s+)?JURISDICTION|PERCENTAGE|OWNERSHIP|"
        r"COUNTRY\s+OF|PAGE\s+\d+|NOTE\s*:|\*)",
        re.IGNORECASE,
    )

    def _add(name: str, jur: str | None) -> None:
        clean = re.sub(r"\s+", " ", name).strip(" \t\r\n*†‡1234567890()[]")
        if len(clean) < 3 or len(clean) > 160 or skip_re.match(clean):
            return
        norm = normalize_name(clean)
        if not norm or len(norm) < 3 or norm in seen:
            return
        seen.add(norm)
        clean_jur = re.sub(r"\s+", " ", jur).strip(" \t\r\n*†‡")[:80] if jur else None
        results.append((clean, clean_jur or None))

    if "<table" in text_preview.lower() or "<tr" in text_preview.lower():
        try:
            doc = lxml_html.fromstring(raw_bytes)
            for tr in doc.xpath("//tr"):
                cells = [re.sub(r"\s+", " ", td.text_content()).strip() for td in tr.xpath("./td|./th")]
                cells = [c for c in cells if c and c not in ("-", "—", "–")]
                if not cells:
                    continue
                if len(cells) >= 2:
                    _add(cells[0], cells[1])
                elif len(cells) == 1 and len(cells[0]) > 4:
                    _add(cells[0], None)
        except Exception:
            pass

    if not results:
        # Plain text / paragraph fallback
        try:
            doc = lxml_html.fromstring(raw_bytes)
            plain = doc.text_content()
        except Exception:
            plain = text_preview
        for line in plain.splitlines():
            s = line.strip()
            if not s or len(s) < 4:
                continue
            parts = re.split(r"\t+|\s{3,}", s)
            if len(parts) >= 2:
                _add(parts[0], parts[1])
            else:
                _add(s, None)

    return results


def parse_form4_xml(
    raw_xml: bytes,
    *,
    cik: str,
    ein: str | None,
    ticker: str | None,
    accession_number: str,
    filing_date: str,
) -> list[dict[str, Any]]:
    """Parse SEC Form 4 XML into structured non-derivative transactions with Code 'S'/'F' & aff10b5One flags."""
    try:
        root = etree.fromstring(raw_xml)
    except Exception:
        return []

    def _txt(el: etree._Element | None, path: str) -> str:
        if el is None:
            return ""
        hit = el.find(path)
        return (hit.text or "").strip() if hit is not None else ""

    def _bool(val: str) -> bool:
        return val.strip().lower() in ("1", "true", "yes", "y")

    owner = root.find(".//reportingOwner")
    insider_name = _txt(owner, ".//rptOwnerName")
    insider_title = _txt(owner, ".//officerTitle")
    is_officer = _bool(_txt(owner, ".//isOfficer"))
    is_director = _bool(_txt(owner, ".//isDirector"))
    is_ten_pct = _bool(_txt(owner, ".//isTenPercentOwner"))

    # Footnote fallback for 10b5-1 mentions on pre-April-2023 Form 4s before <aff10b5One> became mandatory
    footnotes_text = " ".join((fn.text or "") for fn in root.findall(".//footnote"))
    doc_10b5_1 = _bool(_txt(root, ".//aff10b5One")) or bool(
        re.search(r"10b5-1|10b5–1", footnotes_text, re.IGNORECASE)
    )

    out: list[dict[str, Any]] = []
    for tx in root.findall(".//nonDerivativeTransaction"):
        tx_date = _txt(tx, ".//transactionDate/value") or None
        tx_code = _txt(tx, ".//transactionCoding/transactionCode").upper()
        if not tx_code:
            continue
        ad_code = _txt(tx, ".//transactionAmounts/transactionAcquiredDisposedCode/value").upper() or None
        shares_s = _txt(tx, ".//transactionAmounts/transactionShares/value")
        price_s = _txt(tx, ".//transactionAmounts/transactionPricePerShare/value")
        try:
            shares = float(shares_s) if shares_s else None
        except ValueError:
            shares = None
        try:
            price = float(price_s) if price_s else None
        except ValueError:
            price = None
        val_usd = round(shares * price, 2) if (shares is not None and price is not None) else None
        tx_10b5 = doc_10b5_1 or _bool(_txt(tx, ".//transactionCoding/aff10b5One"))
        # Strict open-market sale discriminator: Code 'S' & Disposed 'D' (explicitly excludes Code 'F' tax withholding!)
        is_open_sale = (tx_code == "S") and (ad_code in ("D", None))

        out.append(
            {
                "cik": cik,
                "ein": ein,
                "ticker": ticker,
                "accession_number": accession_number,
                "filing_date": filing_date,
                "transaction_date": tx_date,
                "insider_name": insider_name or None,
                "insider_name_norm": normalize_name(insider_name) if insider_name else None,
                "insider_title": insider_title or None,
                "is_officer": is_officer,
                "is_director": is_director,
                "is_ten_percent_owner": is_ten_pct,
                "transaction_code": tx_code,
                "acquired_disposed": ad_code,
                "aff_10b5_1": tx_10b5,
                "is_open_market_sale": is_open_sale,
                "shares": shares,
                "price_per_share": price,
                "transaction_value_usd": val_usd,
            }
        )
    return out


def _compute_prime_usaspending_rollup(
    parquet_root: Path,
    parent_and_sub_names_by_cik: dict[str, set[str]],
) -> dict[tuple[str, int], tuple[float, float, float]]:
    """Compute annual (obligations_usd, eff_outlays_usd, fsrs_subawards_usd) per SEC CIK across parent + Exhibit 21 subsidiaries."""
    norm_dir = parquet_root / "normalized"
    st_p = norm_dir / "awards_standalone.parquet"
    ch_p = norm_dir / "awards_child_orders.parquet"
    sub_p = norm_dir / "unified_subawards.parquet"
    if not st_p.exists():
        return {}

    name_to_cik: dict[str, str] = {}
    for cik, names in parent_and_sub_names_by_cik.items():
        for nm in names:
            if nm and len(nm) >= 5:
                name_to_cik.setdefault(nm, cik)
    if not name_to_cik:
        return {}

    esc_st = str(st_p).replace("'", "''")
    esc_ch = str(ch_p).replace("'", "''")
    ch_sql = (
        f"""
        UNION ALL
        SELECT generated_unique_award_id, recipient_name_norm, max_fiscal_year AS fy,
               CAST(net_obligated AS DOUBLE) AS oblig,
               CAST(COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS DOUBLE) AS eff_out
        FROM read_parquet('{esc_ch}')
        """
        if ch_p.exists()
        else ""
    )

    out: dict[tuple[str, int], list[float]] = {}
    with memory_duckdb() as conn:
        conn.register(
            "_sec_names",
            pa.table({"nm": list(name_to_cik.keys()), "cik": list(name_to_cik.values())}),
        )
        rows = conn.execute(
            f"""
            WITH all_a AS (
                SELECT generated_unique_award_id, recipient_name_norm, max_fiscal_year AS fy,
                       CAST(net_obligated AS DOUBLE) AS oblig,
                       CAST(COALESCE(effective_outlay_usd, cumulative_outlays, 0.0) AS DOUBLE) AS eff_out
                FROM read_parquet('{esc_st}')
                {ch_sql}
            )
            SELECT s.cik, CAST(a.fy AS INTEGER) AS fy, SUM(a.oblig) AS oblig, SUM(a.eff_out) AS eff_out
            FROM all_a a
            JOIN _sec_names s ON a.recipient_name_norm = s.nm
            WHERE a.fy BETWEEN 2014 AND 2026
            GROUP BY 1, 2
            """
        ).fetchall()
        for cik, fy, ob, ef in rows:
            out[(str(cik), int(fy))] = [float(ob or 0.0), float(ef or 0.0), 0.0]

        if sub_p.exists():
            esc_sub = str(sub_p).replace("'", "''")
            srows = conn.execute(
                f"""
                WITH all_a AS (
                    SELECT generated_unique_award_id, recipient_name_norm
                    FROM read_parquet('{esc_st}')
                    UNION ALL
                    SELECT generated_unique_award_id, recipient_name_norm
                    FROM read_parquet('{esc_ch}')
                ),
                awd_cik AS (
                    SELECT DISTINCT a.generated_unique_award_id, s.cik
                    FROM all_a a
                    JOIN _sec_names s ON a.recipient_name_norm = s.nm
                )
                SELECT ac.cik, CAST(u.fiscal_year AS INTEGER) AS fy, SUM(CAST(COALESCE(u.subaward_amount_nominal, 0.0) AS DOUBLE)) AS sub_usd
                FROM read_parquet('{esc_sub}') u
                JOIN awd_cik ac ON u.prime_award_unique_key = ac.generated_unique_award_id
                WHERE u.fiscal_year BETWEEN 2014 AND 2026
                GROUP BY 1, 2
                """
            ).fetchall()
            for cik, fy, sub_u in srows:
                rec = out.setdefault((str(cik), int(fy)), [0.0, 0.0, 0.0])
                rec[2] = float(sub_u or 0.0)

    return {k: (v[0], v[1], v[2]) for k, v in out.items()}


def ingest_sec_edgar_primes(
    *,
    ciks: dict[str, str] | None = None,
    parquet_root: Path = PARQUET_DIR,
    out_dir: Path | None = None,
    form4_since: str = "2021-01-01",
    max_form4_per_cik: int = 80,
) -> dict[str, Any]:
    """Ingest SEC EDGAR 10-K XBRL, Exhibit 21 subsidiaries, DEF 14A CEO pay, and Form 4 trades for public primes."""
    dest = out_dir or (parquet_root / "sec_edgar")
    dest.mkdir(parents=True, exist_ok=True)
    target_ciks = dict(ciks or PUBLIC_PRIME_SEED_CIKS)

    entity_rows: list[dict[str, Any]] = []
    ex21_rows: list[dict[str, Any]] = []
    form4_rows: list[dict[str, Any]] = []
    raw_fin_by_cik: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    names_by_cik: dict[str, set[str]] = {}

    with _SecRateLimitedClient(min_interval_sec=0.21) as client:
        for ticker_hint, cik_raw in sorted(target_ciks.items()):
            cik = str(cik_raw).zfill(10)
            cik_int = str(int(cik))
            sub_resp = client.get(f"https://data.sec.gov/submissions/CIK{cik}.json")
            if sub_resp.status_code != 200:
                continue
            sub_j = sub_resp.json()
            ein = _clean_ein(sub_j.get("ein"))
            tickers = sub_j.get("tickers") or [ticker_hint]
            ticker = str(tickers[0] if tickers else ticker_hint).upper()
            ename = str(sub_j.get("name") or ticker)
            ename_norm = normalize_name(ename)
            names_by_cik.setdefault(cik, set()).add(ename_norm)
            # Also add base stem without INC/CORP/LLC for common USAspending naming
            base_stem = re.sub(r"\b(INC|CORP|CORPORATION|HOLDINGS|HOLDING|PLC|LTD|LLC|CO)\b", "", ename_norm).strip()
            if len(base_stem) >= 5:
                names_by_cik[cik].add(base_stem)

            recent = (sub_j.get("filings") or {}).get("recent") or {}
            forms = recent.get("form") or []
            accs = recent.get("accessionNumber") or []
            fdates = recent.get("filingDate") or []
            pdocs = recent.get("primaryDocument") or []

            latest_10k_idx: int | None = None
            latest_def14a_date: str | None = None
            f4_candidates: list[tuple[str, str, str]] = []
            for idx, ftype in enumerate(forms):
                ft = str(ftype or "").upper()
                fdt = str(fdates[idx] or "") if idx < len(fdates) else ""
                acc = str(accs[idx] or "") if idx < len(accs) else ""
                pdoc = str(pdocs[idx] or "") if idx < len(pdocs) else ""
                if ft in ("10-K", "20-F", "40-F") and latest_10k_idx is None:
                    latest_10k_idx = idx
                elif ft == "DEF 14A" and latest_def14a_date is None:
                    latest_def14a_date = fdt
                elif ft == "4" and fdt >= form4_since and len(f4_candidates) < max_form4_per_cik:
                    f4_candidates.append((acc, fdt, pdoc))

            entity_rows.append(
                {
                    "cik": cik,
                    "ein": ein,
                    "ticker": ticker,
                    "entity_name": ename,
                    "entity_name_norm": ename_norm,
                    "sic": str(sub_j.get("sic") or "") or None,
                    "sic_description": str(sub_j.get("sicDescription") or "") or None,
                    "state_of_inc": str(sub_j.get("stateOfIncorporation") or "") or None,
                    "fiscal_year_end": str(sub_j.get("fiscalYearEnd") or "") or None,
                    "latest_10k_date": str(fdates[latest_10k_idx]) if latest_10k_idx is not None else None,
                    "latest_def14a_date": latest_def14a_date,
                }
            )

            # 1. Fetch XBRL companyfacts JSON
            cf_resp = client.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
            if cf_resp.status_code == 200:
                raw_fin_by_cik[cik] = (
                    {"ein": ein, "ticker": ticker, "entity_name_norm": ename_norm},
                    cf_resp.json(),
                )

            # 2. Fetch Exhibit 21 from latest 10-K / 20-F
            if latest_10k_idx is not None:
                acc_10k = str(accs[latest_10k_idx])
                fdt_10k = str(fdates[latest_10k_idx])
                acc_nd = acc_10k.replace("-", "")
                idx_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nd}/index.json"
                idx_resp = client.get(idx_url)
                if idx_resp.status_code == 200:
                    items = ((idx_resp.json().get("directory") or {}).get("item")) or []
                    ex21_files = [
                        it.get("name", "")
                        for it in items
                        if re.search(r"ex[-_]?21|exhibit[-_]?21|subsidiar", str(it.get("name", "")), re.IGNORECASE)
                        and str(it.get("name", "")).lower().endswith((".htm", ".html", ".txt"))
                    ]
                    if ex21_files:
                        ex_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nd}/{ex21_files[0]}"
                        ex_resp = client.get(ex_url)
                        if ex_resp.status_code == 200:
                            for sub_name, jur in parse_exhibit21_html(ex_resp.content):
                                sub_norm = normalize_name(sub_name)
                                names_by_cik[cik].add(sub_norm)
                                ex21_rows.append(
                                    {
                                        "parent_cik": cik,
                                        "parent_ein": ein,
                                        "parent_ticker": ticker,
                                        "parent_name_norm": ename_norm,
                                        "subsidiary_name": sub_name,
                                        "subsidiary_name_norm": sub_norm,
                                        "jurisdiction": jur,
                                        "filing_date": fdt_10k,
                                        "accession_number": acc_10k,
                                    }
                                )

            # 3. Fetch Form 4 XML filings (2021-2026)
            for acc, fdt, pdoc in f4_candidates:
                if not acc or not pdoc:
                    continue
                acc_nd = acc.replace("-", "")
                # Strip XSL stylesheet prefix (e.g., xslF345X05/form4.xml -> form4.xml) to fetch raw XML!
                raw_doc = Path(pdoc).name
                if not raw_doc.lower().endswith(".xml"):
                    continue
                f4_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nd}/{raw_doc}"
                f4_resp = client.get(f4_url)
                if f4_resp.status_code == 200:
                    form4_rows.extend(
                        parse_form4_xml(
                            f4_resp.content,
                            cik=cik,
                            ein=ein,
                            ticker=ticker,
                            accession_number=acc,
                            filing_date=fdt,
                        )
                    )

    # 4. Join annual USAspending obligations/outlays & FSRS sub-awards across parent + Exhibit 21 subsidiaries
    fa_by_cik_fy = _compute_prime_usaspending_rollup(parquet_root, names_by_cik)

    fin_rows: list[dict[str, Any]] = []
    for cik, (meta, facts) in sorted(raw_fin_by_cik.items()):
        rev = _extract_annual_xbrl_series(facts, _REVENUE_TAGS)
        sga = _extract_annual_xbrl_series(facts, _SGA_TAGS)
        opi = _extract_annual_xbrl_series(facts, _OPINC_TAGS)
        net = _extract_annual_xbrl_series(facts, _NETINC_TAGS)
        buy = _extract_annual_xbrl_series(facts, _BUYBACK_TAGS)
        div = _extract_annual_xbrl_series(facts, _DIVIDEND_TAGS)
        ceo_tot, ceo_paid = _extract_ecd_ceo_comp(facts)
        all_yrs = sorted(set(rev) | set(sga) | set(opi) | set(net))
        for yr in all_yrs:
            gross_rev = rev[yr][0] if yr in rev else None
            pend = (
                rev[yr][1]
                if yr in rev
                else (net[yr][1] if yr in net else (opi[yr][1] if yr in opi else None))
            )
            fa_ob, fa_out, sub_usd = fa_by_cik_fy.get((cik, yr), (0.0, 0.0, 0.0))
            fa_share = (
                round(fa_out / gross_rev, 6)
                if (gross_rev is not None and gross_rev > 0 and fa_out > 0)
                else (round(fa_ob / gross_rev, 6) if (gross_rev is not None and gross_rev > 0 and fa_ob > 0) else 0.0)
            )
            pt_ratio = round(sub_usd / fa_out, 6) if fa_out > 0 else None
            fin_rows.append(
                {
                    "cik": cik,
                    "ein": meta["ein"],
                    "ticker": meta["ticker"],
                    "entity_name_norm": meta["entity_name_norm"],
                    "fiscal_year": int(yr),
                    "period_end": pend,
                    "gross_revenue_usd": round(gross_rev, 2) if gross_rev is not None else None,
                    "sga_expense_usd": round(sga[yr][0], 2) if yr in sga else None,
                    "operating_income_usd": round(opi[yr][0], 2) if yr in opi else None,
                    "net_income_usd": round(net[yr][0], 2) if yr in net else None,
                    "share_repurchases_usd": round(buy[yr][0], 2) if yr in buy else None,
                    "dividends_paid_usd": round(div[yr][0], 2) if yr in div else None,
                    "def14a_ceo_total_comp_usd": round(ceo_tot[yr], 2) if yr in ceo_tot else None,
                    "def14a_ceo_actually_paid_usd": round(ceo_paid[yr], 2) if yr in ceo_paid else None,
                    "usaspending_fa_obligations_usd": round(fa_ob, 2),
                    "usaspending_fa_eff_outlays_usd": round(fa_out, 2),
                    "fsrs_subawards_usd": round(sub_usd, 2),
                    "federal_fa_revenue_share": fa_share,
                    "subaward_passthrough_ratio": pt_ratio,
                }
            )

    e_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(entity_rows, schema=ENTITIES_SCHEMA),
        dest_path=dest / "sec_prime_entities.parquet",
        order_by="cik",
    )
    f_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(fin_rows, schema=FINANCIALS_SCHEMA),
        dest_path=dest / "sec_prime_financials.parquet",
        order_by="cik, fiscal_year",
    )
    x_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(ex21_rows, schema=EXHIBIT21_SCHEMA),
        dest_path=dest / "sec_exhibit21_subsidiaries.parquet",
        order_by="parent_cik, subsidiary_name_norm",
    )
    m4_res = write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(form4_rows, schema=FORM4_SCHEMA),
        dest_path=dest / "sec_form4_insider_trades.parquet",
        order_by="cik, transaction_date, accession_number",
    )

    return {
        "entities_ingested": e_res.row_count,
        "financial_year_rows": f_res.row_count,
        "exhibit21_subsidiaries": x_res.row_count,
        "form4_transactions": m4_res.row_count,
        "form4_open_market_sales": sum(1 for r in form4_rows if r["is_open_market_sale"]),
        "form4_10b5_1_flagged": sum(1 for r in form4_rows if r["aff_10b5_1"]),
        "form4_code_f_tax_withholding": sum(1 for r in form4_rows if r["transaction_code"] == "F"),
        "total_bytes": e_res.bytes_on_disk + f_res.bytes_on_disk + x_res.bytes_on_disk + m4_res.bytes_on_disk,
    }


if __name__ == "__main__":
    print(json.dumps(ingest_sec_edgar_primes(), indent=2))
