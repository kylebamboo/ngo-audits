"""Phase 2.1: Hard-edge EIN<->DUNS<->UEI entity crosswalk, cardinality circuit breaker, and non-transitive fuzzy links."""

from __future__ import annotations

import json
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
import pyarrow as pa

from common.config import DATABASE_URL, PARQUET_DIR
from common.parquet_io import memory_duckdb, write_arrow_sorted_zstd_parquet
from common.patterns import classify_org_name_fallback, is_valid_duns, is_valid_sam_uei

_ENTITY_NS = uuid.UUID("c4b1e7c0-6b4d-4d62-9f4e-77a9e6a8d072")

# Known USAspending/FAC anonymized or migration placeholder UEIs (never merge or link).
REDACTED_PLACEHOLDER_UEIS: frozenset[str] = frozenset({"LN9PU5M2YZN5", "KA5HQCLKUVW1", "NN2NGPDNCK23"})
IGNORED_SYNTHETIC_UEIS: frozenset[str] = frozenset({"GSAMIGRATION"})
# Legacy FPDS dummy DUNS placeholders that otherwise collapse unrelated primes into fake EIN_MULTI_UEI buckets.
IGNORED_DUMMY_DUNS: frozenset[str] = frozenset(
    {
        "000000000",
        "000000001",
        "000000002",
        "000000009",
        "000010001",
        "111111111",
        "999999998",
        "999999999",
    }
)
_REDACTED_NAME_RE = re.compile(
    r"^(MISCELLANEOUS FOREIGN|DOMESTIC AWARDEES\s*\(?UNDISCLOSED\)?|FOREIGN AWARDEES\s*\(?UNDISCLOSED\)?|"
    r"MULTIPLE RECIPIENTS|REDACTED|PII\b)",
    re.IGNORECASE,
)
_UEI_LIKE_TOKEN_RE = re.compile(r"^(?=.*[A-Z])(?=.*\d)[A-Z0-9]{12}$")
_DIGITS_ONLY_RE = re.compile(r"^\d+$")
_VALID_ISO_COUNTRY_RE = re.compile(r"^[A-Z]{2,3}$")
_CORP_NOISE_RE = re.compile(r"(,|INC\.?|LLC|LTD|CORP|UNITED NATIONS|\d)", re.IGNORECASE)
_US_COUNTRY_ALIASES: frozenset[str] = frozenset(
    {"US", "USA", "UNITED STATES", "UNITED STATES OF AMERICA", "U.S.A.", "U.S."}
)
_INVALID_COUNTRY_TOKENS: frozenset[str] = frozenset({"", "NAN", "NONE", "NULL", "N/A", "NA", "UNK", "UNKNOWN"})
_UNIV_GOV_RE = re.compile(
    r"\b(UNIVERSITY|COLLEGE|BOARD OF REGENTS|STATE OF |COMMONWEALTH OF |CITY OF |COUNTY OF |"
    r"DEPARTMENT OF |MINISTRY OF |SCHOOL DISTRICT|INSTITUTE OF TECHNOLOGY)\b",
    re.IGNORECASE,
)
_MULTILAT_RE = re.compile(
    r"\b(UNITED NATIONS|WORLD FOOD PROGRAMME|WORLD HEALTH ORGANIZATION|UNICEF|UNHCR|UNDP|FAO|"
    r"INTERNATIONAL BANK FOR RECONSTRUCTION|WORLD BANK|GLOBAL FUND|INTERNATIONAL COMMITTEE OF THE RED CROSS)\b",
    re.IGNORECASE,
)
_FOR_PROFIT_RE = re.compile(
    r"\b(LLC|L L C|LP|L P|LLP|PLLC|CORPORATION|CORP|INC|INCORPORATED|LTD|LIMITED|COMPANY|CO|GROUP|PARTNERS|"
    r"CONSULTING|DELOITTE|CHEMONICS|DAI GLOBAL|TETRA TECH|ABT GLOBAL|ABT ASSOCIATES|PALLADIUM|BECHTEL|"
    r"LOUIS BERGER|BEARINGPOINT|BOOZ ALLEN|KPMG|PRICEWATERHOUSECOOPERS|ACCENTURE)\b",
    re.IGNORECASE,
)

MAX_UEIS_PER_EIN = 3
MAX_EINS_PER_UEI = 1
MAX_EINS_PER_DUNS = 1

CROSSWALK_SCHEMA = pa.schema(
    [
        pa.field("canonical_entity_id", pa.string(), nullable=False),
        pa.field("ein", pa.string(), nullable=True),
        pa.field("duns", pa.string(), nullable=True),
        pa.field("uei", pa.string(), nullable=True),
        pa.field("canonical_name_norm", pa.string(), nullable=False),
        pa.field("entity_class", pa.string(), nullable=False),
        pa.field("source_evidence_json", pa.string(), nullable=False),
    ]
)

CONFLICTS_SCHEMA = pa.schema(
    [
        pa.field("conflict_type", pa.string(), nullable=False),
        pa.field("anchor_id_type", pa.string(), nullable=False),
        pa.field("anchor_id_value", pa.string(), nullable=False),
        pa.field("conflicting_ids_json", pa.string(), nullable=False),
        pa.field("source_tables", pa.list_(pa.string()), nullable=False),
        pa.field("notes", pa.string(), nullable=True),
    ]
)

FUZZY_LINKS_SCHEMA = pa.schema(
    [
        pa.field("left_id_type", pa.string(), nullable=False),
        pa.field("left_id_value", pa.string(), nullable=False),
        pa.field("right_ein", pa.string(), nullable=False),
        pa.field("matched_name_norm", pa.string(), nullable=False),
        pa.field("matched_zip5", pa.string(), nullable=True),
        pa.field("matched_state", pa.string(), nullable=True),
        pa.field("confidence_score", pa.float64(), nullable=False),
        pa.field("is_transitive", pa.bool_(), nullable=False),
        pa.field("match_features_json", pa.string(), nullable=False),
    ]
)


@dataclass(frozen=True)
class CrosswalkSummary:
    """Summary & M2/v1.3a continuity gate metrics for entity resolution."""

    entity_count: int
    conflict_count: int
    fuzzy_link_count: int
    us_501c3_bridging_2022_duns_total: int
    us_501c3_bridging_2022_quarantined: int
    us_501c3_bridging_2022_linked: int
    us_501c3_duns_to_uei_continuity: float
    entity_class_counts: dict[str, int]
    for_profit_bridging_2022_duns_total: int = 0
    for_profit_bridging_2022_linked: int = 0
    for_profit_duns_to_uei_continuity: float = 1.0
    award_2022_span_edges: int = 0
    redacted_bucket_count: int = 0


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _is_redacted(uei: str | None, name_norm: str) -> bool:
    if uei and uei in REDACTED_PLACEHOLDER_UEIS:
        return True
    return bool(name_norm and _REDACTED_NAME_RE.match(name_norm))


def _clean_duns(duns: str | None) -> str | None:
    if not duns:
        return None
    s = str(duns).strip()
    if not s or s in IGNORED_DUMMY_DUNS:
        return None
    if not is_valid_duns(s):
        return None
    return s


def _clean_country(raw: str | None) -> str | None:
    """Normalize country code while rejecting pandas 'NAN' and CSV-shifted corporate strings."""
    if not raw:
        return None
    s = str(raw).strip().upper()
    if s in _INVALID_COUNTRY_TOKENS:
        return None
    if s in _US_COUNTRY_ALIASES:
        return "USA"
    if _VALID_ISO_COUNTRY_RE.match(s):
        return s
    # Accept clean full country names (e.g., GERMANY) while rejecting shifted company names / numbers
    if len(s) <= 24 and not _CORP_NOISE_RE.search(s) and re.fullmatch(r"[A-Z ]+", s):
        return s
    return None


def _is_usable_name(name: str) -> bool:
    """Reject DUNS numbers, valid SAM UEI tokens, and literal 'NAN' placeholders as canonical names."""
    s = name.strip().upper()
    if len(s) < 2 or s in _INVALID_COUNTRY_TOKENS:
        return False
    if _DIGITS_ONLY_RE.match(s):
        return False
    if is_valid_sam_uei(s) or _UEI_LIKE_TOKEN_RE.match(s):
        return False
    return True


def _classify_entity(
    *,
    ein: str | None,
    name_norm: str,
    country_code: str | None,
    irs_form_type: str | None,
    in_fac: bool,
    is_sec_commercial: bool = False,
) -> str:
    if is_sec_commercial:
        return "FOR_PROFIT"
    if _MULTILAT_RE.search(name_norm):
        return "FOREIGN_OR_MULTILATERAL"
    if country_code and country_code not in ("USA", "US", ""):
        return "FOREIGN_OR_MULTILATERAL"
    if irs_form_type in ("990", "990EZ", "990PF", "990O"):
        return "US_501C3"
    if in_fac and ein:
        if classify_org_name_fallback(name_norm) == "UNIVERSITY_OR_GOV" or _UNIV_GOV_RE.search(name_norm):
            return "UNIVERSITY_OR_GOV"
        return "US_501C3"
    # 4-tier RE2-safe academic vs commercial precedence (handles UNIVERSITY RESEARCH CO LLC -> FOR_PROFIT
    # AND EMBRY-RIDDLE AERONAUTICAL UNIVERSITY INC -> UNIVERSITY_OR_GOV cleanly!)
    fallback_cls = classify_org_name_fallback(name_norm)
    if fallback_cls != "UNCLASSIFIED":
        return fallback_cls
    if _UNIV_GOV_RE.search(name_norm):
        return "UNIVERSITY_OR_GOV"
    if _FOR_PROFIT_RE.search(name_norm):
        return "FOR_PROFIT"
    if ein:
        return "US_OTHER_NONPROFIT"
    return "UNCLASSIFIED"


def build_entity_crosswalk(
    *,
    parquet_root: Path | None = None,
    out_dir: Path | None = None,
    write_postgres: bool = True,
    database_url: str = DATABASE_URL,
) -> CrosswalkSummary:
    """Build hard-edge EIN<->DUNS<->UEI crosswalk with conflict quarantine & non-transitive fuzzy links."""
    p_root = parquet_root or PARQUET_DIR
    norm_dir = out_dir or (p_root / "normalized")
    norm_dir.mkdir(parents=True, exist_ok=True)

    fac_ids_path = p_root / "fac" / "fac_entity_identifiers.parquet"
    fac_aud_path = p_root / "fac" / "fac_single_audits.parquet"
    prime_files = list((p_root / "usaspending_prime").rglob("*.parquet"))
    sub_files = list((p_root / "usaspending_subawards").rglob("*.parquet"))
    irs_core_files = list((p_root / "irs990").rglob("irs990_core.parquet"))

    ein_to_ueis: dict[str, set[str]] = defaultdict(set)
    uei_to_eins: dict[str, set[str]] = defaultdict(set)
    duns_to_eins: dict[str, set[str]] = defaultdict(set)
    ein_to_duns: dict[str, set[str]] = defaultdict(set)
    uei_to_duns: dict[str, set[str]] = defaultdict(set)

    id_names: dict[str, str] = {}
    id_name_weights: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    id_countries: dict[str, str] = {}
    id_country_weights: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    id_uei_activity: dict[str, int] = defaultdict(int)
    id_zips: dict[str, str] = {}
    id_states: dict[str, str] = {}
    id_sources: dict[str, set[str]] = defaultdict(set)

    def _obs_name(node_key: str, raw_name: str, weight: int = 1) -> None:
        s = raw_name.strip()
        if not s:
            return
        if _is_usable_name(s):
            id_name_weights[node_key][s] += max(1, weight)
            id_names.setdefault(node_key, s)
        elif node_key not in id_names:
            id_names[node_key] = s

    def _obs_country(node_key: str, raw_country: str | None, weight: int = 1) -> None:
        c = _clean_country(raw_country)
        if not c:
            return
        id_country_weights[node_key][c] += max(1, weight)
        id_countries.setdefault(node_key, c)
    fac_eins_all: set[str] = set()
    fac_foreign_eins_pre2022: set[str] = set()
    fac_foreign_eins_post2022: set[str] = set()
    irs_ein_form_type: dict[str, str] = {}
    irs_name_zip_to_eins: dict[tuple[str, str], set[str]] = defaultdict(set)
    irs_name_state_to_eins: dict[tuple[str, str], set[str]] = defaultdict(set)

    duns_to_ueis: dict[str, set[str]] = defaultdict(set)
    redacted_buckets: dict[str, dict[str, Any]] = {}
    prime_duns_pre2022: set[str] = set()
    prime_duns_post2022: set[str] = set()
    prime_uei_post2022: set[str] = set()
    award_2022_span_edges = 0

    def _record_redacted(uei: str | None, duns: str | None, name_s: str, src_tag: str) -> None:
        key = f"redacted:{uei or duns or name_s[:40]}"
        entry = redacted_buckets.setdefault(
            key,
            {"uei": uei, "duns": duns, "name_norm": name_s or (uei or "REDACTED_AGGREGATE_BUCKET"), "sources": set()},
        )
        entry["sources"].add(src_tag)

    with memory_duckdb() as conn:
        # 1. Load FAC foreign-assistance EINs (only scope crosswalk to foreign-assistance cohort + USAspending recipients)
        foreign_fac_eins: set[str] = set()
        if fac_aud_path.exists():
            esc = str(fac_aud_path).replace("'", "''")
            rows = conn.execute(
                f"""
                SELECT
                    auditee_ein,
                    MIN(audit_year) AS min_yr,
                    MAX(audit_year) AS max_yr
                FROM read_parquet('{esc}')
                WHERE auditee_ein IS NOT NULL
                  AND (cfda_number LIKE '98.%' OR cfda_number LIKE '19.%' OR cfda_number LIKE '77.%')
                GROUP BY auditee_ein
                """
            ).fetchall()
            for ein, min_yr, max_yr in rows:
                foreign_fac_eins.add(str(ein))
                if min_yr is not None and int(min_yr) <= 2021:
                    fac_foreign_eins_pre2022.add(str(ein))
                if max_yr is not None and int(max_yr) >= 2022:
                    fac_foreign_eins_post2022.add(str(ein))

        # 2. Load FAC identifier observations for all foreign-assistance EINs (full 28-year history!)
        if fac_ids_path.exists() and foreign_fac_eins:
            esc = str(fac_ids_path).replace("'", "''")
            conn.register("_foreign_eins", pa.table({"ein": sorted(foreign_fac_eins)}))
            rows = conn.execute(
                f"""
                SELECT
                    i.auditee_ein,
                    i.auditee_duns,
                    i.auditee_uei,
                    i.auditee_name_norm,
                    i.auditee_state,
                    i.auditee_zip5,
                    i.source_era
                FROM read_parquet('{esc}') i
                SEMI JOIN _foreign_eins f ON i.auditee_ein = f.ein
                """
            ).fetchall()
            fac_additional_uei_edges: list[tuple[str, str, str]] = []
            for ein, duns, uei, name_norm, state, zip5, src in rows:
                if uei in IGNORED_SYNTHETIC_UEIS:
                    uei = None
                duns = _clean_duns(duns)
                name_s = str(name_norm or "").strip()
                if _is_redacted(uei, name_s):
                    continue
                if ein:
                    fac_eins_all.add(ein)
                    if name_s:
                        _obs_name(f"ein:{ein}", name_s, weight=5)
                    if state:
                        id_states.setdefault(f"ein:{ein}", state)
                    if zip5:
                        id_zips.setdefault(f"ein:{ein}", zip5)
                    id_sources[f"ein:{ein}"].add(f"FAC:{src}")
                if ein and uei:
                    if src == "GSA_ADDITIONAL_UEI":
                        fac_additional_uei_edges.append((str(ein), str(uei), name_s))
                    else:
                        ein_to_ueis[ein].add(uei)
                        uei_to_eins[uei].add(ein)
                        id_sources[f"uei:{uei}"].add(f"FAC:{src}")
                        if name_s:
                            _obs_name(f"uei:{uei}", name_s, weight=5)
                if ein and duns:
                    ein_to_duns[ein].add(duns)
                    duns_to_eins[duns].add(ein)
                    id_sources[f"duns:{duns}"].add(f"FAC:{src}")
                if uei and duns:
                    uei_to_duns[uei].add(duns)

        # 3. Load USAspending Prime & Sub-Award recipients (UEI / DUNS / name / country / zip / state + 2022 cutover spans)
        if prime_files:
            esc = str(p_root / "usaspending_prime" / "**" / "*.parquet").replace("'", "''")
            prime_cols = {
                r[0] for r in conn.execute(f"DESCRIBE SELECT * FROM read_parquet('{esc}', union_by_name=true)").fetchall()
            }
            fy_expr = (
                "CAST(fiscal_year AS INTEGER)"
                if "fiscal_year" in prime_cols
                else ("TRY_CAST(fy AS INTEGER)" if "fy" in prime_cols else "CAST(NULL AS INTEGER)")
            )
            rows = conn.execute(
                f"""
                SELECT
                    recipient_uei,
                    recipient_duns,
                    recipient_name_norm,
                    recipient_country_code,
                    MAX(recipient_state_code) AS recipient_state_code,
                    MAX(recipient_zip5) AS recipient_zip5,
                    MIN({fy_expr}) AS min_fy,
                    MAX({fy_expr}) AS max_fy,
                    COUNT(*) AS row_cnt
                FROM read_parquet('{esc}', union_by_name=true)
                WHERE recipient_uei IS NOT NULL OR recipient_duns IS NOT NULL
                GROUP BY recipient_uei, recipient_duns, recipient_name_norm, recipient_country_code
                """
            ).fetchall()
            for uei, duns, name_norm, country, state, zip5, min_fy, max_fy, row_cnt in rows:
                duns = _clean_duns(duns)
                name_s = str(name_norm or "").strip()
                w = int(row_cnt or 1) * 10
                if _is_redacted(uei, name_s):
                    _record_redacted(uei, duns, name_s, "USASPENDING_PRIME")
                    continue
                if uei:
                    k = f"uei:{uei}"
                    id_uei_activity[uei] += int(row_cnt or 1) * 10
                    if name_s:
                        _obs_name(k, name_s, weight=w)
                    if country:
                        _obs_country(k, country, weight=w)
                    if state:
                        id_states.setdefault(k, state)
                    if zip5 and len(zip5) == 5:
                        id_zips.setdefault(k, zip5)
                    id_sources[k].add("USASPENDING_PRIME")
                    if max_fy is not None and int(max_fy) >= 2022:
                        prime_uei_post2022.add(uei)
                if duns:
                    k = f"duns:{duns}"
                    if name_s:
                        _obs_name(k, name_s, weight=w)
                    if country:
                        _obs_country(k, country, weight=w)
                    if state:
                        id_states.setdefault(k, state)
                    if zip5 and len(zip5) == 5:
                        id_zips.setdefault(k, zip5)
                    id_sources[k].add("USASPENDING_PRIME")
                    if min_fy is not None and int(min_fy) <= 2021:
                        prime_duns_pre2022.add(duns)
                    if max_fy is not None and int(max_fy) >= 2022:
                        prime_duns_post2022.add(duns)
                if uei and duns:
                    uei_to_duns[uei].add(duns)
                    duns_to_ueis[duns].add(uei)

            # 3b. Mine dual-populated parent (recipient_parent_uei, recipient_parent_duns) pairs
            if "recipient_parent_uei" in prime_cols and "recipient_parent_duns" in prime_cols:
                p_pairs = conn.execute(
                    f"""
                    SELECT DISTINCT recipient_parent_uei, recipient_parent_duns, recipient_parent_name_norm
                    FROM read_parquet('{esc}', union_by_name=true)
                    WHERE recipient_parent_uei IS NOT NULL AND recipient_parent_duns IS NOT NULL
                    """
                ).fetchall()
                for puei, pduns, pname in p_pairs:
                    pduns = _clean_duns(pduns)
                    pn = str(pname or "").strip()
                    if not pduns or _is_redacted(puei, pn) or puei in IGNORED_SYNTHETIC_UEIS:
                        continue
                    id_sources[f"uei:{puei}"].add("USASPENDING_PARENT_PAIR")
                    id_sources[f"duns:{pduns}"].add("USASPENDING_PARENT_PAIR")
                    if pn:
                        _obs_name(f"uei:{puei}", pn, weight=2)
                        _obs_name(f"duns:{pduns}", pn, weight=2)
                    uei_to_duns[puei].add(pduns)
                    duns_to_ueis[pduns].add(puei)

            # 3c. Mine non-novated multi-year generated_unique_award_id lifecycles crossing the 2022-04-04 DUNS->UEI cutover
            if "generated_unique_award_id" in prime_cols and "action_date" in prime_cols:
                act_guard = (
                    "AND SUM(CASE WHEN upper(COALESCE(action_type_code, '')) IN ('P', 'N') THEN 1 ELSE 0 END) = 0"
                    if "action_type_code" in prime_cols
                    else ""
                )
                span_rows = conn.execute(
                    f"""
                    SELECT
                        generated_unique_award_id,
                        MIN(CASE WHEN action_date < '2022-04-04' THEN recipient_duns END) AS pre_duns,
                        MIN(CASE WHEN action_date >= '2022-04-04' THEN recipient_uei END) AS post_uei,
                        MAX(recipient_name_norm) AS nm
                    FROM read_parquet('{esc}', union_by_name=true)
                    WHERE generated_unique_award_id IS NOT NULL
                      AND action_date IS NOT NULL
                    GROUP BY generated_unique_award_id
                    HAVING COUNT(DISTINCT CASE WHEN action_date < '2022-04-04' THEN recipient_duns END) = 1
                       AND COUNT(DISTINCT CASE WHEN action_date >= '2022-04-04' THEN recipient_uei END) = 1
                       {act_guard}
                    """
                ).fetchall()
            else:
                span_rows = []
            for _awd, pre_duns, post_uei, nm in span_rows:
                pre_duns = _clean_duns(pre_duns)
                nm_s = str(nm or "").strip()
                if not (pre_duns and post_uei) or post_uei in IGNORED_SYNTHETIC_UEIS or _is_redacted(post_uei, nm_s):
                    continue
                if pre_duns not in uei_to_duns.get(post_uei, set()):
                    award_2022_span_edges += 1
                uei_to_duns[post_uei].add(pre_duns)
                duns_to_ueis[pre_duns].add(post_uei)
                id_sources[f"uei:{post_uei}"].add("USASPENDING_AWARD_2022_SPAN")
                id_sources[f"duns:{pre_duns}"].add("USASPENDING_AWARD_2022_SPAN")

        if sub_files:
            esc = str(p_root / "usaspending_subawards" / "**" / "*.parquet").replace("'", "''")
            rows = conn.execute(
                f"""
                SELECT
                    subawardee_uei,
                    subawardee_duns,
                    subawardee_name_norm,
                    subawardee_country_code,
                    MAX(subawardee_state_code) AS subawardee_state_code,
                    MAX(subawardee_zip5) AS subawardee_zip5,
                    COUNT(*) AS row_cnt
                FROM read_parquet('{esc}', union_by_name=true)
                WHERE subawardee_uei IS NOT NULL OR subawardee_duns IS NOT NULL
                GROUP BY 1, 2, 3, 4
                """
            ).fetchall()
            for uei, duns, name_norm, country, state, zip5, row_cnt in rows:
                duns = _clean_duns(duns)
                name_s = str(name_norm or "").strip()
                w = int(row_cnt or 1)
                if _is_redacted(uei, name_s):
                    _record_redacted(uei, duns, name_s, "USASPENDING_SUBAWARD")
                    continue
                if uei:
                    k = f"uei:{uei}"
                    id_uei_activity[uei] += w
                    if name_s:
                        _obs_name(k, name_s, weight=w)
                    if country:
                        _obs_country(k, country, weight=w)
                    if state:
                        id_states.setdefault(k, state)
                    if zip5 and len(zip5) == 5:
                        id_zips.setdefault(k, zip5)
                    id_sources[k].add("USASPENDING_SUBAWARD")
                if duns:
                    k = f"duns:{duns}"
                    if name_s:
                        _obs_name(k, name_s, weight=w)
                    id_sources[k].add("USASPENDING_SUBAWARD")
                if uei and duns:
                    uei_to_duns[uei].add(duns)
                    duns_to_ueis[duns].add(uei)

        # 4. Load IRS 990 core for form_type classification & non-transitive Tier-2 fuzzy links
        if irs_core_files:
            esc = str(p_root / "irs990" / "**" / "irs990_core.parquet").replace("'", "''")
            rows = conn.execute(
                f"""
                SELECT DISTINCT
                    ein,
                    name_norm,
                    zip5,
                    state,
                    form_type
                FROM read_parquet('{esc}', union_by_name=true)
                WHERE ein IS NOT NULL
                """
            ).fetchall()
            for ein, name_norm, zip5, state, form_type in rows:
                if form_type:
                    irs_ein_form_type.setdefault(str(ein), str(form_type))
                name_s = str(name_norm or "").strip()
                if name_s and len(name_s) >= 4:
                    if zip5 and len(str(zip5)) == 5:
                        irs_name_zip_to_eins[(name_s, str(zip5))].add(str(ein))
                    if state and len(str(state)) == 2:
                        irs_name_state_to_eins[(name_s, str(state))].add(str(ein))

        # 4a2. Resolve deferred FAC GSA_ADDITIONAL_UEI edges without collapsing spun-out standalone BMF 501(c)(3)s
        #      (e.g., Aceli Africa Inc UEI GDCKCNEXCWH9 -> own EIN 84-3344516 rather than umbrella GDI 14-1945286!)
        bmf_p = p_root / "irs_eo_bmf.parquet"
        bmf_name_state_to_eins: dict[tuple[str, str], set[str]] = defaultdict(set)
        if bmf_p.exists() and "fac_additional_uei_edges" in locals() and fac_additional_uei_edges:
            for bein, bnm, bst in conn.execute(
                f"""
                SELECT LPAD(REGEXP_REPLACE(COALESCE(ein, ''), '[^0-9]', '', 'g'), 9, '0'),
                       TRIM(UPPER(COALESCE(name_norm, ''))),
                       TRIM(UPPER(COALESCE(state, '')))
                FROM read_parquet('{str(bmf_p).replace(chr(39), chr(39)*2)}')
                WHERE ein IS NOT NULL AND LENGTH(TRIM(COALESCE(name_norm, ''))) >= 4 AND LENGTH(TRIM(COALESCE(state, ''))) = 2
                """
            ).fetchall():
                bmf_name_state_to_eins[(str(bnm), str(bst))].add(str(bein))
        if "fac_additional_uei_edges" in locals():
            for parent_ein, add_uei, fac_nm in fac_additional_uei_edges:
                u_key = f"uei:{add_uei}"
                u_names = id_name_weights.get(u_key) or {}
                dom_u_nm = max(u_names.items(), key=lambda kv: kv[1])[0].upper() if u_names else ""
                u_st = str(id_states.get(u_key) or "").upper()
                own_cands = set()
                if dom_u_nm and u_st:
                    own_cands |= bmf_name_state_to_eins.get((dom_u_nm, u_st), set())
                    own_cands |= irs_name_state_to_eins.get((dom_u_nm, u_st), set())
                    # Also strip trailing INC/INCORPORATED for exact match against BMF name_norm
                    dom_clean = re.sub(r"\b(INC|INCORPORATED|LLC|CORP|CORPORATION)\b", "", dom_u_nm).strip()
                    if dom_clean and dom_clean != dom_u_nm:
                        own_cands |= bmf_name_state_to_eins.get((dom_clean, u_st), set())
                        own_cands |= bmf_name_state_to_eins.get((f"{dom_clean} INC", u_st), set())
                        own_cands |= irs_name_state_to_eins.get((dom_clean, u_st), set())
                distinct_own = [e for e in sorted(own_cands) if e != parent_ein]
                if len(distinct_own) == 1:
                    own_ein = distinct_own[0]
                    ein_to_ueis[own_ein].add(add_uei)
                    uei_to_eins[add_uei].add(own_ein)
                    id_sources[u_key].add("BMF_STANDALONE_OVERRIDE_GSA_ADDITIONAL_UEI")
                    id_sources[f"ein:{own_ein}"].add("BMF_STANDALONE_OVERRIDE_GSA_ADDITIONAL_UEI")
                    if dom_u_nm:
                        _obs_name(f"ein:{own_ein}", dom_u_nm, weight=10)
                else:
                    ein_to_ueis[parent_ein].add(add_uei)
                    uei_to_eins[add_uei].add(parent_ein)
                    id_sources[u_key].add("FAC:GSA_ADDITIONAL_UEI")
                    if fac_nm:
                        _obs_name(u_key, fac_nm, weight=5)

        # 4b. Load SEC EDGAR hard CIK<->EIN + local Tier-1 index + Exhibit 21 subsidiaries + DOL Form 5500 (v1.3b/v1.4)
        sec_ent_p = p_root / "sec_edgar" / "sec_prime_entities.parquet"
        sec_idx_p = p_root / "sec_edgar" / "sec_cik_ein_index.parquet"
        sec_ex21_p = p_root / "sec_edgar" / "sec_exhibit21_subsidiaries.parquet"
        dol_erisa_p = p_root / "dol_form5500" / "forprofit_erisa_annual.parquet"
        sec_commercial_eins: set[str] = set()
        sec_ein_to_cik_ticker: dict[str, tuple[str, str, str]] = {}
        sec_name_to_cik_ein: dict[str, tuple[str, str | None, str, str, str]] = {}
        dol_name_zip_to_eins: dict[tuple[str, str], set[str]] = defaultdict(set)
        dol_name_to_eins: dict[str, set[str]] = defaultdict(set)

        if sec_ent_p.exists():
            for cik, ein, ticker, ename_norm in conn.execute(
                f"SELECT cik, ein, ticker, entity_name_norm FROM read_parquet('{str(sec_ent_p).replace(chr(39), chr(39)*2)}')"
            ).fetchall():
                if ein:
                    sec_commercial_eins.add(str(ein))
                    sec_ein_to_cik_ticker[str(ein)] = (str(cik), str(ticker or ""), str(ename_norm or ""))
                if ename_norm:
                    sec_name_to_cik_ein[str(ename_norm)] = (
                        str(cik),
                        str(ein) if ein else None,
                        str(ticker or ""),
                        str(ename_norm),
                        "SEC_SUBMISSIONS_PARENT",
                    )
        if sec_idx_p.exists():
            # Full-market Tier-1 CIK<->EIN index (44k+ operating SEC registrants); strictly exclude IRS 990 EINs!
            for cik, ein, ticker, ename_norm in conn.execute(
                f"""
                SELECT cik, ein, primary_ticker, entity_name_norm
                FROM read_parquet('{str(sec_idx_p).replace(chr(39), chr(39)*2)}')
                WHERE length(COALESCE(entity_name_norm, '')) >= 6
                """
            ).fetchall():
                if ein and str(ein) not in irs_ein_form_type:
                    sec_commercial_eins.add(str(ein))
                    sec_ein_to_cik_ticker.setdefault(str(ein), (str(cik), str(ticker or ""), str(ename_norm or "")))
                if ename_norm:
                    sec_name_to_cik_ein.setdefault(
                        str(ename_norm),
                        (
                            str(cik),
                            str(ein) if (ein and str(ein) not in irs_ein_form_type) else None,
                            str(ticker or ""),
                            str(ename_norm),
                            "SEC_LOCAL_CIK_EIN_INDEX",
                        ),
                    )
        if sec_ex21_p.exists():
            for pcik, pein, ptkr, pnm, snm in conn.execute(
                f"SELECT parent_cik, parent_ein, parent_ticker, parent_name_norm, subsidiary_name_norm FROM read_parquet('{str(sec_ex21_p).replace(chr(39), chr(39)*2)}')"
            ).fetchall():
                if snm and len(str(snm)) >= 5:
                    sec_name_to_cik_ein.setdefault(
                        str(snm),
                        (str(pcik), str(pein) if pein else None, str(ptkr or ""), str(pnm or ""), "SEC_EXHIBIT21_SUBSIDIARY"),
                    )
        if dol_erisa_p.exists():
            for dein, dnm, dz5 in conn.execute(
                f"SELECT DISTINCT spons_dfe_ein, sponsor_name_norm, sponsor_zip5 FROM read_parquet('{str(dol_erisa_p).replace(chr(39), chr(39)*2)}') WHERE spons_dfe_ein IS NOT NULL"
            ).fetchall():
                dnm_s = str(dnm or "").strip()
                if dnm_s and len(dnm_s) >= 4:
                    dol_name_to_eins[dnm_s].add(str(dein))
                    if dz5 and len(str(dz5)) == 5:
                        dol_name_zip_to_eins[(dnm_s, str(dz5))].add(str(dein))

    # --- Step A: Cardinality Circuit Breaker (quarantine before union-find!) ---
    conflicts: list[dict[str, Any]] = []
    quarantined_eins: set[str] = set()
    quarantined_ueis: set[str] = set()
    quarantined_duns: set[str] = set()

    for ein, ueis in sorted(ein_to_ueis.items()):
        if len(ueis) > MAX_UEIS_PER_EIN:
            quarantined_eins.add(ein)
            conflicts.append(
                {
                    "conflict_type": "EIN_MULTI_UEI",
                    "anchor_id_type": "EIN",
                    "anchor_id_value": ein,
                    "conflicting_ids_json": json.dumps(sorted(ueis)),
                    "source_tables": ["fac_entity_identifiers"],
                    "notes": f"EIN linked to {len(ueis)} UEIs (> {MAX_UEIS_PER_EIN}); quarantined.",
                }
            )

    for uei, eins in sorted(uei_to_eins.items()):
        if len(eins) > MAX_EINS_PER_UEI:
            quarantined_ueis.add(uei)
            conflicts.append(
                {
                    "conflict_type": "UEI_MULTI_EIN",
                    "anchor_id_type": "UEI",
                    "anchor_id_value": uei,
                    "conflicting_ids_json": json.dumps(sorted(eins)),
                    "source_tables": ["fac_entity_identifiers"],
                    "notes": f"UEI linked to {len(eins)} EINs (> {MAX_EINS_PER_UEI}); quarantined.",
                }
            )

    for duns, eins in sorted(duns_to_eins.items()):
        if len(eins) > MAX_EINS_PER_DUNS:
            quarantined_duns.add(duns)
            conflicts.append(
                {
                    "conflict_type": "DUNS_MULTI_EIN",
                    "anchor_id_type": "DUNS",
                    "anchor_id_value": duns,
                    "conflicting_ids_json": json.dumps(sorted(eins)),
                    "source_tables": ["fac_entity_identifiers"],
                    "notes": f"DUNS linked to {len(eins)} EINs (> {MAX_EINS_PER_DUNS}); quarantined.",
                }
            )

    # Guard against noisy non-FAC DUNS -> >2 distinct UEIs bridging distinct contractors
    for duns, ueis in sorted(duns_to_ueis.items()):
        if len(ueis) > 2 and duns not in quarantined_duns:
            quarantined_duns.add(duns)
            conflicts.append(
                {
                    "conflict_type": "EIN_MULTI_UEI",
                    "anchor_id_type": "DUNS",
                    "anchor_id_value": duns,
                    "conflicting_ids_json": json.dumps(sorted(ueis)),
                    "source_tables": ["usaspending_prime"],
                    "notes": f"DUNS linked to {len(ueis)} distinct UEIs (> 2); quarantined from non-FAC DUNS<->UEI merge.",
                }
            )

    # --- Step B: Hard-Edge Connected Components (EIN <-> DUNS <-> UEI ONLY!) ---
    uf = _UnionFind()
    all_nodes: set[str] = set(id_sources.keys())
    for n in all_nodes:
        uf.find(n)

    for ein, ueis in ein_to_ueis.items():
        if ein in quarantined_eins:
            continue
        for uei in ueis:
            if uei in quarantined_ueis:
                continue
            uf.union(f"ein:{ein}", f"uei:{uei}")

    for ein, duns_set in ein_to_duns.items():
        if ein in quarantined_eins:
            continue
        for duns in duns_set:
            if duns in quarantined_duns:
                continue
            uf.union(f"ein:{ein}", f"duns:{duns}")

    for uei, duns_set in uei_to_duns.items():
        if uei in quarantined_ueis:
            continue
        for duns in duns_set:
            if duns in quarantined_duns:
                continue
            # Guard against bridging two different EINs indirectly via a shared DUNS.
            u_eins = uei_to_eins.get(uei, set())
            d_eins = duns_to_eins.get(duns, set())
            if u_eins and d_eins and u_eins != d_eins:
                continue
            uf.union(f"uei:{uei}", f"duns:{duns}")

    components: dict[str, list[str]] = defaultdict(list)
    for node in sorted(all_nodes):
        components[uf.find(node)].append(node)

    crosswalk_rows: list[dict[str, Any]] = []
    used_eins: set[str] = set()
    used_ueis: set[str] = set()
    resolved_uei_has_ein: set[str] = set()
    resolved_duns_has_ein: set[str] = set()
    class_counts: dict[str, int] = defaultdict(int)

    # Track per-EIN continuity for M2 gate (pre-2022 DUNS -> post-2022 UEI).
    ein_bridged_duns_to_uei: set[str] = set()

    def _best_name_for_members(m_list: list[str], fallback: str) -> tuple[str, list[str]]:
        agg: dict[str, int] = defaultdict(int)
        for m in m_list:
            for nm, w in id_name_weights.get(m, {}).items():
                agg[nm] += w
        if agg:
            ordered = [nm for nm, _w in sorted(agg.items(), key=lambda kv: (-kv[1], kv[0]))]
            return ordered[0], ordered
        raw_cands = [id_names[m] for m in m_list if m in id_names and id_names[m] and _is_usable_name(id_names[m])]
        if raw_cands:
            return raw_cands[0], raw_cands
        return fallback, []

    def _best_country_for_members(m_list: list[str]) -> str | None:
        agg: dict[str, int] = defaultdict(int)
        for m in m_list:
            for ctry, w in id_country_weights.get(m, {}).items():
                agg[ctry] += w
        if agg:
            return sorted(agg.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        return None

    for root_key, members in sorted(components.items()):
        eins = sorted(m.split(":", 1)[1] for m in members if m.startswith("ein:"))
        ueis = sorted(
            (m.split(":", 1)[1] for m in members if m.startswith("uei:")),
            key=lambda u: (-id_uei_activity.get(u, 0), u),
        )
        duns_list = sorted(m.split(":", 1)[1] for m in members if m.startswith("duns:"))

        # Post-union sanity guard: never merge >1 EIN into one component, BUT preserve every active
        # award UEI as an unmerged singleton with quarantined EIN link status instead of dropping it!
        if len(eins) > 1:
            conflicts.append(
                {
                    "conflict_type": "EIN_MULTI_UEI",
                    "anchor_id_type": "COMPONENT",
                    "anchor_id_value": root_key,
                    "conflicting_ids_json": json.dumps({"eins": eins, "ueis": ueis, "duns": duns_list}),
                    "source_tables": ["entity_crosswalk_guard"],
                    "notes": "Transitive multi-EIN merge blocked; active UEIs preserved as singletons with QUARANTINED_MULTI_UEI EIN status.",
                }
            )
            for u in ueis:
                if u in used_ueis:
                    continue
                used_ueis.add(u)
                u_key = f"uei:{u}"
                cname, _ = _best_name_for_members([u_key], u)
                ctry = _best_country_for_members([u_key])
                e_cls = _classify_entity(
                    ein=None,
                    name_norm=cname,
                    country_code=ctry,
                    irs_form_type=None,
                    in_fac=False,
                    is_sec_commercial=(cname in sec_name_to_cik_ein),
                )
                class_counts[e_cls] += 1
                ev = {
                    "sources": sorted(id_sources.get(u_key, set())),
                    "all_ueis": [u],
                    "all_duns": sorted(uei_to_duns.get(u, set())),
                    "country": ctry,
                    "ein_link_status": "QUARANTINED_MULTI_UEI",
                    "quarantined_candidate_eins": eins,
                }
                crosswalk_rows.append(
                    {
                        "canonical_entity_id": str(uuid.uuid5(_ENTITY_NS, f"uei:{u}")),
                        "ein": None,
                        "duns": None,
                        "uei": u,
                        "canonical_name_norm": cname,
                        "entity_class": e_cls,
                        "source_evidence_json": json.dumps(ev, separators=(",", ":")),
                    }
                )
            continue

        primary_ein = eins[0] if eins else None
        primary_uei = ueis[0] if ueis else None
        primary_duns = duns_list[0] if duns_list else None

        if primary_ein and primary_ein in used_eins:
            continue
        if primary_uei and primary_uei in used_ueis:
            primary_uei = next((u for u in ueis if u not in used_ueis), None)

        if primary_ein:
            used_eins.add(primary_ein)
        if primary_uei:
            used_ueis.add(primary_uei)

        if primary_ein and ueis:
            for u in ueis:
                resolved_uei_has_ein.add(u)
        if primary_ein and duns_list:
            for d in duns_list:
                resolved_duns_has_ein.add(d)
        if primary_ein and ueis and duns_list:
            ein_bridged_duns_to_uei.add(primary_ein)

        # Pick best weighted name/country/evidence across component members (rejecting UEI/DUNS garbage & CSV shifts).
        canonical_name, name_candidates = _best_name_for_members(
            members, primary_ein or primary_uei or primary_duns or "UNKNOWN"
        )
        country = _best_country_for_members(members)
        zips_comp = [id_zips[m] for m in members if m in id_zips and id_zips[m]]
        comp_zip5 = zips_comp[0] if zips_comp else None
        sources = sorted({s for m in members for s in id_sources.get(m, set())})

        # Three-way UEI <-> EIN <-> CIK & DOL ERISA bridge for FOR_PROFIT primes (strictly 1-to-1, non-990)
        sec_match = None
        if primary_ein and primary_ein in sec_ein_to_cik_ticker:
            scik, stkr, spnm = sec_ein_to_cik_ticker[primary_ein]
            sec_match = (scik, primary_ein, stkr, spnm, "SEC_HARD_EIN")
        else:
            for cand_nm in name_candidates:
                if cand_nm in sec_name_to_cik_ein:
                    sec_match = sec_name_to_cik_ein[cand_nm]
                    break
        dol_ein_match: str | None = None
        if primary_ein is None and (country in (None, "USA", "US", "")):
            for cand_nm in name_candidates:
                if comp_zip5 and len(dol_name_zip_to_eins.get((cand_nm, comp_zip5), set())) == 1:
                    cand_e = next(iter(dol_name_zip_to_eins[(cand_nm, comp_zip5)]))
                    if cand_e not in irs_ein_form_type and cand_e not in used_eins:
                        dol_ein_match = cand_e
                        break
                elif len(dol_name_to_eins.get(cand_nm, set())) == 1:
                    cand_e = next(iter(dol_name_to_eins[cand_nm]))
                    if cand_e not in irs_ein_form_type and cand_e not in used_eins:
                        dol_ein_match = cand_e
                        break
            if dol_ein_match:
                primary_ein = dol_ein_match
                used_eins.add(primary_ein)
                sources = sorted(set(sources) | {"DOL_FORM5500_BRIDGE"})
            elif sec_match and sec_match[1] and sec_match[1] not in irs_ein_form_type and sec_match[1] not in used_eins:
                if sec_match[4] == "SEC_SUBMISSIONS_PARENT":
                    primary_ein = sec_match[1]
                    used_eins.add(primary_ein)
                    sources = sorted(set(sources) | {"SEC_SUBMISSIONS_EIN_BRIDGE"})

        is_sec_comm = bool(
            (primary_ein and primary_ein in sec_commercial_eins)
            or sec_match is not None
        )
        e_class = _classify_entity(
            ein=primary_ein,
            name_norm=canonical_name,
            country_code=country,
            irs_form_type=irs_ein_form_type.get(primary_ein) if primary_ein else None,
            in_fac=(primary_ein in fac_eins_all) if primary_ein else False,
            is_sec_commercial=is_sec_comm,
        )
        class_counts[e_class] += 1

        anchor = f"ein:{primary_ein}" if primary_ein else (f"uei:{primary_uei}" if primary_uei else f"duns:{primary_duns}")
        entity_id = str(uuid.uuid5(_ENTITY_NS, anchor))
        evidence: dict[str, Any] = {
            "sources": sources,
            "all_ueis": ueis,
            "all_duns": duns_list,
            "country": country,
        }
        if sec_match is not None:
            evidence["sec_cik"] = sec_match[0]
            evidence["sec_ticker"] = sec_match[2]
            evidence["sec_parent_name"] = sec_match[3]
            evidence["sec_bridge_method"] = sec_match[4]
        if dol_ein_match is not None:
            evidence["dol_erisa_ein"] = dol_ein_match
        crosswalk_rows.append(
            {
                "canonical_entity_id": entity_id,
                "ein": primary_ein,
                "duns": primary_duns,
                "uei": primary_uei,
                "canonical_name_norm": canonical_name,
                "entity_class": e_class,
                "source_evidence_json": json.dumps(evidence, separators=(",", ":")),
            }
        )

    # --- Step B2: Emit quarantined non-merged REDACTED_AGGREGATE_BUCKET singletons ---
    for rkey, rmeta in sorted(redacted_buckets.items()):
        entity_id = str(uuid.uuid5(_ENTITY_NS, rkey))
        class_counts["REDACTED_AGGREGATE_BUCKET"] += 1
        crosswalk_rows.append(
            {
                "canonical_entity_id": entity_id,
                "ein": None,
                "duns": rmeta["duns"],
                "uei": rmeta["uei"],
                "canonical_name_norm": rmeta["name_norm"],
                "entity_class": "REDACTED_AGGREGATE_BUCKET",
                "source_evidence_json": json.dumps(
                    {"sources": sorted(rmeta["sources"]), "quarantined_redacted_bucket": True},
                    separators=(",", ":"),
                ),
            }
        )

    # --- Step C: Non-Transitive Tier-2 Fuzzy Links (UEI/DUNS without hard EIN -> IRS 990 EIN) ---
    fuzzy_rows: list[dict[str, Any]] = []
    seen_fuzzy: set[tuple[str, str, str]] = set()
    for node in sorted(all_nodes):
        if not (node.startswith("uei:") or node.startswith("duns:")):
            continue
        id_type, id_val = node.split(":", 1)
        id_type_up = id_type.upper()
        if id_type_up == "UEI" and id_val in resolved_uei_has_ein:
            continue
        if id_type_up == "DUNS" and id_val in resolved_duns_has_ein:
            continue
        name_s = id_names.get(node, "")
        if not name_s or len(name_s) < 4:
            continue
        zip5 = id_zips.get(node)
        state = id_states.get(node)

        candidates: list[tuple[str, float, str]] = []
        if zip5 and (name_s, zip5) in irs_name_zip_to_eins:
            eins_hit = irs_name_zip_to_eins[(name_s, zip5)]
            if len(eins_hit) == 1:
                candidates.append((next(iter(eins_hit)), 0.95, "exact_name_zip5_unique"))
        elif state and (name_s, state) in irs_name_state_to_eins:
            eins_hit = irs_name_state_to_eins[(name_s, state)]
            if len(eins_hit) == 1:
                candidates.append((next(iter(eins_hit)), 0.85, "exact_name_state_unique"))

        for right_ein, score, rule in candidates:
            key = (id_type_up, id_val, right_ein)
            if key in seen_fuzzy:
                continue
            seen_fuzzy.add(key)
            fuzzy_rows.append(
                {
                    "left_id_type": id_type_up,
                    "left_id_value": id_val,
                    "right_ein": right_ein,
                    "matched_name_norm": name_s,
                    "matched_zip5": zip5,
                    "matched_state": state,
                    "confidence_score": score,
                    "is_transitive": False,
                    "match_features_json": json.dumps({"rule": rule}),
                }
            )

    # Write Parquet snapshots under data/parquet/normalized/
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(crosswalk_rows, schema=CROSSWALK_SCHEMA),
        dest_path=norm_dir / "entity_crosswalk.parquet",
        order_by="canonical_entity_id",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(conflicts, schema=CONFLICTS_SCHEMA),
        dest_path=norm_dir / "entity_id_conflicts.parquet",
        order_by="conflict_type, anchor_id_value",
    )
    write_arrow_sorted_zstd_parquet(
        pa.Table.from_pylist(fuzzy_rows, schema=FUZZY_LINKS_SCHEMA),
        dest_path=norm_dir / "entity_fuzzy_links.parquet",
        order_by="left_id_type, left_id_value, right_ein",
    )

    # Upsert cleanly into PostgreSQL mutable state tables (preserving FKs from suspect_packets / dark_edge_queue).
    if write_postgres and database_url:
        with psycopg.connect(database_url) as pg:
            with pg.cursor() as cur:
                cur.execute("TRUNCATE TABLE entity_fuzzy_links, entity_id_conflicts CASCADE")
                cur.execute("CREATE TEMP TABLE _active_cw_ids (canonical_entity_id UUID PRIMARY KEY) ON COMMIT DROP")
                cur.executemany(
                    "INSERT INTO _active_cw_ids (canonical_entity_id) VALUES (%s) ON CONFLICT DO NOTHING",
                    [(r["canonical_entity_id"],) for r in crosswalk_rows],
                )
                # Clear nullable natural-key columns first so swapped/merged DUNS<->UEI IDs never trip unique indexes.
                cur.execute("UPDATE entity_crosswalk SET ein = NULL, uei = NULL, duns = NULL")
                cur.executemany(
                    """
                    INSERT INTO entity_crosswalk (
                        canonical_entity_id, ein, duns, uei, canonical_name_norm,
                        entity_class, source_evidence
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (canonical_entity_id) DO UPDATE SET
                        ein = EXCLUDED.ein,
                        duns = EXCLUDED.duns,
                        uei = EXCLUDED.uei,
                        canonical_name_norm = EXCLUDED.canonical_name_norm,
                        entity_class = EXCLUDED.entity_class,
                        source_evidence = EXCLUDED.source_evidence,
                        updated_at = now()
                    """,
                    [
                        (
                            r["canonical_entity_id"],
                            r["ein"],
                            r["duns"],
                            r["uei"],
                            r["canonical_name_norm"],
                            r["entity_class"],
                            r["source_evidence_json"],
                        )
                        for r in crosswalk_rows
                    ],
                )
                cur.execute(
                    """
                    DELETE FROM entity_crosswalk cw
                    WHERE NOT EXISTS (SELECT 1 FROM _active_cw_ids a WHERE a.canonical_entity_id = cw.canonical_entity_id)
                      AND NOT EXISTS (SELECT 1 FROM suspect_packets sp WHERE sp.canonical_entity_id = cw.canonical_entity_id)
                      AND NOT EXISTS (SELECT 1 FROM dark_edge_queue dq WHERE dq.canonical_entity_id = cw.canonical_entity_id)
                    """
                )
                cur.executemany(
                    """
                    INSERT INTO entity_id_conflicts (
                        conflict_type, anchor_id_type, anchor_id_value,
                        conflicting_ids, source_tables, notes
                    ) VALUES (%s, %s, %s, %s::jsonb, %s, %s)
                    ON CONFLICT (conflict_type, anchor_id_type, anchor_id_value) DO UPDATE SET
                        conflicting_ids = EXCLUDED.conflicting_ids,
                        notes = EXCLUDED.notes
                    """,
                    [
                        (
                            c["conflict_type"],
                            c["anchor_id_type"],
                            c["anchor_id_value"],
                            c["conflicting_ids_json"],
                            c["source_tables"],
                            c["notes"],
                        )
                        for c in conflicts
                    ],
                )
                cur.executemany(
                    """
                    INSERT INTO entity_fuzzy_links (
                        left_id_type, left_id_value, right_ein, matched_name_norm,
                        matched_zip5, matched_state, confidence_score, is_transitive,
                        match_features
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, FALSE, %s::jsonb)
                    ON CONFLICT (left_id_type, left_id_value, right_ein) DO UPDATE SET
                        confidence_score = EXCLUDED.confidence_score,
                        match_features = EXCLUDED.match_features
                    """,
                    [
                        (
                            f["left_id_type"],
                            f["left_id_value"],
                            f["right_ein"],
                            f["matched_name_norm"],
                            f["matched_zip5"],
                            f["matched_state"],
                            f["confidence_score"],
                            f["match_features_json"],
                        )
                        for f in fuzzy_rows
                    ],
                )
            pg.commit()

    # M2 Gate: US_501C3 FAC auditees bridging 2022 with a historical DUNS (excluding quarantined conflicts).
    us_501c3_eins = {
        r["ein"]
        for r in crosswalk_rows
        if r["ein"] and r["entity_class"] == "US_501C3"
    }
    bridging_with_duns = (fac_foreign_eins_pre2022 & fac_foreign_eins_post2022) & us_501c3_eins & set(ein_to_duns.keys())
    bridging_quarantined = {
        ein
        for ein in bridging_with_duns
        if (
            ein in quarantined_eins
            or any(u in quarantined_ueis for u in ein_to_ueis.get(ein, set()))
            or any(d in quarantined_duns for d in ein_to_duns.get(ein, set()))
        )
    }
    clean_bridging_duns = bridging_with_duns - bridging_quarantined
    bridged_ok = clean_bridging_duns & ein_bridged_duns_to_uei
    continuity = (len(bridged_ok) / len(clean_bridging_duns)) if clean_bridging_duns else 1.0

    # Track FOR_PROFIT Beltway prime DUNS -> UEI continuity across the April 2022 cutover
    fp_duns_bridging = 0
    fp_duns_linked = 0
    for r in crosswalk_rows:
        if r["entity_class"] != "FOR_PROFIT":
            continue
        ev = json.loads(r["source_evidence_json"])
        comp_duns = set(ev.get("all_duns") or [])
        comp_ueis = set(ev.get("all_ueis") or [])
        has_pre_duns = bool(comp_duns & prime_duns_pre2022)
        has_post_activity = bool((comp_duns & prime_duns_post2022) or (comp_ueis & prime_uei_post2022))
        if has_pre_duns and has_post_activity:
            fp_duns_bridging += 1
            if comp_ueis:
                fp_duns_linked += 1
    fp_continuity = (fp_duns_linked / fp_duns_bridging) if fp_duns_bridging else 1.0

    return CrosswalkSummary(
        entity_count=len(crosswalk_rows),
        conflict_count=len(conflicts),
        fuzzy_link_count=len(fuzzy_rows),
        us_501c3_bridging_2022_duns_total=len(clean_bridging_duns),
        us_501c3_bridging_2022_quarantined=len(bridging_quarantined),
        us_501c3_bridging_2022_linked=len(bridged_ok),
        us_501c3_duns_to_uei_continuity=round(continuity, 6),
        entity_class_counts=dict(sorted(class_counts.items())),
        for_profit_bridging_2022_duns_total=fp_duns_bridging,
        for_profit_bridging_2022_linked=fp_duns_linked,
        for_profit_duns_to_uei_continuity=round(fp_continuity, 6),
        award_2022_span_edges=award_2022_span_edges,
        redacted_bucket_count=len(redacted_buckets),
    )
