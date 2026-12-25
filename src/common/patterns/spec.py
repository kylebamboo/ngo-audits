"""Single-source-of-truth RE2-safe patterns, DuckDB SQL macros, lexical firewalls, and redaction trie.

Guarantees byte-for-byte parity between Python normalizers and DuckDB's embedded Google RE2 engine:
1. Every regex in `RE2_SPEC_PATTERNS` is strictly RE2-compatible (zero lookarounds, zero backreferences)
   and verified directly against DuckDB's native RE2 compiler in `tests/test_regex_contracts.py`.
2. DuckDB macros (`norm_org_name`, `norm_person_key`, `norm_street_base`, `norm_award_alnum`,
   `is_valid_sam_uei`, `is_valid_ein`) are generated from the exact same ordered `(pattern, repl)` chains
   with the `'g'` global flag enforced on every `regexp_replace`.
3. `classify_org_name_fallback()` implements the 4-tier academic-vs-commercial precedence order so
   commercial firms with academic modifiers (`UNIVERSITY RESEARCH CO., LLC`, `SAS INSTITUTE INC.`)
   classify as `FOR_PROFIT` while chartered nonprofit universities (`EMBRY-RIDDLE AERONAUTICAL
   UNIVERSITY, INC.`, `PRESIDENT AND FELLOWS OF HARVARD COLLEGE`) remain `UNIVERSITY_OR_GOV`.
4. `HomographSafeRedactor` performs longest-match trie redaction with an exact-uppercase homograph
   collision gate for short English words (`CARE`, `PATH`, `PLAN`, `PACT`, `SAVE`, `ACT`, `GOAL`).
"""

from __future__ import annotations

import re
import unicodedata
from collections import deque

import duckdb

# --- 0. Static RE2 Dialect Guard (rejects backtracking NFA constructs) ---
_RE2_FORBIDDEN_RE = re.compile(r"\(\?[=!<]|\\[1-9]")

SENTINEL_EMPTY_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "NONE",
        "N/A",
        "NA",
        "N A",
        "VARIOUS",
        "UNKNOWN",
        "UNK",
        "SEE ATTACHED",
        "SEE STATEMENT",
        "SAME",
        "BOARD",
        "REDACTED",
        "NOT APPLICABLE",
        "NAN",
        "NULL",
    }
)

# Unallocated IRS EIN campus prefixes per IRS Pub 1635
UNALLOCATED_EIN_PREFIXES: frozenset[str] = frozenset(
    {"00", "07", "08", "09", "17", "18", "19", "28", "29", "49", "69", "70", "78", "79", "89", "96", "97", "99"}
)
DUMMY_ID_SEQUENCES: frozenset[str] = frozenset(
    {"000010001", "000000001", "000000002", "000000009", "123456789", "987654321"}
)

# Short English-word NGO acronyms that must ONLY match in exact uppercase (never "duty of care", "XPath", "audit plan")
HOMOGRAPH_UPPERCASE_ONLY_ACRONYMS: frozenset[str] = frozenset(
    {"CARE", "PATH", "PLAN", "PACT", "SAVE", "ACT", "GOAL", "AID", "HOPE", "LIFE", "LEAD", "CORE"}
)

# --- 1. Lexical Grammar Firewalls (Pure RE2) ---
# GSA SAM UEI: 12 chars, first char [1-9A-HJ-NP-Z] (never 0, never I or O), remaining 11 [0-9A-HJ-NP-Z],
# and must contain at least one digit (checked separately in RE2 without lookahead!).
SAM_UEI_ALPHABET_PAT = r"^[1-9A-HJ-NP-Z][0-9A-HJ-NP-Z]{11}$"
HAS_DIGIT_PAT = r"[0-9]"
HAS_ALPHA_PAT = r"[A-Z]"
EIN_DIGITS_PAT = r"^[0-9]{9}$"
ZERO_PREFIX_DUMMY_PAT = r"^0{5,}"
AWARD_NON_ALNUM_PAT = r"[^A-Z0-9]+"

SAM_UEI_ALPHABET_RE = re.compile(SAM_UEI_ALPHABET_PAT)
HAS_DIGIT_RE = re.compile(HAS_DIGIT_PAT)
HAS_ALPHA_RE = re.compile(HAS_ALPHA_PAT)
EIN_DIGITS_RE = re.compile(EIN_DIGITS_PAT)
ZERO_PREFIX_DUMMY_RE = re.compile(ZERO_PREFIX_DUMMY_PAT)
AWARD_NON_ALNUM_RE = re.compile(AWARD_NON_ALNUM_PAT)

# --- 2. Four-Tier Academic vs Commercial Org Classification (Pure RE2) ---
TRAIL_JUNK_PAT = r"(?:\s*\([A-Z]{2,4}\)|\s*[.,;])+\s*$"
STRICT_COMMERCIAL_SUFFIX_PAT = (
    r"(?:[\s,&]+|^)(?:"
    r"L\.?\s*L\.?\s*C|P\.?\s*L\.?\s*L\.?\s*C|L\.?\s*L\.?\s*P|L\.?\s*P|"
    r"P\.?\s*C|P\.?\s*A|P\.?\s*L\.?\s*C|LTD|LIMITED|GMBH|S\.?\s*A\.?\s*S?|"
    r"S\.?\s*R\.?\s*L|B\.?\s*V|N\.?\s*V|PTY\s+LTD|PVT\s+LTD|"
    r"CO\.?\s*,?\s*L\.?\s*L\.?\s*C|CO\.?\s*,?\s*LTD"
    r")$"
)
COMMERCIAL_HEAD_CORP_PAT = (
    r"\b(?:"
    r"RESEARCH\s+CO(?:MPANY)?|ASSOCIATES|CONSULT(?:ING|ANTS)|ADVISORS|ADVISORY|"
    r"SOLUTIONS|SERVICES|SYSTEMS|TECHNOLOGIES|TECH|SOFTWARE|ANALYTICS|LABS|"
    r"PARTNERS|VENTURES|CAPITAL|HOLDINGS|ENTERPRISES|MORTGAGE|FINANCIAL|BANK|"
    r"SPORTS|MEDIA|PUBLISHING|MOVERS|LOGISTICS|SUPPLY|SPECIALTY|GROUP"
    r")(?:[\s,&]+(?:INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY))+$"
)
TRAILING_COMPANY_PAT = r"(?:[\s,&]+)(?:CO|COMPANY)$"
ACADEMIC_HEAD_PAT = (
    r"(?:"
    r"^(?:THE\s+)?(?:TRUSTEES|BOARD\s+OF\s+TRUSTEES|REGENTS|BOARD\s+OF\s+REGENTS|"
    r"CORPORATION|PRESIDENT\s+AND\s+FELLOWS|RECTOR\s+AND\s+VISITORS)\s+OF\s+.*"
    r"\b(?:UNIVERSITY|COLLEGE|SEMINARY|INSTITUTE\s+OF\s+TECHNOLOGY)\b"
    r"|"
    r"\b(?:UNIVERSITY|COLLEGE|SEMINARY|INSTITUTE\s+OF\s+TECHNOLOGY|SCHOOL\s+OF\s+MEDICINE)"
    r"(?:\s+(?:OF|AT|IN)\s+[A-Z][A-Z\s\-]+)?"
    r"(?:[\s,]+(?:INC|INCORPORATED|CORP|CORPORATION))?$"
    r")"
)
TRAILING_GENERIC_CORP_PAT = r"(?:[\s,&]+)(?:INC|INCORPORATED|CORP|CORPORATION)$"

TRAIL_JUNK_RE = re.compile(TRAIL_JUNK_PAT)
STRICT_COMMERCIAL_SUFFIX_RE = re.compile(STRICT_COMMERCIAL_SUFFIX_PAT)
COMMERCIAL_HEAD_CORP_RE = re.compile(COMMERCIAL_HEAD_CORP_PAT)
TRAILING_COMPANY_RE = re.compile(TRAILING_COMPANY_PAT)
ACADEMIC_HEAD_RE = re.compile(ACADEMIC_HEAD_PAT)
TRAILING_GENERIC_CORP_RE = re.compile(TRAILING_GENERIC_CORP_PAT)

# --- 3. Ordered Single-Source Normalization Chains (Pure RE2, identical in Python & DuckDB!) ---
# Note: DuckDB RE2 replacement uses `\1\2` cleanly for group substitutions in `regexp_replace(..., 'g')`.
ORG_NORMALIZE_CHAIN: tuple[tuple[str, str], ...] = (
    # Collapse dotted/spaced entity suffixes BEFORE punctuation stripping
    (r"\bL[\.\s]+L[\.\s]+C\b\.?", "LLC"),
    (r"\bP[\.\s]+L[\.\s]+L[\.\s]+C\b\.?", "PLLC"),
    (r"\bL[\.\s]+L[\.\s]+P\b\.?", "LLP"),
    (r"\bP[\.\s]+C\b\.?", "PC"),
    (r"\bU[\.\s]+S[\.\s]+A\b\.?", "USA"),
    # Fuse surname/company particles (O'BRIEN -> OBRIEN, MC GILLIAN -> MCGILLIAN)
    (r"\b(O|D)'([A-Z]{2,})\b", r"\1\2"),
    (r"\b(MC|MAC|ST|DE|VAN|VON|LA|EL|AL)\.?\s+([A-Z]{2,})\b", r"\1\2"),
    # Strip remaining punctuation to spaces & collapse whitespace
    (r"[^A-Z0-9]+", " "),
    (r"\s+", " "),
)
ORG_TRAILING_SUFFIX_PAT = (
    r"(?:\s+(?:INC|INCORPORATED|LLC|PLLC|LLP|LP|PC|CORP|CORPORATION|LTD|LIMITED|CO|COMPANY|PLC))+$"
)
ORG_TRAILING_SUFFIX_RE = re.compile(ORG_TRAILING_SUFFIX_PAT)

PERSON_NORMALIZE_CHAIN: tuple[tuple[str, str], ...] = (
    # Remove titles/honorifics at start and generational suffixes at end
    (r"^(?:DR|MR|MRS|MS|HON|SEN|REP|PROF|REV)\.?\s+", ""),
    (r",?\s+(?:JR|SR|II|III|IV|PHD|MD|ESQ|CPA)\.?$", ""),
    # Fuse apostrophe and space surname particles BEFORE tokenizing!
    (r"\b(O|D)'([A-Z]{2,})\b", r"\1\2"),
    (r"\b(MC|MAC|ST|DE|VAN|VON|LA|EL|AL)\.?\s+([A-Z]{2,})\b", r"\1\2"),
    (r"[^A-Z0-9]+", " "),
    (r"\s+", " "),
)

# USPS Pub 28 secondary unit extractor (RE2-safe)
USPS_ORDINAL_FLOOR_PAT = r"\b([0-9]{1,3})(?:ST|ND|RD|TH)\s+(?:FL|FLR|FLOOR)\b"
USPS_UNIT_EXTRACT_PAT = r"\b(STE|SUITE|APT|APARTMENT|UNIT|FL|FLR|FLOOR|RM|ROOM|BLDG|BUILDING|#)\s*([A-Z0-9\-]+)\b"
USPS_STREET_ABBREV_CHAIN: tuple[tuple[str, str], ...] = (
    (r"[^A-Z0-9# ]+", " "),
    (r"\bSTREET\b", "ST"),
    (r"\bAVENUE\b", "AVE"),
    (r"\bBOULEVARD\b", "BLVD"),
    (r"\bDRIVE\b", "DR"),
    (r"\bROAD\b", "RD"),
    (r"\bLANE\b", "LN"),
    (r"\bCOURT\b", "CT"),
    (r"\bPARKWAY\b", "PKWY"),
    (r"\bPLACE\b", "PL"),
    (r"\bNORTHWEST\b", "NW"),
    (r"\bNORTHEAST\b", "NE"),
    (r"\bSOUTHWEST\b", "SW"),
    (r"\bSOUTHEAST\b", "SE"),
    (r"\s+", " "),
)
USPS_ORDINAL_FLOOR_RE = re.compile(USPS_ORDINAL_FLOOR_PAT)
USPS_UNIT_EXTRACT_RE = re.compile(USPS_UNIT_EXTRACT_PAT)

_UNIT_CANON_MAP = {
    "SUITE": "STE",
    "STE": "STE",
    "APARTMENT": "APT",
    "APT": "APT",
    "UNIT": "UNIT",
    "FLOOR": "FL",
    "FLR": "FL",
    "FL": "FL",
    "ROOM": "RM",
    "RM": "RM",
    "BUILDING": "BLDG",
    "BLDG": "BLDG",
    "#": "UNIT",
}

# Master registry of every pattern in this module for automated RE2 verification
RE2_SPEC_PATTERNS: dict[str, str] = {
    "SAM_UEI_ALPHABET_PAT": SAM_UEI_ALPHABET_PAT,
    "HAS_DIGIT_PAT": HAS_DIGIT_PAT,
    "HAS_ALPHA_PAT": HAS_ALPHA_PAT,
    "EIN_DIGITS_PAT": EIN_DIGITS_PAT,
    "ZERO_PREFIX_DUMMY_PAT": ZERO_PREFIX_DUMMY_PAT,
    "AWARD_NON_ALNUM_PAT": AWARD_NON_ALNUM_PAT,
    "TRAIL_JUNK_PAT": TRAIL_JUNK_PAT,
    "STRICT_COMMERCIAL_SUFFIX_PAT": STRICT_COMMERCIAL_SUFFIX_PAT,
    "COMMERCIAL_HEAD_CORP_PAT": COMMERCIAL_HEAD_CORP_PAT,
    "TRAILING_COMPANY_PAT": TRAILING_COMPANY_PAT,
    "ACADEMIC_HEAD_PAT": ACADEMIC_HEAD_PAT,
    "TRAILING_GENERIC_CORP_PAT": TRAILING_GENERIC_CORP_PAT,
    "ORG_TRAILING_SUFFIX_PAT": ORG_TRAILING_SUFFIX_PAT,
    "USPS_ORDINAL_FLOOR_PAT": USPS_ORDINAL_FLOOR_PAT,
    "USPS_UNIT_EXTRACT_PAT": USPS_UNIT_EXTRACT_PAT,
    **{f"ORG_CHAIN_{i}": pat for i, (pat, _) in enumerate(ORG_NORMALIZE_CHAIN)},
    **{f"PERSON_CHAIN_{i}": pat for i, (pat, _) in enumerate(PERSON_NORMALIZE_CHAIN)},
    **{f"USPS_STREET_{i}": pat for i, (pat, _) in enumerate(USPS_STREET_ABBREV_CHAIN)},
}


def _ascii_fold_upper(raw: str | None) -> str:
    if not raw:
        return ""
    s = unicodedata.normalize("NFKD", str(raw))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u2013", "-").replace("\u2014", "-")
    return " ".join(s.upper().split()).strip()


def _is_sentinel(folded_upper: str) -> bool:
    return folded_upper in SENTINEL_EMPTY_TOKENS


def is_valid_sam_uei(raw: str | None) -> bool:
    """True GSA SAM UEI grammar: 12 chars in [0-9A-HJ-NP-Z], leading char != 0, no I/O, contains >=1 digit."""
    if not raw:
        return False
    s = str(raw).strip().upper()
    return bool(SAM_UEI_ALPHABET_RE.match(s) and HAS_DIGIT_RE.search(s))


def is_valid_ein(raw: str | None) -> bool:
    """Validate 9-digit IRS EIN against unallocated campus prefixes and dummy sequences."""
    if not raw:
        return False
    digits = re.sub(r"[^0-9]", "", str(raw))
    if not EIN_DIGITS_RE.match(digits):
        return False
    if digits[:2] in UNALLOCATED_EIN_PREFIXES:
        return False
    if digits in DUMMY_ID_SEQUENCES or ZERO_PREFIX_DUMMY_RE.match(digits) or len(set(digits)) == 1:
        return False
    return True


def is_valid_duns(raw: str | None) -> bool:
    """Validate 9-digit legacy DUNS against dummy placeholders (000010001, 000000001, repeated digits)."""
    if not raw:
        return False
    digits = re.sub(r"[^0-9]", "", str(raw))
    if not EIN_DIGITS_RE.match(digits):
        return False
    if digits in DUMMY_ID_SEQUENCES or ZERO_PREFIX_DUMMY_RE.match(digits) or len(set(digits)) == 1:
        return False
    return True


def norm_award_alnum(raw: str | None) -> str:
    """Alphanumeric-only uppercase award key (AID-OAA-I-15-00004 -> AIDOAAI1500004)."""
    if not raw:
        return ""
    return AWARD_NON_ALNUM_RE.sub("", _ascii_fold_upper(raw))


def norm_org_name(raw: str | None, *, strip_trailing_suffix: bool = True) -> str:
    """RE2-parity organization name normalizer with sentinel blocklist & non-empty rollback."""
    s = _ascii_fold_upper(raw)
    if _is_sentinel(s):
        return ""
    for pat, repl in ORG_NORMALIZE_CHAIN:
        s = re.sub(pat, repl, s)
    s = s.strip()
    if _is_sentinel(s):
        return ""
    if strip_trailing_suffix:
        stripped = ORG_TRAILING_SUFFIX_RE.sub("", s).strip()
        if len(stripped) >= 3 and stripped not in ("THE", "AND", "FOR"):
            return stripped
    return s


def norm_person_key(raw: str | None) -> str:
    """RE2-parity person normalizer fusing surname particles (O'BRIEN, MC GILLIAN) prior to splitting."""
    s = _ascii_fold_upper(raw)
    if _is_sentinel(s):
        return ""
    for pat, repl in PERSON_NORMALIZE_CHAIN:
        s = re.sub(pat, repl, s)
    s = s.strip()
    return "" if _is_sentinel(s) else s


def split_usps_address(raw: str | None) -> tuple[str, str]:
    """Two-slot USPS Pub 28 address normalizer returning `(street_base, secondary_unit)`."""
    s = _ascii_fold_upper(raw)
    if _is_sentinel(s):
        return "", ""
    # Normalize ordinal floor before general punctuation cleanup ("9TH FLOOR" -> "FL 9")
    s = USPS_ORDINAL_FLOOR_RE.sub(r"FL \1", s)
    for pat, repl in USPS_STREET_ABBREV_CHAIN:
        s = re.sub(pat, repl, s)
    s = s.strip()
    m = USPS_UNIT_EXTRACT_RE.search(s)
    unit = ""
    if m:
        kind = _UNIT_CANON_MAP.get(m.group(1), m.group(1))
        val = m.group(2).strip()
        unit = f"{kind} {val}".strip()
        base = (s[: m.start()] + " " + s[m.end() :]).strip()
        base = re.sub(r"\s+", " ", base).strip()
    else:
        base = s
    return base, unit


def norm_street_base(raw: str | None) -> str:
    """Return canonical USPS street base (without secondary suite/floor) — DuckDB macro parity."""
    base, _unit = split_usps_address(raw)
    return base


def classify_org_name_fallback(raw_name: str | None) -> str:
    """4-tier RE2-safe fallback classifier when authoritative SEC/BMF/SAM/DOL flags are absent."""
    s = TRAIL_JUNK_RE.sub("", _ascii_fold_upper(raw_name)).strip()
    if not s or _is_sentinel(s):
        return "UNCLASSIFIED"
    if STRICT_COMMERCIAL_SUFFIX_RE.search(s):
        return "FOR_PROFIT"
    if COMMERCIAL_HEAD_CORP_RE.search(s) or TRAILING_COMPANY_RE.search(s):
        return "FOR_PROFIT"
    if ACADEMIC_HEAD_RE.search(s):
        return "UNIVERSITY_OR_GOV"
    if TRAILING_GENERIC_CORP_RE.search(s):
        return "FOR_PROFIT"
    return "UNCLASSIFIED"


def _sql_escape(s: str) -> str:
    return s.replace("'", "''")


def _build_chain_sql(expr: str, chain: tuple[tuple[str, str], ...]) -> str:
    cur = expr
    for pat, repl in chain:
        cur = f"regexp_replace({cur}, '{_sql_escape(pat)}', '{_sql_escape(repl)}', 'g')"
    return f"trim({cur})"


def register_pattern_macros(conn: duckdb.DuckDBPyConnection) -> None:
    """Register DuckDB SQL scalar macros compiled directly from this module's RE2 chains."""
    sentinels_sql = ", ".join(f"'{_sql_escape(tok)}'" for tok in sorted(SENTINEL_EMPTY_TOKENS))
    fold_sql = (
        "trim(regexp_replace(upper(replace(replace(replace(replace("
        "strip_accents(COALESCE(s, '')), chr(8217), ''''), chr(8216), ''''), chr(8211), '-'), chr(8212), '-')), "
        "'\\s+', ' ', 'g'))"
    )
    org_chain_sql = _build_chain_sql(fold_sql, ORG_NORMALIZE_CHAIN)
    org_strip_sql = f"trim(regexp_replace({org_chain_sql}, '{_sql_escape(ORG_TRAILING_SUFFIX_PAT)}', '', 'g'))"
    person_chain_sql = _build_chain_sql(fold_sql, PERSON_NORMALIZE_CHAIN)

    street_pre = f"regexp_replace({fold_sql}, '{_sql_escape(USPS_ORDINAL_FLOOR_PAT)}', 'FL \\1', 'g')"
    street_abbr = _build_chain_sql(street_pre, USPS_STREET_ABBREV_CHAIN)
    street_base_sql = (
        f"trim(regexp_replace(regexp_replace({street_abbr}, '{_sql_escape(USPS_UNIT_EXTRACT_PAT)}', ' ', 'g'), '\\s+', ' ', 'g'))"
    )

    conn.execute(
        f"""
        CREATE OR REPLACE MACRO norm_org_name(s) AS (
            CASE
                WHEN {fold_sql} IN ({sentinels_sql}) OR {org_chain_sql} IN ({sentinels_sql}) THEN ''
                WHEN length({org_strip_sql}) >= 3 AND {org_strip_sql} NOT IN ('THE', 'AND', 'FOR') THEN {org_strip_sql}
                ELSE {org_chain_sql}
            END
        );
        CREATE OR REPLACE MACRO norm_person_key(s) AS (
            CASE
                WHEN {fold_sql} IN ({sentinels_sql}) OR {person_chain_sql} IN ({sentinels_sql}) THEN ''
                ELSE {person_chain_sql}
            END
        );
        CREATE OR REPLACE MACRO norm_street_base(s) AS (
            CASE
                WHEN {fold_sql} IN ({sentinels_sql}) THEN ''
                ELSE {street_base_sql}
            END
        );
        CREATE OR REPLACE MACRO norm_award_alnum(s) AS (
            regexp_replace({fold_sql}, '{_sql_escape(AWARD_NON_ALNUM_PAT)}', '', 'g')
        );
        CREATE OR REPLACE MACRO is_valid_sam_uei(s) AS (
            regexp_matches(upper(trim(COALESCE(s, ''))), '{_sql_escape(SAM_UEI_ALPHABET_PAT)}')
            AND regexp_matches(upper(trim(COALESCE(s, ''))), '{_sql_escape(HAS_DIGIT_PAT)}')
        );
        CREATE OR REPLACE MACRO is_valid_ein(s) AS (
            regexp_matches(regexp_replace(COALESCE(s, ''), '[^0-9]', '', 'g'), '{_sql_escape(EIN_DIGITS_PAT)}')
            AND NOT regexp_matches(regexp_replace(COALESCE(s, ''), '[^0-9]', '', 'g'), '{_sql_escape(ZERO_PREFIX_DUMMY_PAT)}')
            AND substr(regexp_replace(COALESCE(s, ''), '[^0-9]', '', 'g'), 1, 2) NOT IN (
                '00','07','08','09','17','18','19','28','29','49','69','70','78','79','89','96','97','99'
            )
            AND regexp_replace(COALESCE(s, ''), '[^0-9]', '', 'g') NOT IN (
                '000010001','000000001','000000002','000000009','123456789','987654321',
                '000000000','111111111','222222222','333333333','444444444','555555555',
                '666666666','777777777','888888888','999999999'
            )
        );
        """
    )


def assert_all_re2_safe(conn: duckdb.DuckDBPyConnection, extra_patterns: dict[str, str] | None = None) -> None:
    """Fail-closed contract: reject any lookaround/backreference AND compile every pattern in DuckDB RE2."""
    all_pats = {**RE2_SPEC_PATTERNS, **(extra_patterns or {})}
    for name, pat in all_pats.items():
        if _RE2_FORBIDDEN_RE.search(pat):
            raise ValueError(f"Pattern {name} uses non-RE2 lookaround/backreference syntax: {pat}")
        # Compile natively in DuckDB's embedded Google RE2 engine
        conn.execute("SELECT regexp_matches('TEST STRING 123', ?)", [pat]).fetchone()


class _TrieNode:
    __slots__ = ("children", "fail", "outputs")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.fail: _TrieNode | None = None
        self.outputs: list[tuple[str, str, bool]] = []  # (key_upper, token, exact_upper_only)


class HomographSafeRedactor:
    """Linear-time Aho-Corasick longest-match redactor with exact-uppercase homograph collision gate.

    Prevents short English-word NGO acronyms (`CARE`, `PATH`, `PLAN`, `PACT`, `SAVE`, `ACT`, `GOAL`)
    from corrupting ordinary prose (`"duty of care"`, `"audit plan"`, `"XPath"`, `"critical path"`).
    """

    def __init__(self, mapping: dict[str, str]) -> None:
        self._root = _TrieNode()
        for raw_key, tok in mapping.items():
            clean = raw_key.strip()
            if len(clean) < 3:
                continue
            key_up = clean.upper()
            exact_up_only = (key_up in HOMOGRAPH_UPPERCASE_ONLY_ACRONYMS) or (len(key_up) <= 4 and key_up.isalpha())
            node = self._root
            for ch in key_up:
                node = node.children.setdefault(ch, _TrieNode())
            node.outputs.append((key_up, tok, exact_up_only))
        self._build_failure_links()

    def _build_failure_links(self) -> None:
        q: deque[_TrieNode] = deque()
        for _ch, child in self._root.children.items():
            child.fail = self._root
            q.append(child)
        while q:
            cur = q.popleft()
            for ch, nxt in cur.children.items():
                f = cur.fail
                while f is not None and ch not in f.children:
                    f = f.fail
                nxt.fail = f.children[ch] if (f is not None and ch in f.children) else self._root
                if nxt.fail.outputs:
                    nxt.outputs.extend(nxt.fail.outputs)
                q.append(nxt)

    @staticmethod
    def _is_word_boundary(text: str, start: int, end: int) -> bool:
        left_ok = start == 0 or not (text[start - 1].isalnum() or text[start - 1] == "_")
        right_ok = end == len(text) or not (text[end].isalnum() or text[end] == "_")
        return left_ok and right_ok

    def scrub(self, text: str) -> str:
        if not text:
            return text
        upper_text = text.upper()
        node = self._root
        matches: list[tuple[int, int, str]] = []  # (start, end, token)

        for i, ch in enumerate(upper_text):
            while node is not self._root and ch not in node.children:
                node = node.fail if node.fail is not None else self._root
            if ch in node.children:
                node = node.children[ch]
            for key_up, tok, exact_up_only in node.outputs:
                start = i - len(key_up) + 1
                end = i + 1
                if not self._is_word_boundary(text, start, end):
                    continue
                if exact_up_only and text[start:end] != key_up:
                    continue
                matches.append((start, end, tok))

        if not matches:
            return text

        # Select non-overlapping longest-first (earliest start, longest span tie-break)
        matches.sort(key=lambda m: (m[0], -(m[1] - m[0])))
        selected: list[tuple[int, int, str]] = []
        last_end = -1
        for st, en, tok in matches:
            if st >= last_end:
                selected.append((st, en, tok))
                last_end = en

        parts: list[str] = []
        cursor = 0
        for st, en, tok in selected:
            parts.append(text[cursor:st])
            parts.append(tok)
            cursor = en
        parts.append(text[cursor:])
        return "".join(parts)
