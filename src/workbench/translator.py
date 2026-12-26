"""Reader-Friendly Translation Layer for Federal Aid Codes & Accounting Jargon.

Translates raw federal agency codes (`USAID 072`, `State 019`, `DFC 077`), Treasury
ledger shorthand (`File C`, `Nominal Obligated`, `FIF Trustee`), contract credit-limit
terms, IRS Form 990 schedule letters, and Washington watchdogs (`GAO`, `SIGAR`, `OIG`,
`PEACE`, `ARTF`, `DOGE`, `FOIA`, `Gavi`, `ESOP`, `IBRD`, `FEC`, `Super PAC`) into clear
everyday reporting language.

Key engineering safeguards:
  - Earliest-offset `count=1` selection per canonical `cast_id` (bare vs. possessive).
  - Sentinel token stashing (`\\x00SPAN_N\\x00`) prevents later rules from corrupting badges.
  - Parenthetical badge guard (`_is_badge_wrapped`) skips `(GAO)` / `(Schedule L)` on
    repeat passes while still translating multi-item clauses like `(Schedule L and Part VII-B)`.
  - Emoji-aware `a`/`an` article agreement (`an IRS Form 990` -> `a 🧾 Nonprofit Tax Filing`).
  - Explicit `\\uFE0F` variation selectors on `🛡️`, `✂️`, `🏛️`, `🗳️` and agency-scoped OIG
    suppression (once `USAID OIG` expands, bare `OIG` stays compact).
  - Strict two-pass idempotency (`translate(translate(x)) == translate(x)`).
  - Optional XSS-safe `<abbr class="ledger-term">` mode (`html_tooltips=True`).
  - Preserves machine IDs (`award_id`, `ein`, `uei`, `usaspending_url`, `markdown`).
"""

from __future__ import annotations

import html
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CastVariant:
    pattern: re.Pattern[str]
    plain: str
    official_gloss: str
    is_possessive: bool = False


@dataclass(frozen=True)
class JargonRule:
    pattern: re.Pattern[str]
    plain: str
    official_gloss: str
    proper_trigger: bool = False


@dataclass(frozen=True)
class _StashedSpan:
    plain: str
    raw: str
    official_gloss: str


# Explicit U+FE0F variation selectors prevent monochrome wireframe dingbats on Windows/tablets.
SHIELD = "🛡\ufe0f"
SCISSORS = "✂\ufe0f"
CLASSICAL_BLDG = "🏛\ufe0f"
BALLOT = "🗳\ufe0f"

_SPECIFIC_OIG_IDS = frozenset({"USAID_OIG", "STATE_OIG", "HHS_OIG"})
_CLAUSE_START_RE = re.compile(r"(?:^|[.!?]\s+|—\s+|:\s+)$")
_TOKEN_SPLIT_RE = re.compile(r"(\x00SPAN_\d+\x00)")

# Repair article agreement when an acronym ("an IRS Form 990", "a Super PAC") expands.
_AN_TO_A_RE = re.compile(
    r"\b([Aa])n(\s+(?:<abbr[^>]*>)?(?:[^\w\s<]\ufe0f?\s*)?)"
    r"(Nonprofit|World\s+Bank|U\.S\.|Federal|Public-Records|Global|Contractor)"
)
_A_TO_AN_RE = re.compile(
    r"\b([Aa])(\s+(?:<abbr[^>]*>)?(?:[^\w\s<]\ufe0f?\s*)?)"
    r"(Employee|Unlimited-Donations|Afghan|Internal)"
)

# Keys that MUST NEVER be altered because they carry exact machine identifiers, URLs, or technical appendices.
_PRESERVE_KEYS = {
    "id",
    "ein",
    "uei",
    "award_id",
    "award_identifier",
    "usaspending_url",
    "hf_url",
    "hf_dataset_url",
    "wikipedia_url",
    "detector_id",
    "explore_detector",
    "explore_ein",
    "drilldown_detector",
    "status_flag",
    "regime_tag",
    "country_iso3",
    "agencies",
    "item_id",
    "packet_id",
    "markdown",
    "mermaid",
    "kind",
    "action",
}


def _is_badge_wrapped(text: str, start: int, end: int) -> bool:
    """Return True only when the matched span sits directly inside '(...)'."""
    return start > 0 and end < len(text) and text[start - 1] == "(" and text[end] == ")"


def _apply_case(
    source: str,
    replacement: str,
    before: str,
    *,
    proper_trigger: bool,
) -> str:
    if not replacement or not replacement[0].islower():
        return replacement
    should_cap = bool(_CLAUSE_START_RE.search(before)) if proper_trigger else source[0].isupper()
    return replacement[0].upper() + replacement[1:] if should_cap else replacement


# Ordered registry: each canonical cast_id expands at most once per card/block.
# Earliest character offset wins per card; ties at the same offset break by longest match.
CAST_REGISTRY: OrderedDict[str, tuple[CastVariant, ...]] = OrderedDict(
    [
        # --- Watchdogs (agency-specific OIGs run ahead of generic OIG) ---
        (
            "USAID_OIG",
            (
                CastVariant(
                    re.compile(r"(?P<det>\b[Tt]he\s+)?\bUSAID\s+OIG's\b"),
                    "🚨 USAID Internal Watchdog's (USAID OIG)",
                    "USAID Office of Inspector General (USAID OIG)",
                    is_possessive=True,
                ),
                CastVariant(
                    re.compile(r"\bUSAID(?:'s)?\s+OIG\b"),
                    "🚨 USAID Internal Watchdog (USAID OIG)",
                    "USAID Office of Inspector General (USAID OIG)",
                ),
            ),
        ),
        (
            "STATE_OIG",
            (
                CastVariant(
                    re.compile(r"\bState(?:\s+Dept\.?)?\s+OIG\b"),
                    "🚨 State Dept. Internal Watchdog (State OIG)",
                    "Department of State Office of Inspector General (State OIG)",
                ),
            ),
        ),
        (
            "HHS_OIG",
            (
                CastVariant(
                    re.compile(r"\bHHS\s+OIG\b"),
                    "🚨 Health Dept. Internal Watchdog (HHS OIG)",
                    "HHS Office of Inspector General (HHS OIG)",
                ),
            ),
        ),
        (
            "OIG_GENERIC",
            (
                CastVariant(
                    re.compile(r"\bOIG\b"),
                    "🚨 Internal Watchdog (OIG)",
                    "Office of Inspector General (OIG)",
                ),
            ),
        ),
        (
            "GAO",
            (
                CastVariant(
                    re.compile(r"(?P<det>\b[Tt]he\s+)?\bGAO's\b"),
                    "🔍 Congressional Watchdog's (GAO)",
                    "U.S. Government Accountability Office (GAO)",
                    is_possessive=True,
                ),
                CastVariant(
                    re.compile(r"\bGAO\b"),
                    "🔍 Congress's Watchdog (GAO)",
                    "U.S. Government Accountability Office (GAO)",
                ),
            ),
        ),
        (
            "SIGAR",
            (
                CastVariant(
                    re.compile(r"(?P<det>\b[Tt]he\s+)?\bSIGAR's\b"),
                    f"{SHIELD} Afghanistan Aid Watchdog's (SIGAR)",
                    "Special Inspector General for Afghanistan Reconstruction (SIGAR)",
                    is_possessive=True,
                ),
                CastVariant(
                    re.compile(r"\bSIGAR\b"),
                    f"{SHIELD} Afghanistan Aid Watchdog (SIGAR)",
                    "Special Inspector General for Afghanistan Reconstruction (SIGAR)",
                ),
            ),
        ),
        (
            "DOGE",
            (
                CastVariant(
                    re.compile(r"(?P<det>\b[Tt]he\s+)?\bDOGE's\b"),
                    f"{SCISSORS} 2025 Federal Cuts Team's (DOGE)",
                    "Department of Government Efficiency (DOGE)",
                    is_possessive=True,
                ),
                CastVariant(
                    re.compile(r"\bDOGE\b"),
                    f"{SCISSORS} 2025 Federal Cuts Team (DOGE)",
                    "Department of Government Efficiency (DOGE)",
                ),
            ),
        ),
        # --- Multilateral Funds & Agencies (case-sensitive on PEACE/ARTF; no bare IDA) ---
        (
            "PEACE",
            (
                CastVariant(
                    re.compile(
                        r"\bUkraine(?:'s)?\s+PEACE(?:\s+(?:payroll\s+fund|budget\s+support|[Tt]rust\s+[Ff]und|[Ff]und))?\b"
                    ),
                    "🇺🇦 Ukraine Gov Payroll & Pension Fund (PEACE)",
                    "World Bank Public Expenditures for Administrative Capacity Endurance (PEACE)",
                ),
                CastVariant(
                    re.compile(r"\bPEACE(?:\s+(?:[Tt]rust\s+[Ff]und|[Ff]und))?\b"),
                    "🇺🇦 Ukraine Gov Payroll & Pension Fund (PEACE)",
                    "World Bank Public Expenditures for Administrative Capacity Endurance (PEACE)",
                ),
            ),
        ),
        (
            "ARTF",
            (
                CastVariant(
                    re.compile(r"\bAfghanistan's\s+ARTF\b"),
                    f"{CLASSICAL_BLDG} Afghan Reconstruction Fund (ARTF)",
                    "World Bank Afghanistan Reconstruction Trust Fund (ARTF)",
                ),
                CastVariant(
                    re.compile(r"\bARTF(?:\s+(?:[Tt]rust\s+[Ff]und|[Ff]und))?\b"),
                    f"{CLASSICAL_BLDG} Afghan Reconstruction Fund (ARTF)",
                    "World Bank Afghanistan Reconstruction Trust Fund (ARTF)",
                ),
            ),
        ),
        (
            "WORLD_BANK_IBRD",
            (
                CastVariant(
                    re.compile(r"\bIBRD\s*/\s*IDA\b"),
                    "🏦 World Bank (IBRD / IDA)",
                    "International Bank for Reconstruction & Development / IDA",
                ),
                CastVariant(
                    re.compile(r"\bIBRD\b"),
                    "🏦 World Bank (IBRD)",
                    "International Bank for Reconstruction and Development (IBRD)",
                ),
            ),
        ),
        (
            "GAVI",
            (
                CastVariant(
                    re.compile(r"(?P<det>\b[Tt]he\s+)?\b(?:Gavi|GAVI)'s\b"),
                    "💉 Global Vaccine Alliance's (Gavi)",
                    "Gavi, the Vaccine Alliance",
                    is_possessive=True,
                ),
                CastVariant(
                    re.compile(r"\b(?:Gavi|GAVI)(?:,\s+the\s+Vaccine\s+Alliance|\s+Alliance)?\b"),
                    "💉 Global Vaccine Alliance (Gavi)",
                    "Gavi, the Vaccine Alliance",
                ),
            ),
        ),
        (
            "WFP",
            (
                CastVariant(
                    re.compile(r"\bWFP\b"),
                    "🌾 UN World Food Programme (WFP)",
                    "United Nations World Food Programme (WFP)",
                ),
            ),
        ),
        (
            "CGIAR",
            (
                CastVariant(
                    re.compile(r"\bCGIAR(?:\s+(?:trust\s+)?funds?)?\b"),
                    "🌱 Global Crop Research Fund (CGIAR)",
                    "CGIAR Global Agricultural Research Partnership",
                ),
            ),
        ),
        (
            "GPE",
            (
                CastVariant(
                    re.compile(r"\bGPE\b"),
                    "📚 Global Education Fund (GPE)",
                    "Global Partnership for Education (GPE)",
                ),
            ),
        ),
        # --- Records, Tax Filings, Audits & Political Ledgers ---
        (
            "FOIA",
            (
                CastVariant(
                    re.compile(r"\bFOIA\s+[Rr]equests\b"),
                    "📂 Public-Records Requests (FOIA)",
                    "Freedom of Information Act (FOIA) requests",
                ),
                CastVariant(
                    re.compile(r"\bFOIA(?:\s+[Rr]equest)?\b"),
                    "📂 Public-Records Request (FOIA)",
                    "Freedom of Information Act (FOIA)",
                ),
            ),
        ),
        (
            "IRS_990",
            (
                CastVariant(
                    re.compile(
                        r"\b(?:IRS\s+)?Form\s+990s\b"
                        r"|\b(?:IRS\s+)?(?:Form\s+)?990\s+(?:returns|filings)\b"
                    ),
                    "🧾 Nonprofit Tax Filings (IRS 990)",
                    "IRS Form 990 Return of Organization Exempt From Income Tax",
                ),
                CastVariant(
                    re.compile(
                        r"\b(?:IRS\s+)?Form\s+990(?:\s+(?:return|filing))?\b"
                        r"|\bIRS\s+990(?:\s+(?:return|filing))?\b"
                    ),
                    "🧾 Nonprofit Tax Filing (IRS 990)",
                    "IRS Form 990 Return of Organization Exempt From Income Tax",
                ),
            ),
        ),
        (
            "SINGLE_AUDIT",
            (
                CastVariant(
                    re.compile(r"\b(?:federal\s+)?Single\s+Audits\b"),
                    "📋 Federal Grant Audits (Single Audit)",
                    "2 CFR Part 200 Subpart F Single Audit",
                ),
                CastVariant(
                    re.compile(r"\b(?:federal\s+)?Single\s+Audit(?:\s+(?:reports?|filings?))?\b"),
                    "📋 Federal Grant Audit (Single Audit)",
                    "2 CFR Part 200 Subpart F Single Audit",
                ),
            ),
        ),
        (
            "CPA_AUDITORS",
            (
                CastVariant(
                    re.compile(r"\b(?:[Ii]ndependent\s+)?CPA\s+auditors\b"),
                    "🧮 Independent CPA Auditors",
                    "Independent Certified Public Accountant (CPA) auditors",
                ),
            ),
        ),
        (
            "HHS",
            (
                CastVariant(
                    re.compile(r"\bHHS\b"),
                    "🏥 U.S. Health Dept. (HHS)",
                    "U.S. Department of Health and Human Services (HHS)",
                ),
            ),
        ),
        (
            "SENATE_LDA",
            (
                CastVariant(
                    re.compile(
                        r"\bSenate\s+LDA(?:\s+(?:lobbying\s+)?(?:filings?|disclosures?))?\b"
                    ),
                    f"{CLASSICAL_BLDG} Senate Lobbying Filings (LDA)",
                    "Lobbying Disclosure Act (Senate LDA) filings",
                ),
            ),
        ),
        (
            "SUPER_PAC",
            (
                CastVariant(
                    re.compile(r"\bSuper\s+PACs\b"),
                    "📣 Unlimited-Donations Political Groups (Super PACs)",
                    "Independent-expenditure-only political committees (Super PACs)",
                ),
                CastVariant(
                    re.compile(r"\bSuper\s+PAC\b"),
                    "📣 Unlimited-Donations Political Group (Super PAC)",
                    "Independent-expenditure-only political committee (Super PAC)",
                ),
            ),
        ),
        (
            "FEC",
            (
                CastVariant(
                    re.compile(r"\bFEC(?:\s+(?:filings?|records?))?\b"),
                    f"{BALLOT} Federal Campaign Records (FEC)",
                    "Federal Election Commission (FEC) contributor records",
                ),
            ),
        ),
        (
            "ESOP",
            (
                CastVariant(
                    re.compile(r"(?<!appraised\s)\bESOPs?(?:\s+plans?)?\b(?!\s+stock)"),
                    "👷 Employee Retirement Stock Plan (ESOP)",
                    "Employee Stock Ownership Plan (ESOP)",
                ),
            ),
        ),
        (
            "USASPENDING",
            (
                CastVariant(
                    re.compile(r"(?<!/)(?<!\.)\bUSAspending(?:\.gov)?\b(?!/)"),
                    "💵 Official Federal Spending Ledger (USAspending.gov)",
                    "USAspending.gov federal award ledger",
                ),
            ),
        ),
        (
            "UEI",
            (
                CastVariant(
                    re.compile(r"\bUEI\b"),
                    "Contractor ID (UEI)",
                    "SAM.gov Unique Entity Identifier (UEI)",
                ),
            ),
        ),
    ]
)

JARGON_RULES: tuple[JargonRule, ...] = (
    # --- Spreadsheet / database glitches & ISO country codes (grandmother-friendly) ---
    JargonRule(
        re.compile(r"\ba\s+raw\s+USAspending\s+CSV\s+comma-shift\s+blanked\s+out\s+UKR\b", re.IGNORECASE),
        "a formatting glitch in the government's own spreadsheet shifted the columns over, leaving the country box blank for Ukraine",
        "USAspending raw CSV comma-shift blanking UKR country code",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\ba\s+raw\s+CSV\s+comma-shift\s+erased\s+UKR\s+from\s+the\s+country\s+column\b", re.IGNORECASE),
        "a formatting glitch in the government's own spreadsheet shifted the columns over, wiping Ukraine out of the country column",
        "USAspending raw CSV comma-shift erasing UKR from pop_country_code",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\ba\s+CSV\s+comma-shift\s+blanks\s+out\s+UKR\b", re.IGNORECASE),
        "a formatting glitch in the government's own spreadsheet leaves the country box blank for Ukraine",
        "USAspending raw CSV comma-shift blanking UKR country code",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\b(?:raw\s+)?CSV\s+comma-shift\b", re.IGNORECASE),
        "government spreadsheet column glitch",
        "Raw CSV comma-shift parsing misalignment",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bCSV\s+glitch\b", re.IGNORECASE),
        "government spreadsheet glitch",
        "Raw CSV parsing glitch",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bCSV\b"),
        "spreadsheet",
        "Comma-Separated Values (CSV) data file",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bin\s+2026\s+USD\b", re.IGNORECASE),
        "in today's dollars",
        "Constant 2026 CPI-adjusted USD",
    ),
    JargonRule(
        re.compile(r"\b2026\s+USD\b", re.IGNORECASE),
        "in today's dollars",
        "Constant 2026 CPI-adjusted USD",
    ),
    JargonRule(
        re.compile(r"\bUKR\b"),
        "Ukraine",
        "ISO-3 country code UKR (Ukraine)",
    ),
    JargonRule(
        re.compile(r"\bUnmasked\s+AFG\b"),
        "Unmasked Afghanistan",
        "Unmasked ISO-3 country code AFG (Afghanistan)",
    ),
    JargonRule(
        re.compile(r"\bAFG\b"),
        "Afghanistan",
        "ISO-3 country code AFG (Afghanistan)",
    ),
    JargonRule(
        re.compile(r"\b(?:FY|PY|TY)(19\d{2}|20\d{2})\b"),
        r"\1",
        "Federal fiscal / plan / tax year prefix",
    ),
    JargonRule(
        re.compile(r"\bParent\s+IDV\s+master\s+contracts\s*\(MATOCs\)", re.IGNORECASE),
        "Master umbrella contracts",
        "Parent Indefinite Delivery Vehicle (IDV) / Multiple-Award Task Order Contracts (MATOCs)",
    ),
    JargonRule(
        re.compile(r"\bexercised\s+child\s+task\s+orders\b", re.IGNORECASE),
        "individual purchase orders actually placed",
        "Exercised FPDS child task/delivery orders",
    ),
    JargonRule(
        re.compile(r"\bshared-ceiling\s+totals\b", re.IGNORECASE),
        "shared spending-limit totals",
        "MATOC shared-ceiling totals",
    ),
    JargonRule(
        re.compile(r"\bState\s+IO\s+assessments\b", re.IGNORECASE),
        "State Dept. UN membership dues",
        "Department of State International Organization (IO) assessed contributions",
    ),
    JargonRule(
        re.compile(r"\bUN\s+OCHA\s+FTS\b"),
        "the UN's humanitarian aid tracker",
        "UN Office for the Coordination of Humanitarian Affairs Financial Tracking Service (OCHA FTS)",
    ),
    JargonRule(
        re.compile(r"\bIATI\b"),
        "international aid registries",
        "International Aid Transparency Initiative (IATI) XML registry",
    ),
    # --- Federal agency code combinations ---
    JargonRule(
        re.compile(r"\(\s*USAID\s*\(?072\)?\s*\+\s*State(?:\s+Dept\.?)?\s*\(?019\)?\s*\)", re.IGNORECASE),
        "(USAID and the U.S. State Department)",
        "USAID (072) + Department of State (019)",
    ),
    JargonRule(
        re.compile(r"\bUSAID\s*\(?072\)?\s*\+\s*State(?:\s+Dept\.?)?\s*\(?019\)?", re.IGNORECASE),
        "USAID & U.S. State Department",
        "USAID (072) + Department of State (019)",
    ),
    JargonRule(
        re.compile(r"\bState\s+Department\s*\(019,\s*not\s+USAID\s*072\)", re.IGNORECASE),
        "U.S. State Department (not USAID)",
        "Department of State (019), excluding USAID (072)",
    ),
    JargonRule(
        re.compile(r"\bState\s+Department\s*\(019\)", re.IGNORECASE),
        "U.S. State Department",
        "Department of State (agency code 019)",
    ),
    JargonRule(
        re.compile(r"\bState\s+Dept\.?\s*\(019\)", re.IGNORECASE),
        "U.S. State Dept.",
        "Department of State (agency code 019)",
    ),
    JargonRule(
        re.compile(r"\bState\s*\(019\)|\bState\s+019\b", re.IGNORECASE),
        "U.S. State Dept.",
        "Department of State (agency code 019)",
    ),
    JargonRule(
        re.compile(r"\bUSAID\s*\(072\)|\bUSAID\s+072\b", re.IGNORECASE),
        "USAID",
        "U.S. Agency for International Development (agency code 072)",
    ),
    JargonRule(
        re.compile(r"\bDFC\s*/\s*OPIC\s*\(077\)|\bDFC\s*\(077\)|\bDFC\s+077\b", re.IGNORECASE),
        "U.S. Development Finance Corp.",
        "U.S. International Development Finance Corporation (agency code 077)",
    ),
    # --- Treasury File C & payment tracking ---
    JargonRule(
        re.compile(r"\bTreasury\s+File\s+C\s+Actual\s+Outlays\b", re.IGNORECASE),
        "cash actually paid out by the Treasury",
        "Treasury File C Actual Outlays",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bActual\s+Outlays\s*\(File\s*C\)", re.IGNORECASE),
        "Cash Actually Paid Out",
        "Treasury File C Actual Outlays",
    ),
    JargonRule(
        re.compile(r"\b(?:recorded|actual)\s+Treasury\s+File\s+C\s+outlays\b", re.IGNORECASE),
        "cash actually paid out by the Treasury",
        "Treasury File C Actual Outlays",
    ),
    JargonRule(
        re.compile(r"\bFile\s+C\s+outlays\b", re.IGNORECASE),
        "cash actually paid out",
        "Treasury File C outlays",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bActual\s*/\s*Eff\.\s*Outlays\b", re.IGNORECASE),
        "Cash Paid Out",
        "Treasury File C / Effective Outlays",
    ),
    JargonRule(
        re.compile(r"\bDATA\s+Act\s+File\s+C\s+reporting\b", re.IGNORECASE),
        "2017 federal payment-tracking rules",
        "DATA Act File C outlay reporting",
    ),
    JargonRule(
        re.compile(r"\bPre-2017\s+File\s+C\s+reporting\s+(?:era|gap)\b", re.IGNORECASE),
        "before 2017 payment tracking began",
        "Pre-2017 DATA Act File C reporting gap",
    ),
    JargonRule(
        re.compile(r"\bpre-File\s+C\s+era\b", re.IGNORECASE),
        "before 2017 payment tracking",
        "Pre-2017 File C reporting era",
    ),
    JargonRule(
        re.compile(r"\bFAIN:\s*", re.IGNORECASE),
        "Federal Award ID: ",
        "Federal Award Identification Number (FAIN)",
    ),
    # --- Preserved domain phrases ---
    JargonRule(
        re.compile(r"\(\s*\$0(?:\.00)?\s+obligated\s+after\b", re.IGNORECASE),
        "(not a single new dollar added after",
        "$0 in post-cutoff federal obligations",
    ),
    JargonRule(
        re.compile(r"\$0(?:\.00)?\s+was\s+obligated\s+after\b", re.IGNORECASE),
        "$0 in new money was promised after",
        "$0 in post-cutoff federal obligations",
    ),
    JargonRule(
        re.compile(r"\$0(?:\.00)?\s+obligated\s+after\b", re.IGNORECASE),
        "$0 in new money promised after",
        "$0 in post-cutoff federal obligations",
    ),
    JargonRule(
        re.compile(r"\bappraised\s+ESOP\s+stock\b", re.IGNORECASE),
        "employee retirement stock",
        "Appraised Employee Stock Ownership Plan (ESOP) shares",
    ),
    JargonRule(
        re.compile(r"\bcost-recovery\s+treasury\s+(?:fees|basis)\b", re.IGNORECASE),
        "at-cost bank handling fees",
        "World Bank FIF cost-recovery trustee administration fees",
    ),
    JargonRule(
        re.compile(r"\bcost-recovery\s+financial\s+trustee\b", re.IGNORECASE),
        "at-cost bank escrow holder",
        "World Bank FIF cost-recovery financial trustee",
    ),
    JargonRule(
        re.compile(r"\bdelayed\s+executive\s+coup\s+certifications\b", re.IGNORECASE),
        "slow White House coup rulings",
        "Delayed Section 7008 executive coup determinations",
    ),
    JargonRule(
        re.compile(r"\bcheckpoint(?:/|\s+or\s+)FX\s+diversion\s+risks?\b", re.IGNORECASE),
        "checkpoint tolls and currency-exchange skimming",
        "Checkpoint taxation and official-rate FX conversion diversion",
    ),
    JargonRule(
        re.compile(r"\bcloseout\s+mods?\b", re.IGNORECASE),
        "closeout paperwork",
        "Contract/grant closeout modifications",
    ),
    JargonRule(
        re.compile(r"\bfunding\s+mods\b", re.IGNORECASE),
        "funding additions",
        "Award funding modifications",
    ),
    JargonRule(
        re.compile(r"\bresidual\s+Afghan\s+funds\b", re.IGNORECASE),
        "leftover Afghan funds",
        "Residual unexpended Afghan award balances",
    ),
    JargonRule(
        re.compile(r"\bresidual\s+funds\b", re.IGNORECASE),
        "leftover funds",
        "Residual unexpended award balances",
    ),
    # --- Budget, credit-limit & inflation terms ---
    JargonRule(
        re.compile(r"\bde-obligated\b", re.IGNORECASE),
        "canceled from the unspent tab",
        "De-obligated (unspent obligated authority canceled in Treasury)",
    ),
    JargonRule(
        re.compile(r"\bde-obligations?\b", re.IGNORECASE),
        "unspent-funding cancellation",
        "De-obligation (31 U.S.C. § 1501 reduction of unspent obligation)",
    ),
    JargonRule(
        re.compile(r"\bunliquidated\s+obligations?(?:\s*\(ULO\))?\b|\bULO\b"),
        "promised money still sitting unspent (ULO)",
        "Unliquidated Obligations (ULO)",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bunfunded\s+(?:multi-year\s+|option\s+|TEC\s+)?(?:ceilings?|caps?)\b|\bunused\s+ceiling\b|\bunexercised\s+options?\b", re.IGNORECASE),
        "unused credit-limit headroom (money never put in the account)",
        "Unfunded award/option ceiling (TEC / Base and All Options)",
    ),
    JargonRule(
        re.compile(r"\bpaper\s+maximum\s+ceilings?\b|\b(?:award|paper|contract)\s+ceilings?\b|\bbase\s+and\s+all\s+options\b", re.IGNORECASE),
        "maximum spending cap (credit limit, not funded cash)",
        "Total Estimated Cost (TEC) / Base and All Options Value",
    ),
    JargonRule(
        re.compile(r"\bNominal\s+Obligated\b", re.IGNORECASE),
        "Promised (Original-Year $)",
        "Nominal Obligated USD (unadjusted for inflation)",
    ),
    JargonRule(
        re.compile(r"\bTotal\s+Nominal\b", re.IGNORECASE),
        "Total (Original-Year $)",
        "Total Nominal USD",
    ),
    JargonRule(
        re.compile(r"\bVisible\s+WB\s+Nominal\b", re.IGNORECASE),
        "World Bank (Original-Year $)",
        "Visible World Bank Nominal USD",
    ),
    JargonRule(
        re.compile(r"\bNominal\s*\+\s*actual\s+Treasury\s+cash\s+paid\s+out\b", re.IGNORECASE),
        "Original-Year $ vs. Cash Paid Out",
        "Nominal Obligations vs. Actual Treasury Outlays",
    ),
    JargonRule(
        re.compile(r"\bNominal:\s*", re.IGNORECASE),
        "Original-Year $: ",
        "Nominal (unadjusted) USD",
    ),
    JargonRule(
        re.compile(r"\bOutlays:\s*", re.IGNORECASE),
        "Cash Paid Out: ",
        "Treasury File C Outlays",
    ),
    JargonRule(
        re.compile(r"\b2026\s+CPI-Adjusted\b", re.IGNORECASE),
        "Today's Dollars (Inflation-Adjusted)",
        "Constant 2026 CPI-Adjusted USD",
    ),
    JargonRule(
        re.compile(r"\bnominal\s+(?:USD|dollars?)\b", re.IGNORECASE),
        "original-year dollars (not adjusted for inflation)",
        "Nominal (unadjusted) USD",
    ),
    JargonRule(
        re.compile(r"\bnet\s+nominal\s+obligations\b", re.IGNORECASE),
        "new funding promised (original-year dollars)",
        "Net nominal federal obligations",
    ),
    JargonRule(
        re.compile(r"\bnominal\s+obligations\b", re.IGNORECASE),
        "promised funding (original-year dollars)",
        "Nominal federal obligations",
    ),
    JargonRule(
        re.compile(r"\bactual\s+outlays\b|\bcumulative\s+outlays\b", re.IGNORECASE),
        "cash actually paid out",
        "Treasury File C cumulative outlays",
    ),
    JargonRule(
        re.compile(r"\bUSAID\s+Disbursed\b"),
        "USAID Paid Out",
        "USAID Disbursed Outlays",
    ),
    JargonRule(
        re.compile(r"\b100%\s+disbursed\b|\bfully\s+disbursed\b", re.IGNORECASE),
        "100% paid out",
        "100% disbursed from Treasury",
    ),
    JargonRule(
        re.compile(r"\bdisbursed\s+cash\b", re.IGNORECASE),
        "cash paid out",
        "Disbursed Treasury cash",
    ),
    JargonRule(
        re.compile(r"\bdisbursed\b", re.IGNORECASE),
        "paid out",
        "Disbursed / outlayed from Treasury",
    ),
    JargonRule(
        re.compile(r"\bnever\s+obligated\b", re.IGNORECASE),
        "never actually approved or funded",
        "Never legally obligated onto the award ledger",
    ),
    JargonRule(
        re.compile(r"\bever\s+obligated\s+onto\b", re.IGNORECASE),
        "ever put onto",
        "Legally obligated onto the award ledger",
    ),
    JargonRule(
        re.compile(r"\bobligated\s+onto\b", re.IGNORECASE),
        "put onto",
        "Legally obligated onto the award ledger",
    ),
    JargonRule(
        re.compile(r"\bpost-Assad\s+obligations\s+drop\b", re.IGNORECASE),
        "post-Assad funding drops",
        "Post-Assad federal obligations drop",
    ),
    JargonRule(
        re.compile(r"\bpost-Assad\s+obligations\b", re.IGNORECASE),
        "post-Assad funding",
        "Post-Assad federal obligations",
    ),
    JargonRule(
        re.compile(r"\bnew\s+USAID\s+obligations\b", re.IGNORECASE),
        "new USAID funding",
        "New USAID obligations",
    ),
    JargonRule(
        re.compile(r"\bhistorical\s+obligations\b", re.IGNORECASE),
        "earlier promised funding",
        "Historical federal obligations",
    ),
    JargonRule(
        re.compile(r"\bobligations\b", re.IGNORECASE),
        "promised funding",
        "Federal action obligations (31 U.S.C. § 1501)",
    ),
    JargonRule(
        re.compile(r"\bobligates\b", re.IGNORECASE),
        "promises",
        "Legally obligates funds onto the award ledger",
    ),
    JargonRule(
        re.compile(r"\bobligated\b", re.IGNORECASE),
        "promised",
        "Legally obligated onto the award ledger",
    ),
    JargonRule(
        re.compile(r"\bActual\s+USAID\s+outlays\b", re.IGNORECASE),
        "Actual cash USAID paid out",
        "Actual USAID Treasury File C outlays",
    ),
    JargonRule(
        re.compile(r"\boutlays\b", re.IGNORECASE),
        "cash paid out",
        "Treasury outlays (actual cash disbursed)",
    ),
    JargonRule(
        re.compile(r"\bnominal\b", re.IGNORECASE),
        "original-year dollars",
        "Nominal (unadjusted for inflation)",
    ),
    JargonRule(
        re.compile(r"\bnom\b", re.IGNORECASE),
        "original-year $",
        "Nominal (unadjusted for inflation)",
    ),
    JargonRule(
        re.compile(r"\btranches\b", re.IGNORECASE),
        "installments",
        "Funding tranches",
    ),
    JargonRule(
        re.compile(r"\btranche\b", re.IGNORECASE),
        "installment",
        "Funding tranche",
    ),
    JargonRule(
        re.compile(r"\bcooperative\s+agreement\b", re.IGNORECASE),
        "federal grant",
        "Federal cooperative agreement",
    ),
    JargonRule(
        re.compile(r"\bdelivery\s+order\b", re.IGNORECASE),
        "individual purchase order",
        "Federal delivery order",
    ),
    JargonRule(
        re.compile(r"\bIDIQ\b|\bGWAC\b"),
        "pre-approved vendor catalog",
        "Indefinite Delivery / Indefinite Quantity (IDIQ) or GWAC vehicle",
        proper_trigger=True,
    ),
    # --- Form 990 schedule letters & indirect-cost terms ---
    JargonRule(
        re.compile(r"\bSchedule\s+L\s+related-party\s+disclosures?\b", re.IGNORECASE),
        "insider & family business deals list (Schedule L)",
        "IRS Form 990 Schedule L (Transactions With Interested Persons)",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bIRS\s+Schedule\s+L\s+Insider\s+Deal\b", re.IGNORECASE),
        "Insider & Family Business Deal (Schedule L)",
        "IRS Form 990 Schedule L Insider Transaction",
    ),
    JargonRule(
        re.compile(r"\bSchedule\s+L\s+insider\s+deals\b", re.IGNORECASE),
        "insider & family business deals (Schedule L)",
        "IRS Form 990 Schedule L Insider Deals",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bSchedule\s+L\s+insider\s+deal\b", re.IGNORECASE),
        "insider & family business deal (Schedule L)",
        "IRS Form 990 Schedule L Insider Deal",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bSchedule\s+L(?:\s+Part\s+IV)?\b"),
        "insider & family business deals list (Schedule L)",
        "IRS Form 990 Schedule L (Transactions With Interested Persons)",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bSchedule\s+R\s+affiliate\s+filings?\b", re.IGNORECASE),
        "sister & subsidiary companies list (Schedule R)",
        "IRS Form 990 Schedule R (Related Organizations)",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bSchedule\s+R(?:\s+Part\s+(?:I|II|IV))?\b"),
        "sister & subsidiary companies list (Schedule R)",
        "IRS Form 990 Schedule R (Related Organizations)",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bSchedule\s+I\b"),
        "pass-along grants list (Schedule I)",
        "IRS Form 990 Schedule I (Grants to Organizations)",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\(Schedule\s+F\)", re.IGNORECASE),
        "(IRS overseas report)",
        "IRS Form 990 Schedule F (Activities Outside the United States)",
    ),
    JargonRule(
        re.compile(r"\(Line\s+11g\)", re.IGNORECASE),
        "(outside consultants)",
        "IRS Form 990 Part IX Line 11g (Other Fees for Services)",
    ),
    JargonRule(
        re.compile(r"\bPart\s+VII-A\b"),
        "executive & board pay list (Part VII-A)",
        "IRS Form 990 Part VII Section A (Officers, Directors, Trustees)",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bPart\s+VII-B(?:\s+contractor\s+list)?\b"),
        "top outside contractors list (Part VII-B)",
        "IRS Form 990 Part VII Section B (Independent Contractors)",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\bNICRA\b"),
        "overhead markup fee (NICRA)",
        "Negotiated Indirect Cost Rate Agreement (NICRA)",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\b501\(c\)\(3\)\s+charities\b", re.IGNORECASE),
        "tax-exempt charities (501(c)(3))",
        "Internal Revenue Code § 501(c)(3) public charities",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\b501\(c\)\(3\)\s+charity\b", re.IGNORECASE),
        "tax-exempt charity (501(c)(3))",
        "Internal Revenue Code § 501(c)(3) public charity",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(r"\b501\(c\)\(3\)\b"),
        "tax-exempt charity (501(c)(3))",
        "Internal Revenue Code § 501(c)(3) public charity",
        proper_trigger=True,
    ),
    JargonRule(
        re.compile(
            r"\bMiscellaneous\s+Foreign\s+Awardees\b(?!\s*\(recipient\s+hidden)",
            re.IGNORECASE,
        ),
        "Miscellaneous Foreign Awardees (recipient hidden on public records)",
        "USAspending masked recipient bucket ('Miscellaneous Foreign Awardees')",
    ),
    # --- Multilateral, statutory & policy terms ---
    JargonRule(
        re.compile(r"\bon-budget\s+Afghan\s+ministries\b", re.IGNORECASE),
        "Afghan government accounts directly",
        "On-budget direct funding to Afghan ministries",
    ),
    JargonRule(
        re.compile(r"\boff-budget\s+through\b", re.IGNORECASE),
        "around the regime through",
        "Off-budget funding routed outside sovereign ministries",
    ),
    JargonRule(
        re.compile(r"\boff-budget\s+humanitarian\b", re.IGNORECASE),
        "non-government humanitarian",
        "Off-budget humanitarian delivery",
    ),
    JargonRule(
        re.compile(r"\boff-budget\b", re.IGNORECASE),
        "outside government accounts",
        "Off-budget aid outside host-government treasuries",
    ),
    JargonRule(
        re.compile(r"\bpass-through\s+accounts?\b", re.IGNORECASE),
        "middleman bank accounts",
        "Pass-through intermediary accounts",
    ),
    JargonRule(
        re.compile(r"\bpass-through\b", re.IGNORECASE),
        "middleman transfer",
        "Pass-through transfer",
    ),
    JargonRule(
        re.compile(r"\bverification\s+gaps\b", re.IGNORECASE),
        "double-checking gaps",
        "Expenditure verification gaps",
    ),
    JargonRule(
        re.compile(r"['\"]?notwithstanding['\"]?\s+authorities\b", re.IGNORECASE),
        "emergency-aid exceptions",
        "Statutory 'notwithstanding' humanitarian waiver authorities",
    ),
    JargonRule(
        re.compile(r"'notwithstanding'\s+humanitarian", re.IGNORECASE),
        "emergency humanitarian",
        "Statutory 'notwithstanding' humanitarian exemption",
    ),
    JargonRule(
        re.compile(r"\bFinancial\s+Intermediary\s+Fund\s*\(FIF\)\s+trustee\b", re.IGNORECASE),
        "bank escrow trustee",
        "World Bank Financial Intermediary Fund (FIF) trustee",
    ),
    JargonRule(
        re.compile(r"\bFinancial\s+Intermediary\s+Funds?\s*\(FIFs?\)", re.IGNORECASE),
        "World Bank escrow accounts",
        "World Bank Financial Intermediary Funds (FIFs)",
    ),
    JargonRule(
        re.compile(r"\bFinancial\s+Intermediary\s+Fund\b", re.IGNORECASE),
        "World Bank escrow account",
        "World Bank Financial Intermediary Fund (FIF)",
    ),
    JargonRule(
        re.compile(r"\bFIF\s+trustee\s+accounts?\b", re.IGNORECASE),
        "World Bank escrow accounts",
        "World Bank FIF trustee accounts",
    ),
    JargonRule(
        re.compile(r"\bFIF\s+trustee\b", re.IGNORECASE),
        "Bank Escrow Account",
        "World Bank Financial Intermediary Fund (FIF) trustee",
    ),
    JargonRule(
        re.compile(r"\bPandemic\s+Fund\s+FIF\b", re.IGNORECASE),
        "Pandemic Fund escrow account",
        "World Bank Pandemic Fund FIF",
    ),
    JargonRule(
        re.compile(r"\bPandemic\s+Preparedness\s*&\s*Response\s+FIF\b", re.IGNORECASE),
        "Pandemic Preparedness & Response Escrow Fund",
        "World Bank Pandemic Preparedness & Response FIF",
    ),
    JargonRule(
        re.compile(r"\bSovereign\s+Reimbursement\b", re.IGNORECASE),
        "Direct Gov. Payroll",
        "Sovereign expenditure reimbursement",
    ),
    JargonRule(
        re.compile(r"\(P\.L\.\s*117-128\)", re.IGNORECASE),
        "(2022 Ukraine aid law)",
        "Public Law 117-128 (Additional Ukraine Supplemental Appropriations Act, 2022)",
    ),
    JargonRule(
        re.compile(r"\bSection\s+7008\s+Coup\s+State\b", re.IGNORECASE),
        "Post-Coup Military Junta",
        "Section 7008 Coup Restriction State",
    ),
    JargonRule(
        re.compile(r"\bSection\s+7008\b", re.IGNORECASE),
        "U.S. anti-coup aid law",
        "Section 7008 of the Annual Foreign Operations Appropriations Act",
    ),
    JargonRule(
        re.compile(r"\bIRC\s+Section\s+409\(o\)", re.IGNORECASE),
        "federal ESOP payout rules",
        "Internal Revenue Code § 409(o) ESOP distribution deferral rules",
    ),
    JargonRule(
        re.compile(r"\bForeign\s+Aid\s+Transparency\s+Act\s*\(FATAA\)", re.IGNORECASE),
        "2016 federal aid-transparency law",
        "Foreign Aid Transparency and Accountability Act of 2016 (FATAA)",
    ),
    JargonRule(
        re.compile(r"\bState\s+19\.510\b", re.IGNORECASE),
        "State Dept. refugee grants",
        "Department of State Assistance Listing 19.510 (U.S. Refugee Admissions Program)",
    ),
    JargonRule(
        re.compile(r"\bORR\b"),
        "Refugee Resettlement Office",
        "HHS Office of Refugee Resettlement (ORR)",
    ),
    JargonRule(
        re.compile(r"\bMod\s+P00023\b", re.IGNORECASE),
        "An Aug 15, 2025 contract update",
        "Contract Modification P00023",
    ),
    JargonRule(
        re.compile(r"\bPY2025\s+Form\s+5500\b", re.IGNORECASE),
        "2025 Labor Dept. Filing",
        "Plan Year 2025 Department of Labor Form 5500",
    ),
    JargonRule(
        re.compile(r"\bForm\s+5500\b", re.IGNORECASE),
        "Labor Dept. retirement filing",
        "Department of Labor ERISA Form 5500",
    ),
    JargonRule(
        re.compile(r"\bIRS\s+Part\s+VII\s*/\s*FFATA\b", re.IGNORECASE),
        "IRS & federal pay filings",
        "IRS Form 990 Part VII / FFATA Executive Compensation Filings",
    ),
    JargonRule(
        re.compile(r"\bFFATA\s+filings\b", re.IGNORECASE),
        "federal contractor pay filings",
        "Federal Funding Accountability and Transparency Act (FFATA) filings",
    ),
    JargonRule(
        re.compile(r"\bmanagement\s+and\s+general\s+(?:expenses|overhead)\b", re.IGNORECASE),
        "headquarters & admin overhead",
        "IRS Form 990 Part IX Management & General Overhead",
    ),
)

# Concise reader glossary exposed via GET /api/glossary and rendered in the UI Watchdogs Key.
PLAIN_TERMS_GLOSSARY: list[dict[str, str]] = [
    {
        "plain": "🔍 Congress's Watchdog (GAO)",
        "technical": "U.S. Government Accountability Office",
        "meaning": "Congress's independent referee checking whether federal agencies actually verified where taxpayer money went.",
    },
    {
        "plain": f"{SHIELD} Afghanistan Aid Watchdog (SIGAR)",
        "technical": "Special Inspector General for Afghanistan Reconstruction",
        "meaning": "Special federal detective team created by Congress to track U.S. reconstruction dollars in Afghanistan.",
    },
    {
        "plain": "🚨 USAID Internal Watchdog (USAID OIG)",
        "technical": "Office of Inspector General",
        "meaning": "Internal federal auditors and investigators running both management reviews and fraud probes.",
    },
    {
        "plain": "🇺🇦 Ukraine Gov Payroll & Pension Fund (PEACE)",
        "technical": "World Bank PEACE Trust Fund",
        "meaning": "World Bank account reimbursing Ukrainian public-sector salaries (teachers, first responders) and state pensions.",
    },
    {
        "plain": f"{SCISSORS} 2025 Federal Cuts Team (DOGE)",
        "technical": "Department of Government Efficiency (DOGE)",
        "meaning": "The 2025 federal cuts effort and public savings tracker we cross-check against real Treasury cash ledgers.",
    },
    {
        "plain": "💉 Global Vaccine Alliance (Gavi)",
        "technical": "Gavi, the Vaccine Alliance",
        "meaning": "International immunization alliance funded by multi-year U.S. and global donor pledges.",
    },
    {
        "plain": "👷 Employee Retirement Stock Plan (ESOP)",
        "technical": "ERISA Employee Stock Ownership Plan (DOL Form 5500)",
        "meaning": "Retirement stock owned by employees at private contractors like Chemonics, DAI, and Abt.",
    },
    {
        "plain": "📂 Public-Records Request (FOIA)",
        "technical": "Freedom of Information Act",
        "meaning": "The federal law letting any citizen or reporter demand the hidden files behind redacted government awards.",
    },
    {
        "plain": "🧾 Nonprofit Tax Filing (IRS 990) & 📋 Federal Grant Audit",
        "technical": "IRS Form 990 + Federal Single Audit (FAC)",
        "meaning": "Annual public tax filings and independent CPA grant audits showing real aid vs. headquarters overhead and insider deals.",
    },
    {
        "plain": "Promised vs. Cash Paid Out vs. Unused Credit Limit",
        "technical": "Obligations vs. Treasury File C Outlays vs. Award Ceiling",
        "meaning": "A contract's maximum credit limit is not cash in the bank. 'Canceled from the unspent tab' cancels unused promise credit, not a cash refund from a vendor.",
    },
]


def translate_plain_english(
    text: str,
    *,
    html_tooltips: bool = False,
    seen_cast: set[str] | None = None,
) -> str:
    """Translate federal budget, audit, and Form 990 jargon into everyday English.

    Expands each Cast-of-Characters acronym on first mention per card/block, shields
    replaced tokens from nested re-matching, and remains strictly idempotent.
    """
    if not text or not isinstance(text, str):
        return text

    stashed: list[_StashedSpan] = []
    suppressed_cast: set[str] = seen_cast if seen_cast is not None else set()

    # Pre-suppress any cast member whose expanded label is already present (idempotency).
    for cast_id, variants in CAST_REGISTRY.items():
        if any(v.plain in text for v in variants):
            suppressed_cast.add(cast_id)
            if cast_id in _SPECIFIC_OIG_IDS:
                suppressed_cast.add("OIG_GENERIC")

    def _stash(plain: str, raw: str, gloss: str) -> str:
        idx = len(stashed)
        stashed.append(_StashedSpan(plain=plain, raw=raw, official_gloss=gloss))
        return f"\x00SPAN_{idx}\x00"

    working = text

    # Pass 1: Cast of Characters (earliest non-parenthesized mention per cast_id wins).
    for cast_id, variants in CAST_REGISTRY.items():
        if cast_id in suppressed_cast:
            continue

        best: tuple[int, int, re.Match[str], CastVariant] | None = None
        for variant in variants:
            for m in variant.pattern.finditer(working):
                if _is_badge_wrapped(working, m.start(), m.end()):
                    continue
                cand_key = (m.start(), -m.end())
                if best is None or cand_key < (best[0], best[1]):
                    best = (m.start(), -m.end(), m, variant)
                break

        if best is None:
            continue

        _, _, match, winner = best
        suppressed_cast.add(cast_id)
        if cast_id in _SPECIFIC_OIG_IDS:
            suppressed_cast.add("OIG_GENERIC")

        raw_span = match.group(0)
        if winner.is_possessive:
            det = match.groupdict().get("det") or ""
            if det:
                prefix = det
            else:
                before = working[: match.start()]
                prefix = "The " if _CLAUSE_START_RE.search(before) else "the "
            rendered = f"{prefix}{winner.plain}"
        else:
            rendered = winner.plain

        token = _stash(rendered, raw_span, winner.official_gloss)
        working = working[: match.start()] + token + working[match.end() :]

    # Pass 2: Jargon phrases across remaining un-stashed text.
    for jrule in JARGON_RULES:
        out_parts: list[str] = []
        cursor = 0
        for m in jrule.pattern.finditer(working):
            if _is_badge_wrapped(working, m.start(), m.end()):
                continue
            before = working[: m.start()]
            out_parts.append(working[cursor : m.start()])
            raw_hit = m.group(0)
            target_plain = m.expand(jrule.plain) if "\\" in jrule.plain else jrule.plain
            rendered_jargon = _apply_case(
                raw_hit,
                target_plain,
                before,
                proper_trigger=jrule.proper_trigger,
            )
            out_parts.append(_stash(rendered_jargon, raw_hit, jrule.official_gloss))
            cursor = m.end()
        if cursor:
            out_parts.append(working[cursor:])
            working = "".join(out_parts)

    # Pass 3: Unpack stashed spans (plain text or XSS-safe <abbr> tooltips).
    out_chunks: list[str] = []
    for part in _TOKEN_SPLIT_RE.split(working):
        if part.startswith("\x00SPAN_") and part.endswith("\x00"):
            span = stashed[int(part[6:-1])]
            if html_tooltips:
                p_esc = html.escape(span.plain, quote=True)
                r_esc = html.escape(span.raw, quote=True)
                g_esc = html.escape(span.official_gloss, quote=True)
                out_chunks.append(
                    f'<abbr class="ledger-term" data-plain="{p_esc}" '
                    f'data-official="{r_esc}" title="Official ledger term: {g_esc}">'
                    f"{html.escape(span.plain)}</abbr>"
                )
            else:
                out_chunks.append(span.plain)
        else:
            out_chunks.append(html.escape(part) if html_tooltips else part)

    result = "".join(out_chunks)
    result = _AN_TO_A_RE.sub(r"\1\2\3", result)
    result = _A_TO_AN_RE.sub(r"\1n\2\3", result)
    return result


# Backwards-compatible alias used across workbench API and tests.
translate_federal_text = translate_plain_english


def translate_payload(
    obj: Any,
    *,
    key: str | None = None,
    seen_cast: set[str] | None = None,
    html_tooltips: bool = False,
) -> Any:
    """Recursively translate reader-facing strings with per-card first-mention cast scoping."""
    if key in _PRESERVE_KEYS:
        return obj
    if isinstance(obj, str):
        return translate_plain_english(obj, html_tooltips=html_tooltips, seen_cast=seen_cast)
    if isinstance(obj, list):
        # Each story card / lead row gets its own fresh per-card first-mention scope.
        if key in ("featured_stories", "leads", "dossier_digests"):
            return [translate_payload(item, seen_cast=set(), html_tooltips=html_tooltips) for item in obj]
        return [translate_payload(item, seen_cast=seen_cast, html_tooltips=html_tooltips) for item in obj]
    if isinstance(obj, dict):
        # Top-level drilldown response gets one shared first-mention scope across its sheet.
        scope = seen_cast if seen_cast is not None else (set() if "headline" in obj else None)
        return {
            k: translate_payload(v, key=str(k), seen_cast=scope, html_tooltips=html_tooltips)
            for k, v in obj.items()
        }
    return obj


_DOLLAR_TOKEN_RE = re.compile(r"\$[0-9][0-9.,]*(?:\s*(?:Billion|Million|Thousand|[BMK]))?", re.IGNORECASE)
_PCT_TOKEN_RE = re.compile(r"\b[0-9]+(?:\.[0-9]+)?%")
_DUAL_CURRENCY_RE = re.compile(r"original-year\s+dollars\s*\(\s*\$[^)]*(?:today's\s+dollars|2026\s+USD)", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?<!U\.S)(?<!Dept)(?<!Inc)(?<!Corp)(?<!St)(?<=[.!?])\s+")


def audit_prose_readability(
    text: str,
    *,
    max_dollars_per_sentence: int = 2,
    max_numbers_per_sentence: int = 3,
    max_words_per_sentence: int = 44,
) -> list[str]:
    """Flag 'number-soup' sentences, dual-currency stutters, and run-on walls of text.

    Used by automated CI tests so reader-facing investigative stories pivot to clear
    everyday meaning rather than chaining 4-10 dollar figures in one sentence.
    """
    if not text or not isinstance(text, str):
        return []
    issues: list[str] = []
    for sent in _SENT_SPLIT_RE.split(text.strip()):
        s = sent.strip()
        if not s:
            continue
        dollars = _DOLLAR_TOKEN_RE.findall(s)
        pcts = _PCT_TOKEN_RE.findall(s)
        words = len(s.split())
        if len(dollars) > max_dollars_per_sentence:
            issues.append(f"NUMBER_SOUP ({len(dollars)} dollar figures in 1 sentence): {s[:110]}")
        elif len(dollars) + len(pcts) > max_numbers_per_sentence:
            issues.append(f"NUMBER_SOUP ({len(dollars) + len(pcts)} dollar/percent figures in 1 sentence): {s[:110]}")
        if _DUAL_CURRENCY_RE.search(s):
            issues.append(f"DUAL_CURRENCY_STUTTER: {s[:110]}")
        if words > max_words_per_sentence:
            issues.append(f"RUN_ON_SENTENCE ({words} words > {max_words_per_sentence}): {s[:110]}")
    return issues
