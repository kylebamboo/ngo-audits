"""Reader-Friendly Translation Layer for Federal Aid Codes & Accounting Jargon.

Translates raw federal agency codes (`USAID 072`, `State 019`, `DFC 077`), Treasury
ledger shorthand (`File C`, `Nominal Obligated`, `FIF Trustee`), contract credit-limit
terms, IRS Form 990 letters, and Washington watchdogs (`GAO`, `SIGAR`, `OIG`, `PEACE`,
`ARTF`, `DOGE`, `FOIA`, `Gavi`, `ESOP`, `IBRD`, `FEC`, `Super PAC`) into clear
everyday reporting language.

Key engineering safeguards:
  - Expands each emoji + nickname Cast Member ONCE per card/dossier (`seen_cast`),
    keeping repeat mentions in the same card crisp (`GAO`, `DOGE`, `PEACE`).
  - Consumes optional trailing duplicate nouns (`FOIA request`, `Form 990 filing`,
    `PEACE trust fund`) to prevent stutters.
  - Matches `PEACE` strictly case-sensitively so 'Peace Corps' is never touched.
  - Smooths possessives (`GAO's`, `DOGE's`, `Gavi's`).
  - Uses explicit `\uFE0F` color variation selectors on `🛡️`, `✂️`, `🏛️`, `📋`.
  - Preserves machine IDs (`award_id`, `ein`, `uei`, `usaspending_url`, `markdown`).
"""

from __future__ import annotations

import re
from typing import Any

# Keys that MUST NEVER be altered because they carry exact machine identifiers, URLs, or technical appendices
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

# Always-on terminology rules (agency codes, Treasury cash vs. credit limits, Form 990 letters)
_BASE_TRANSLATION_RULES: list[tuple[re.Pattern[str], str]] = [
    # Agency code combinations -> natural agency names
    (re.compile(r"\(\s*USAID\s*\(?072\)?\s*\+\s*State(?:\s+Dept\.?)?\s*\(?019\)?\s*\)", re.I), "(USAID and the U.S. State Department)"),
    (re.compile(r"\bUSAID\s*\(?072\)?\s*\+\s*State(?:\s+Dept\.?)?\s*\(?019\)?", re.I), "USAID & U.S. State Department"),
    (re.compile(r"\bState\s+Department\s*\(019,\s*not\s+USAID\s*072\)", re.I), "U.S. State Department (not USAID)"),
    (re.compile(r"\bState\s+Department\s*\(019\)", re.I), "U.S. State Department"),
    (re.compile(r"\bState\s+Dept\.?\s*\(019\)", re.I), "U.S. State Dept."),
    (re.compile(r"\bState\s*\(019\)|\bState\s+019\b", re.I), "U.S. State Dept."),
    (re.compile(r"\bUSAID\s*\(072\)|\bUSAID\s+072\b", re.I), "USAID"),
    (re.compile(r"\bDFC\s*/\s*OPIC\s*\(077\)|\bDFC\s*\(077\)|\bDFC\s+077\b", re.I), "U.S. Development Finance Corp."),
    # Treasury / USAspending accounting shorthand -> clear cash vs. inflation language
    (re.compile(r"\bTreasury\s+File\s+C\s+Actual\s+Outlays\b", re.I), "cash actually paid out by the Treasury"),
    (re.compile(r"\bActual\s+Outlays\s*\(File\s*C\)", re.I), "Cash Actually Paid Out"),
    (re.compile(r"\brecorded\s+Treasury\s+File\s+C\s+outlays\b", re.I), "cash actually paid out by the Treasury"),
    (re.compile(r"\bactual\s+Treasury\s+File\s+C\s+outlays\b", re.I), "cash actually paid out by the Treasury"),
    (re.compile(r"\bFile\s+C\s+outlays\b", re.I), "cash actually paid out"),
    (re.compile(r"\bActual\s*/\s*Eff\.\s*Outlays\b", re.I), "Cash Paid Out"),
    (re.compile(r"\bActual\s+Outlays\b", re.I), "Cash Paid Out"),
    (re.compile(r"\bDATA\s+Act\s+File\s+C\s+reporting\b", re.I), "2017 federal payment-tracking rules"),
    (re.compile(r"\bPre-2017\s+File\s+C\s+reporting\s+(?:era|gap)\b", re.I), "before 2017 payment tracking began"),
    (re.compile(r"\bpre-File\s+C\s+era\b", re.I), "before 2017 payment tracking"),
    (re.compile(r"\bNominal\s+Obligated\b", re.I), "Promised (Original-Year $)"),
    (re.compile(r"\bTotal\s+Nominal\b", re.I), "Total (Original-Year $)"),
    (re.compile(r"\bVisible\s+WB\s+Nominal\b", re.I), "World Bank (Original-Year $)"),
    (re.compile(r"\bNominal\s*\+\s*actual\s+Treasury\s+cash\s+paid\s+out\b", re.I), "Original-Year $ vs. Cash Paid Out"),
    (re.compile(r"\bNominal:\s*", re.I), "Original-Year $: "),
    (re.compile(r"\bOutlays:\s*", re.I), "Cash Paid Out: "),
    (re.compile(r"\b2026\s+CPI-Adjusted\b", re.I), "Today's Dollars (Inflation-Adjusted)"),
    (re.compile(r"\bFAIN:\s*", re.I), "Federal Award ID: "),
    # Obligated / de-obligated / nominal / disbursed / credit-card limits
    (re.compile(r"\(\s*\$0(?:\.00)?\s+obligated\s+after\s+Aug\s+2021\s*\)", re.I), "(not a single new dollar promised after Aug 2021)"),
    (re.compile(r"\(\s*\$0(?:\.00)?\s+obligated\s+after\s*\)", re.I), "(not a single new dollar added after)"),
    (re.compile(r";\s*\$0(?:\.00)?\s+obligated\s+after\s+Aug\s+2021", re.I), "; $0 in new money promised after Aug 2021"),
    (re.compile(r"\$0(?:\.00)?\s+was\s+obligated\s+after\b", re.I), "$0 in new money was promised after"),
    (re.compile(r"\$0(?:\.00)?\s+obligated\s+after\b", re.I), "$0 in new money promised after"),
    (re.compile(r"\bde-obligated\b", re.I), "canceled from the unspent tab"),
    (re.compile(r"\bde-obligation\b", re.I), "unspent-tab cancellation"),
    (re.compile(r"\bnever\s+obligated\b", re.I), "never actually approved or funded"),
    (re.compile(r"\bever\s+obligated\s+onto\b", re.I), "ever put onto"),
    (re.compile(r"\bobligated\s+onto\b", re.I), "put onto"),
    (re.compile(r"\bobligated\s+dollars\b", re.I), "promised dollars"),
    (re.compile(r"\bnet\s+nominal\s+obligations\b", re.I), "new funding promised (original-year dollars)"),
    (re.compile(r"\bnominal\s+obligations\b", re.I), "promised funding (original-year dollars)"),
    (re.compile(r"\bnew\s+USAID\s+obligations\b", re.I), "new USAID funding"),
    (re.compile(r"\bpost-Assad\s+obligations\s+drop\b", re.I), "post-Assad funding drops"),
    (re.compile(r"\bpost-Assad\s+obligations\b", re.I), "post-Assad funding"),
    (re.compile(r"\bhistorical\s+obligations\b", re.I), "earlier promised funding"),
    (re.compile(r"\bunliquidated\s+obligations?\b|\bULO\b", re.I), "promised money still sitting unspent"),
    (re.compile(r"\bobligated\b", re.I), "promised"),
    (re.compile(r"\bobligations\b", re.I), "promised funding"),
    (re.compile(r"\bUSAID\s+Disbursed\b"), "USAID Paid Out"),
    (re.compile(r"\b100%\s+disbursed\b", re.I), "100% paid out"),
    (re.compile(r"\bfully\s+disbursed\b", re.I), "100% paid out"),
    (re.compile(r"\bactually\s+disbursed\b", re.I), "actually paid out"),
    (re.compile(r"\bdisbursed\s+cash\b", re.I), "cash paid out"),
    (re.compile(r"\bdisbursed\b", re.I), "paid out"),
    (re.compile(r"\bnominal\s+promised\b", re.I), "promised (original-year dollars)"),
    (re.compile(r"\s+nominal\b", re.I), " (original-year dollars)"),
    (re.compile(r"\bnominal\s+", re.I), "original-year "),
    # Credit-card limits & federal contract jargon
    (re.compile(r"\bpaper\s+maximum\s+ceilings\b", re.I), "maximum credit limits (spending caps, not cash)"),
    (re.compile(r"\bpaper\s+ceilings\b", re.I), "maximum credit limits"),
    (re.compile(r"\bunspent\s+paper\s+ceilings\b", re.I), "unused credit-limit headroom"),
    (re.compile(r"\bunused\s+ceiling\b|\bunfunded\s+ceiling\b|\bunfunded\s+cap\b|\bunexercised\s+options?\b", re.I), "unused credit-limit headroom"),
    (re.compile(r"\bbase\s+and\s+all\s+options\b|\baward\s+ceiling\b|\bcontract\s+ceiling\b", re.I), "maximum credit limit (spending cap, not cash)"),
    (re.compile(r"\bcooperative\s+agreement\b", re.I), "federal grant"),
    (re.compile(r"\bdelivery\s+order\b", re.I), "individual purchase order"),
    (re.compile(r"\bIDIQ\b|\bGWAC\b", re.I), "pre-approved vendor catalog"),
    # Form 990 letters & charity jargon
    (re.compile(r"\b501\(c\)\(3\)\s+charit(y|ies)\b", re.I), r"tax-exempt charit\1"),
    (re.compile(r"\b501\(c\)\(3\)\b", re.I), "tax-exempt charity"),
    (re.compile(r"\bPart\s+VII-A\b", re.I), "executive & board pay list"),
    (re.compile(r"\bPart\s+VII-B\s+contractor\s+list\b", re.I), "top outside contractors list"),
    (re.compile(r"\bPart\s+VII-B\b", re.I), "top outside contractors list"),
    (re.compile(r"\bSchedule\s+I\b", re.I), "grants passed along to other groups"),
    (re.compile(r"\bSchedule\s+L\s+related-party\s+disclosures?\b", re.I), "insider & family business deals list"),
    (re.compile(r"\bIRS\s+Schedule\s+L\s+Insider\s+Deal\b", re.I), "Insider & Family Business Deal"),
    (re.compile(r"\bSchedule\s+L\s+insider\s+deal(s?)\b", re.I), r"insider & family business deal\1"),
    (re.compile(r"\bSchedule\s+R\s+affiliate\s+filings\b", re.I), "sister & subsidiary companies list"),
    (re.compile(r"\(Schedule\s+F\)", re.I), "(IRS overseas report)"),
    (re.compile(r"\(Line\s+11g\)", re.I), "(outside consultants)"),
    (re.compile(r"\bIRS\s+Part\s+VII\s*/\s*FFATA\b", re.I), "IRS & federal pay filings"),
    (re.compile(r"\bFFATA\s+filings\b", re.I), "federal contractor pay filings"),
    (re.compile(r"\bmanagement\s+and\s+general\s+(?:expenses|overhead)\b", re.I), "headquarters & admin overhead"),
    (re.compile(r"\bNICRA\b", re.I), "overhead markup rate"),
    (re.compile(r"\bpass-through\s+accounts?\b", re.I), "middleman bank accounts"),
    (re.compile(r"\bpass-through\b", re.I), "middleman transfer"),
    (re.compile(r"'Miscellaneous\s+Foreign\s+Awardees'", re.I), "'recipient name hidden on public government records'"),
    (re.compile(r"\btranches\b", re.I), "installments"),
    (re.compile(r"\btranche\b", re.I), "installment"),
    (re.compile(r"\bon-budget\s+Afghan\s+ministries\b", re.I), "Afghan government accounts directly"),
    (re.compile(r"\boff-budget\s+through\b", re.I), "around the regime through"),
    (re.compile(r"\boff-budget\s+humanitarian\b", re.I), "non-government humanitarian"),
    (re.compile(r"\boff-budget\b", re.I), "outside government accounts"),
    (re.compile(r"\bcloseout\s+mod\b", re.I), "closeout paperwork"),
    (re.compile(r"\bfunding\s+mods\b", re.I), "funding additions"),
    (re.compile(r"\bcost-recovery\s+treasury\s+(?:fees|basis)\b", re.I), "at-cost bank handling fees"),
    (re.compile(r"\bcost-recovery\s+financial\s+trustee\b", re.I), "at-cost bank escrow holder"),
    (re.compile(r"\bresidual\s+Afghan\s+funds\b", re.I), "leftover Afghan funds"),
    (re.compile(r"\bresidual\s+funds\b", re.I), "leftover funds"),
    (re.compile(r"\bdelayed\s+executive\s+coup\s+certifications\b", re.I), "slow White House coup rulings"),
    (re.compile(r"\bcheckpoint/FX\s+diversion\s+risks?\b", re.I), "checkpoint tolls and currency-exchange skimming"),
    (re.compile(r"\bcheckpoint\s+or\s+FX\s+diversion\s+risk\b", re.I), "checkpoint tolls and currency-exchange skimming"),
    (re.compile(r"\bverification\s+gaps\b", re.I), "double-checking gaps"),
    (re.compile(r"\bnotwithstanding\s+authorities\b", re.I), "emergency-aid exceptions"),
    (re.compile(r"'notwithstanding'\s+humanitarian", re.I), "emergency humanitarian"),
    (re.compile(r"\bnom\b", re.I), "original-year $"),
    # World Bank & UN multilateral jargon
    (re.compile(r"\bFinancial\s+Intermediary\s+Fund\s*\(FIF\)\s+trustee\b", re.I), "bank escrow trustee"),
    (re.compile(r"\bFinancial\s+Intermediary\s+Funds?\s*\(FIFs?\)", re.I), "World Bank escrow accounts"),
    (re.compile(r"\bFinancial\s+Intermediary\s+Fund\b", re.I), "World Bank escrow account"),
    (re.compile(r"\bFIF\s+trustee\s+accounts?\b", re.I), "World Bank escrow accounts"),
    (re.compile(r"\bFIF\s+trustee\b", re.I), "Bank Escrow Account"),
    (re.compile(r"\bPandemic\s+Fund\s+FIF\b", re.I), "Pandemic Fund escrow account"),
    (re.compile(r"\bPandemic\s+Preparedness\s*&\s*Response\s+FIF\b", re.I), "Pandemic Preparedness & Response Escrow Fund"),
    (re.compile(r"\bSovereign\s+Reimbursement\b", re.I), "Direct Gov. Payroll"),
    # Statutory & contract codes
    (re.compile(r"\s*\(P\.L\.\s*117-128\)", re.I), ""),
    (re.compile(r"\bSection\s+7008\s+Coup\s+State\b", re.I), "Post-Coup Military Junta"),
    (re.compile(r"\bSection\s+7008\b", re.I), "U.S. anti-coup aid law"),
    (re.compile(r"\bIRC\s+Section\s+409\(o\)", re.I), "federal ESOP payout rules"),
    (re.compile(r"\bForeign\s+Aid\s+Transparency\s+Act\s*\(FATAA\)", re.I), "2016 federal aid-transparency law"),
    (re.compile(r"\bState\s+19\.510\s+and\s+HHS\s+ORR\b", re.I), "State Dept. and HHS refugee resettlement grants"),
    (re.compile(r"\bMod\s+P00023\b", re.I), "An Aug 15, 2025 contract update"),
    (re.compile(r"\bPY2025\s+Form\s+5500\b", re.I), "2025 Labor Dept. Filing"),
    (re.compile(r"\bForm\s+5500\b", re.I), "Labor Dept. retirement filing"),
    (re.compile(r"\bUSAspending\s+prime\s+awards\b", re.I), "federal award records"),
]

# First-mention-per-card Cast of Characters rules:
# Tuple: (cast_key, compiled_regex, first_mention_replacement)
# Each cast_key expands AT MOST ONCE per card/dossier (count=1) so repeat mentions stay breezy!
# Longest-match ordering & strict case sensitivity on `PEACE` prevent false matches ('Peace Corps').
_CAST_FIRST_MENTION_RULES: list[tuple[str, re.Pattern[str], str]] = [
    # Inspectors General (longest match FIRST before standalone OIG)
    ("USAID_OIG", re.compile(r"(?<!\()\bUSAID\s+OIG\b(?!\))"), "🚨 USAID Internal Watchdog (OIG)"),
    ("STATE_OIG", re.compile(r"(?<!\()\bState\s+OIG\b(?!\))"), "🚨 State Dept. Internal Watchdog (OIG)"),
    ("HHS_OIG", re.compile(r"(?<!\()\bHHS\s+OIG\b(?!\))"), "🚨 Health Dept. Internal Watchdog (OIG)"),
    # GAO (handle possessive cleanly before bare GAO)
    ("GAO", re.compile(r"(?<!\()\bGAO's\b(?!\))"), "the 🔍 Congressional Watchdog's (GAO)"),
    ("GAO", re.compile(r"(?<!\()\bGAO\b(?!\))"), "🔍 Congress's Watchdog (GAO)"),
    # SIGAR (explicit \uFE0F color variation selector)
    ("SIGAR", re.compile(r"(?<!\()\bSIGAR's\b(?!\))"), "the \U0001F6E1\uFE0F Afghanistan Aid Watchdog's (SIGAR)"),
    ("SIGAR", re.compile(r"(?<!\()\bSIGAR\b(?!\))"), "\U0001F6E1\uFE0F Afghanistan Aid Watchdog (SIGAR)"),
    # DOGE (noun phrase wall/tracker vs actor team; explicit \uFE0F on scissors)
    ("DOGE", re.compile(r"\bDOGE\s+(?:receipt|termination)\s+wall\b", re.I), "\u2702\uFE0F 2025 Federal Cuts Tracker (DOGE)"),
    ("DOGE", re.compile(r"(?<!\()\bDOGE's\b(?!\))"), "the \u2702\uFE0F 2025 Federal Cuts Team's (DOGE)"),
    ("DOGE", re.compile(r"(?<!\()\bDOGE\b(?!\))"), "\u2702\uFE0F 2025 Federal Cuts Team (DOGE)"),
    # PEACE — strictly CASE-SENSITIVE so 'Peace Corps' / 'peace talks' NEVER match!
    ("PEACE", re.compile(r"\bUkraine(?:'s)?\s+PEACE(?:\s+(?:payroll\s+fund|budget\s+support|trust\s+fund|fund))?\b"), "🇺🇦 Ukraine Gov Payroll & Pension Fund (PEACE)"),
    ("PEACE", re.compile(r"(?<!\()\bPEACE(?:\s+(?:reimbursements|budget-support\s+data|trust\s+fund|fund))?\b(?!\))"), "🇺🇦 Ukraine Gov Payroll & Pension Fund (PEACE)"),
    # ARTF (explicit \uFE0F on classical building)
    ("ARTF", re.compile(r"\bAfghanistan's\s+ARTF\b", re.I), "\U0001F3DB\uFE0F Afghan Reconstruction Fund (ARTF)"),
    ("ARTF", re.compile(r"\bWorld\s+Bank\s*\(ARTF\)", re.I), "\U0001F3DB\uFE0F World Bank Afghan Fund (ARTF)"),
    ("ARTF", re.compile(r"(?<!\()\bARTF\b(?!\))"), "\U0001F3DB\uFE0F Afghan Reconstruction Fund (ARTF)"),
    # World Bank IBRD / IDA
    ("IBRD", re.compile(r"(?<!\()\b(?:IBRD\s*/\s*IDA|IBRD)\b(?!\))"), "🏦 World Bank (IBRD)"),
    # Gavi (handle possessive + consume optional ", the Vaccine Alliance")
    ("GAVI", re.compile(r"(?<!\()\bGavi's\b(?!\))"), "💉 Global Vaccine Alliance's (Gavi)"),
    ("GAVI", re.compile(r"(?<!\()\bGavi(?:,\s+the\s+Vaccine\s+Alliance)?\b(?!\))"), "💉 Global Vaccine Alliance (Gavi)"),
    # ESOP (consume optional 'stock' phrases cleanly)
    ("ESOP", re.compile(r"\bappraised\s+ESOP\s+stock\b", re.I), "👷 Employee Retirement Stock Plan (ESOP)"),
    ("ESOP", re.compile(r"\bESOP\s+drop\b", re.I), "👷 Employee Retirement Stock Plan (ESOP) drop"),
    ("ESOP", re.compile(r"(?<!\()\bESOPs?\b(?!\))"), "👷 Employee Retirement Stock Plan (ESOP)"),
    # FOIA (consume trailing 'request(s)' or 'targets' to avoid stutters!)
    ("FOIA", re.compile(r"\bFOIA\s+targets\b", re.I), "📂 Public-Records Targets (FOIA)"),
    ("FOIA", re.compile(r"(?<!\()\bFOIA(?:\s+requests?)?\b(?!\))", re.I), "📂 Public-Records Request (FOIA)"),
    # IRS Form 990 (consume trailing 'returns?' / 'filings?' to avoid stutters!)
    ("FORM990", re.compile(r"\b(?:IRS\s+)?Form\s+990(?:\s+(?:returns?|filings?))?\b", re.I), "🧾 Nonprofit Tax Filing (IRS 990)"),
    # Single Audit & Independent CPA Auditors (📋 / 🧮 — NEVER ✅ green checkmark!)
    ("CPA_AUDIT", re.compile(r"\bIndependent\s+CPA\s+auditors\b", re.I), "🧮 Independent CPA Auditors"),
    ("SINGLE_AUDIT", re.compile(r"\b(?:federal\s+)?Single\s+Audits?\b", re.I), "📋 Federal Grant Audit (Single Audit)"),
    # Political giving & Lobbying
    ("SUPER_PAC", re.compile(r"(?<!\()\bSuper\s+PACs?\b(?!\))", re.I), "📣 Unlimited-Donations Political Group (Super PAC)"),
    ("FEC", re.compile(r"(?<!\()\bFEC\b(?!\))"), "🗳️ Federal Campaign Records (FEC)"),
    ("SENATE_LDA", re.compile(r"\bSenate\s+LDA(?:\s+(?:lobbying\s+)?filings?)?\b", re.I), "\U0001F3DB\uFE0F Senate Lobbying Filings"),
    # Multilateral & Domestic Agencies
    ("CGIAR", re.compile(r"(?<!\()\bCGIAR\b(?!\))"), "🌱 Global Crop Research Fund (CGIAR)"),
    ("GPE", re.compile(r"(?<!\()\bGPE\b(?!\))"), "📚 Global Education Fund (GPE)"),
    ("WFP", re.compile(r"(?<!\()\bWFP\b(?!\))"), "🌾 UN World Food Programme (WFP)"),
    ("HHS", re.compile(r"(?<!\()\bHHS\b(?!\))"), "🏥 U.S. Health Dept. (HHS)"),
    # USAspending (never match inside a URL like https://www.usaspending.gov)
    ("USASPENDING", re.compile(r"(?<!/)(?<!\.)\bUSAspending(?:\.gov)?\b(?!/)"), "💵 Official Federal Spending Ledger (USAspending.gov)"),
]

# Concise reader glossary exposed via GET /api/glossary and rendered in the UI Plain-Terms Key
PLAIN_TERMS_GLOSSARY: list[dict[str, str]] = [
    {
        "plain": "🔍 Congress's Watchdog (GAO)",
        "technical": "U.S. Government Accountability Office",
        "meaning": "Congress's independent referee checking whether federal agencies actually verified where taxpayer money went.",
    },
    {
        "plain": "\U0001F6E1\uFE0F Afghanistan Aid Watchdog (SIGAR)",
        "technical": "Special Inspector General for Afghanistan Reconstruction",
        "meaning": "Special federal detective team created by Congress to track U.S. reconstruction dollars in Afghanistan.",
    },
    {
        "plain": "🚨 USAID Internal Watchdog (OIG)",
        "technical": "Office of Inspector General",
        "meaning": "Internal federal auditors and investigators running both management reviews and fraud probes.",
    },
    {
        "plain": "🇺🇦 Ukraine Gov Payroll & Pension Fund (PEACE)",
        "technical": "World Bank PEACE Trust Fund",
        "meaning": "World Bank account reimbursing Ukrainian public-sector salaries (teachers, first responders) and state pensions.",
    },
    {
        "plain": "\u2702\uFE0F 2025 Federal Cuts Team (DOGE)",
        "technical": "DOGE Termination & Receipt Wall",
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


def translate_federal_text(text: str, *, seen_cast: set[str] | None = None) -> str:
    """Translate raw federal codes & jargon; expand each Cast Member emoji/nickname once per seen_cast scope."""
    if not text or not isinstance(text, str):
        return text
    out = text
    # 1. Apply always-on agency, cash, credit-limit & Form 990 translations
    for pat, repl in _BASE_TRANSLATION_RULES:
        out = pat.sub(repl, out)

    # 2. Apply first-mention-per-card Cast of Characters expansions
    scoped_seen = seen_cast if seen_cast is not None else set()
    for cast_key, pat, repl in _CAST_FIRST_MENTION_RULES:
        if cast_key in scoped_seen:
            continue
        new_out, n_subs = pat.subn(repl, out, count=1)
        if n_subs > 0:
            out = new_out
            scoped_seen.add(cast_key)

    # Clean double spaces or stray punctuation spacing
    out = re.sub(r" {2,}", " ", out)
    out = re.sub(r"\s+([,.;:])", r"\1", out)
    return out.strip()


def translate_payload(
    obj: Any,
    *,
    key: str | None = None,
    seen_cast: set[str] | None = None,
) -> Any:
    """Recursively translate reader-facing strings with per-card first-mention cast scoping."""
    if key in _PRESERVE_KEYS:
        return obj
    if isinstance(obj, str):
        return translate_federal_text(obj, seen_cast=seen_cast)
    if isinstance(obj, list):
        # Each story card / lead row gets its own fresh per-card first-mention scope!
        if key in ("featured_stories", "leads", "dossier_digests"):
            return [translate_payload(item, seen_cast=set()) for item in obj]
        return [translate_payload(item, seen_cast=seen_cast) for item in obj]
    if isinstance(obj, dict):
        # Top-level drilldown response gets one shared first-mention scope across its sheet
        scope = seen_cast if seen_cast is not None else (set() if "headline" in obj else None)
        return {k: translate_payload(v, key=str(k), seen_cast=scope) for k, v in obj.items()}
    return obj
