"""Reader-Friendly Translation Layer for Federal Aid Codes & Accounting Jargon.

Translates raw federal agency codes (`USAID 072`, `State 019`, `DFC 077`), Treasury
ledger shorthand (`File C`, `Nominal Obligated`, `FIF Trustee`), and IRS/statutory
references (`Part VII-B`, `Schedule L`, `Section 7008`, `IRC Section 409(o)`) into
clear everyday reporting language across all reader-facing API payloads while
preserving exact award IDs, EINs, UEIs, and USAspending.gov links untouched.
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

# Ordered regex replacements (most specific phrases first)
_TRANSLATION_RULES: list[tuple[re.Pattern[str], str]] = [
    # Agency code combinations -> natural agency names
    (re.compile(r"\(\s*USAID\s*\(?072\)?\s*\+\s*State(?:\s+Dept\.?)?\s*\(?019\)?\s*\)", re.I), "(USAID and the U.S. State Department)"),
    (re.compile(r"\bUSAID\s*\(?072\)?\s*\+\s*State(?:\s+Dept\.?)?\s*\(?019\)?", re.I), "USAID & U.S. State Department"),
    (re.compile(r"\bState\s+Department\s*\(019,\s*not\s+USAID\s*072\)", re.I), "U.S. State Department (not USAID)"),
    (re.compile(r"\bState\s+Department\s*\(019\)", re.I), "U.S. State Department"),
    (re.compile(r"\bState\s+Dept\.?\s*\(019\)", re.I), "U.S. State Dept."),
    (re.compile(r"\bState\s*\(019\)|\bState\s+019\b", re.I), "U.S. State Dept."),
    (re.compile(r"\bUSAID\s*\(072\)|\bUSAID\s+072\b", re.I), "USAID"),
    (re.compile(r"\bDFC\s*/\s*OPIC\s*\(077\)|\bDFC\s*\(077\)|\bDFC\s+077\b", re.I), "U.S. Development Finance Corp."),
    # Treasury / USAspending accounting shorthand -> 5th-grade / grandmother-clear cash language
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
    # Plain-spoken translations of obligated / de-obligated / nominal / disbursed / credit-card limits / Form 990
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
    (re.compile(r"\b100%\s+disbursed\b", re.I), "100% paid out"),
    (re.compile(r"\bfully\s+disbursed\b", re.I), "100% paid out"),
    (re.compile(r"\bactually\s+disbursed\b", re.I), "actually paid out"),
    (re.compile(r"\bdisbursed\s+cash\b", re.I), "cash paid out"),
    (re.compile(r"\bUSAID\s+Disbursed\b"), "USAID Paid Out"),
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
    (re.compile(r"\bSchedule\s+R\s+affiliate\s+filings\b", re.I), "sister & subsidiary companies list"),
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
    (re.compile(r"\bappraised\s+(?:ESOP|worker|employee)\s+stock\b", re.I), "employee retirement stock"),
    (re.compile(r"\bESOP\s+drop\b", re.I), "employee retirement stock loss"),
    (re.compile(r"\bESOP\b", re.I), "employee-owned stock plan"),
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
    # Statutory / contract / IRS tax-form codes
    (re.compile(r"\s*\(P\.L\.\s*117-128\)", re.I), ""),
    (re.compile(r"\bSection\s+7008\s+Coup\s+State\b", re.I), "Post-Coup Military Junta"),
    (re.compile(r"\bSection\s+7008\b", re.I), "U.S. anti-coup aid law"),
    (re.compile(r"\bIRC\s+Section\s+409\(o\)", re.I), "federal ESOP payout rules"),
    (re.compile(r"\bForeign\s+Aid\s+Transparency\s+Act\s*\(FATAA\)", re.I), "2016 federal aid-transparency law"),
    (re.compile(r"\bState\s+19\.510\s+and\s+HHS\s+ORR\b", re.I), "State Dept. and HHS refugee resettlement grants"),
    (re.compile(r"\bMod\s+P00023\b", re.I), "An Aug 15, 2025 contract update"),
    (re.compile(r"\bPY2025\s+Form\s+5500\b", re.I), "2025 Labor Dept. Filing"),
    (re.compile(r"\bForm\s+5500\b", re.I), "Labor Dept. retirement filing"),
    (re.compile(r"\bPart\s+VII-B\s+contractor\s+list\b", re.I), "IRS top-contractor list"),
    (re.compile(r"\bPart\s+VII-B\b", re.I), "IRS top-contractor list"),
    (re.compile(r"\bIRS\s+Part\s+VII\s*/\s*FFATA\b", re.I), "IRS & federal pay filings"),
    (re.compile(r"\bSchedule\s+L\s+related-party\s+disclosures?\b", re.I), "IRS insider-deal disclosures"),
    (re.compile(r"\bIRS\s+Schedule\s+L\s+Insider\s+Deal\b", re.I), "IRS Insider-Deal Disclosure"),
    (re.compile(r"\bSchedule\s+L\s+insider\s+deal(s?)\b", re.I), r"IRS insider-deal disclosure\1"),
    (re.compile(r"\bSchedule\s+R\s+affiliate\s+filings\b", re.I), "IRS related-company filings"),
    (re.compile(r"\(Schedule\s+F\)", re.I), "(IRS overseas report)"),
    (re.compile(r"\(Line\s+11g\)", re.I), "(outside consultants)"),
    (re.compile(r"\bFFATA\s+filings\b", re.I), "federal contractor pay filings"),
    (re.compile(r"\bUSAspending\s+prime\s+awards\b", re.I), "federal award records"),
    # Watchdogs, funds & acronyms -> memorable emoji + plain-English nickname (idempotent, never double-wraps!)
    (re.compile(r"(?<!\()\bGAO\b(?!\))"), "🔍 Congress's Watchdog (GAO)"),
    (re.compile(r"(?<!\()\bSIGAR\b(?!\))"), "🛡️ Afghanistan Aid Watchdog (SIGAR)"),
    (re.compile(r"(?<!\()\bUSAID\s+OIG\b(?!\))"), "🚨 USAID Fraud Watchdog (OIG)"),
    (re.compile(r"\bDOGE\s+(?:receipt|termination)\s+wall\b", re.I), "✂️ 2025 Federal Cuts Tracker (DOGE)"),
    (re.compile(r"(?<!\()\bDOGE\b(?!\))"), "✂️ 2025 Cuts Tracker (DOGE)"),
    (re.compile(r"\bUkraine's\s+PEACE\s+(?:payroll\s+)?fund\b", re.I), "🇺🇦 Ukraine Payroll Fund (PEACE)"),
    (re.compile(r"\bUkraine\s+PEACE\s+budget\s+support\b", re.I), "🇺🇦 Ukraine Payroll Fund (PEACE)"),
    (re.compile(r"\bPEACE\s+reimbursements\b", re.I), "🇺🇦 Ukraine Payroll Fund (PEACE) payments"),
    (re.compile(r"\bPEACE\s+budget-support\s+data\b", re.I), "🇺🇦 Ukraine Payroll Fund (PEACE) payment data"),
    (re.compile(r"\bAfghanistan's\s+ARTF\b", re.I), "🏛️ Afghan Reconstruction Fund (ARTF)"),
    (re.compile(r"\bWorld\s+Bank\s*\(ARTF\)", re.I), "🏛️ World Bank Afghan Fund (ARTF)"),
    (re.compile(r"\bFOIA\s+requests\b", re.I), "📂 Public-Records Requests (FOIA)"),
    (re.compile(r"\bFOIA\s+targets\b", re.I), "📂 Public-Records Targets (FOIA)"),
    (re.compile(r"\bFOIA\s+request\b", re.I), "📂 Public-Records Request (FOIA)"),
    (re.compile(r"\bIRS\s+Form\s+990\b", re.I), "🧾 Charity Tax Return (IRS 990)"),
    (re.compile(r"(?<!IRS\s)\bForm\s+990\b", re.I), "🧾 Charity Tax Return (IRS 990)"),
    (re.compile(r"\bIndependent\s+CPA\s+auditors\b", re.I), "✅ Independent Outside Auditors"),
    (re.compile(r"\bSingle\s+Audit\b", re.I), "✅ Federal Outside Audit"),
    (re.compile(r"\bverification\s+gaps\b", re.I), "double-checking gaps"),
    (re.compile(r"(?<!\()\bCGIAR\b(?!\))"), "🌱 Global Crop Research Fund (CGIAR)"),
    (re.compile(r"(?<!\()\bGPE\b(?!\))"), "📚 Global Education Fund (GPE)"),
    (re.compile(r"(?<!\()\bWFP\b(?!\))"), "🌾 UN World Food Programme (WFP)"),
    (re.compile(r"(?<!\()\bHHS\b(?!\))"), "🏥 U.S. Health Dept. (HHS)"),
    (re.compile(r"\bSenate\s+LDA\b", re.I), "🏛️ Senate Lobbying Filings"),
]

# Concise reader glossary exposed via GET /api/glossary and rendered in the UI Plain-Terms Key
PLAIN_TERMS_GLOSSARY: list[dict[str, str]] = [
    {
        "plain": "USAID",
        "technical": "Agency Code 072",
        "meaning": "The U.S. Agency for International Development, which runs foreign humanitarian, health, and development grants.",
    },
    {
        "plain": "U.S. State Department",
        "technical": "Agency Code 019",
        "meaning": "Handles U.S. embassies, UN peacekeeping dues, refugee resettlement, and diplomatic contracts. Kept separate from USAID so embassy guard contracts never mix with foreign aid.",
    },
    {
        "plain": "Total Promised vs. Cash Paid Out",
        "technical": "Nominal Obligations vs. Treasury File C Outlays",
        "meaning": "'Promised' (obligated) is the money the government signed on paper. 'Cash Paid Out' is money that actually left the Treasury. '$0 in new money promised' means not a single new dollar was added.",
    },
    {
        "plain": "Inflation-Adjusted (2026 $)",
        "technical": "Constant 2026 CPI-Adjusted USD",
        "meaning": "Historical dollars converted into today's purchasing power so a 2005 grant can be compared fairly with a 2025 grant.",
    },
    {
        "plain": "World Bank Escrow Account",
        "technical": "Financial Intermediary Fund (FIF) Trustee",
        "meaning": "A trust account where the World Bank holds donor money on a low cost-recovery basis (separate from 6.5%–13% UN agency operating overhead).",
    },
    {
        "plain": "U.S. Anti-Coup Aid Law",
        "technical": "Foreign Operations Act Section 7008",
        "meaning": "Bars direct U.S. aid 'to the government of' a country after a military coup, while allowing emergency food/humanitarian relief and democracy aid through outside NGOs and UN agencies.",
    },
    {
        "plain": "🔍 Congress's Watchdog (GAO)",
        "technical": "U.S. Government Accountability Office",
        "meaning": "Think of them as Congress's independent referee: they check whether federal agencies actually verified where taxpayer money went.",
    },
    {
        "plain": "🛡️ Afghanistan Aid Watchdog (SIGAR)",
        "technical": "Special Inspector General for Afghanistan Reconstruction",
        "meaning": "The special federal detective team created by Congress solely to track U.S. reconstruction money in Afghanistan.",
    },
    {
        "plain": "🇺🇦 Ukraine Payroll Fund (PEACE)",
        "technical": "World Bank PEACE Trust Fund",
        "meaning": "A World Bank pass-through account used by the U.S. to reimburse Ukrainian government salaries (teachers, firefighters, nurses, and pensions).",
    },
    {
        "plain": "✂️ 2025 Cuts Tracker (DOGE)",
        "technical": "DOGE Receipt / Termination Wall",
        "meaning": "The public list of canceled federal contracts and grants published starting in early 2025, which we cross-check against actual Treasury cash ledgers.",
    },
    {
        "plain": "📂 Public-Records Request (FOIA)",
        "technical": "Freedom of Information Act",
        "meaning": "The federal law that lets any citizen or reporter demand the hidden paperwork behind 'Undisclosed' or redacted government awards.",
    },
    {
        "plain": "🧾 Charity Tax Return (IRS 990) & ✅ Federal Outside Audit",
        "technical": "IRS Form 990 + Federal Single Audit (FAC)",
        "meaning": "Annual public tax forms and independent CPA checks that show how much a charity spent on actual aid vs. headquarters overhead and insider deals.",
    },
]


def translate_federal_text(text: str) -> str:
    """Translate raw federal agency codes and accounting shorthand in reader-facing copy."""
    if not text or not isinstance(text, str):
        return text
    out = text
    for pat, repl in _TRANSLATION_RULES:
        out = pat.sub(repl, out)
    # Clean any accidental double spaces introduced by removing parenthetical citations
    out = re.sub(r" {2,}", " ", out)
    out = re.sub(r"\s+([,.;:])", r"\1", out)
    return out.strip()


def translate_payload(obj: Any, *, key: str | None = None) -> Any:
    """Recursively translate reader-facing strings inside an API response dict/list."""
    if key in _PRESERVE_KEYS:
        return obj
    if isinstance(obj, str):
        return translate_federal_text(obj)
    if isinstance(obj, list):
        return [translate_payload(item) for item in obj]
    if isinstance(obj, dict):
        return {k: translate_payload(v, key=str(k)) for k, v in obj.items()}
    return obj
