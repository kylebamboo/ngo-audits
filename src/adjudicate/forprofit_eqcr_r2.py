"""Round-2 EQCR (Engagement Quality Control Review) for Private Beltway ESOP Primes (`v1.4`).

Runs blinded Round-2 cross-examination across the 3 labs (#ngo-usaid-codex gpt-6.2-sol,
#ngo-usaid-neon gemini-4-neon-high, #ngo-usaid-deepseek deepseek-flash — ZERO Claude) on the
three `PRIVATE_ERISA_ESOP_FILER` `CROSS_EXAM` packets (Chemonics, DAI Global, Abt Global),
supplying verified Round-2 documentary addenda:
  - Raw FPDS `CONT_IDV` modification rows (`SUM(base_and_all_options_value)` vs `MAX()`)
  - Exact same-`(spons_dfe_ein, spons_dfe_pn)` plan-level continuity (`2022-2025`)
  - Full DOL `Schedule H` decomposition (`NET_INCOME_AMT`, `TOT_DISTRIB_BNFT_AMT`, `TOT_TRANSFERS_TO/FROM_AMT`)
Applies the `VERIFIED_DRIFT_PENDING_PBC` promotion rule when `2/3` confirm structural drift and
`1/3` holds out strictly on non-public ERISA § 3(18) / IRC § 409(h) PBC documents.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import psycopg

from adjudicate.acp_client import (
    ACPLabSpec,
    ACPSessionClient,
    _extract_json_object,
    default_three_lab_specs,
)
from adjudicate.router import route_three_lab_verdicts
from adjudicate.schemas import LabChannel, VerdictJSON
from common.config import ARTIFACTS_DIR, DATA_DIR, DATABASE_URL, REPO_ROOT
from harvester.transport import save_content_addressed

ENGAGEMENTS_DIR = ARTIFACTS_DIR / "engagements"
DOSSIERS_DIR = DATA_DIR / "dossiers"

# Verified Round-2 documentary addenda extracted directly from raw FPDS mods & DOL EBSA Schedule H ZIPs
ROUND2_VERIFIED_ADDENDA: dict[str, dict[str, Any]] = {
    "chemonics": {
        "display_name": "Chemonics International Inc. (ESOP)",
        "ghsc_psm_fpds_ceiling_verification": {
            "idv_unique_award_id": "CONT_IDV_AIDOAAI1500004_7200",
            "finding": "CODE_AS_MEMORY_BUG_RESOLVED_NOT_OVER_CEILING",
            "mod_0_2015_04_15_base_and_all_options_usd": 9_500_000_000.0,
            "mod_13_2024_06_11_action_W_bridge_raise_usd": 3_212_740_000.0,
            "sum_authorized_ceiling_usd": 12_712_710_000.0,
            "children_net_obligated_usd": 10_789_953_740.84,
            "true_unexercised_headroom_usd": 1_922_756_259.16,
            "explanation": (
                "Raw FPDS transaction base_and_all_options_value is a per-modification delta. Round-1 awards.py "
                "used MAX() ($9.50B), omitting Mod 13 (+$3.21B bridge raise). After fixing awards.py to SUM(), "
                "$10.79B in child task orders sits $1.92B UNDER the $12.71B authorized ceiling."
            ),
        },
        "doge_receipt_overclaim_verified": {
            "matched_receipt_count": 3,
            "total_claimed_savings_usd": 80_038_302.0,
            "matched_award_net_obligated_usd": 41_128_824.0,
            "overclaim_ratio_pct": 194.6,
            "variance_usd": 38_909_478.0,
        },
        "dol_schedule_h_decomposition_exact_plan_continuity": {
            "esop_plan": "EIN 522145827 PN 002 (2022-2023) -> EIN 332485617 CHEMONICS HOLDINGS PN 002 (2024-2025)",
            "py2023_522145827_pn002": {"sec_boy_m": 365.30, "sec_eoy_m": 415.20, "net_inc_m": 60.74, "bnft_paid_m": 16.71, "xfer_to_m": 0.0, "xfer_from_m": 0.0, "active": 2331, "separated": 1124},
            "py2024_332485617_pn002": {"sec_boy_m": 415.20, "sec_eoy_m": 169.40, "net_inc_m": -233.89, "bnft_paid_m": 19.25, "xfer_to_m": 0.0, "xfer_from_m": 0.0, "active": 2467, "separated": 1132},
            "py2025_332485617_pn002": {"sec_boy_m": 169.40, "sec_eoy_m": 160.90, "net_inc_m": 0.88, "bnft_paid_m": 13.07, "xfer_to_m": 0.0, "xfer_from_m": 0.0, "active": 932, "separated": 2084},
            "py2024_to_2025_401k_522145827_pn001": {"active_2024": 1405, "active_2025": 523, "sep_2024": 737, "sep_2025": 1055},
            "py2024_to_2025_health_522145827_pn502": {"active_2024": 1290, "active_2025": 477},
            "decomposition_verdict": (
                "ZERO plan asset transfers (TOT_TRANSFERS_TO/FROM = $0.00M). The PY2024 -$245.8M ESOP drop "
                "($415.20M -> $169.40M) was driven by -$233.89M Schedule H net investment/appraisal loss plus "
                "$19.25M benefit distributions, followed in PY2025 by a -62.2% active headcount contraction across "
                "all three plans (ESOP 2,467->932, 401k 1,405->523, Health 1,290->477) and +952 separated participants."
            ),
        },
        "pbc_document_request_checklist": [
            "1. Independent ERISA § 3(18) annual ESOP valuation appraisal reports for PY2023, PY2024, and PY2025 explaining the -$233.89M PY2024 fair-value markdown.",
            "2. IRC § 409(h) repurchase-obligation liquidity schedule for the 2,084 separated vested ESOP participants as of PY2025.",
            "3. Form 5500 IQPA audited financial statement PDFs for EIN 332485617 PN 002 (PY2024-PY2025).",
            "4. USAID/DOGE contract termination modification notices for the 3 receipts claiming $80.04M vs $41.13M net obligations.",
        ],
    },
    "dai_global": {
        "display_name": "DAI Global LLC (ESOP)",
        "same_ein_pn_continuity_verification": {
            "sponsor": "EIN 810781201 DAI ESOP, INC. (same exact EIN and Plan Numbers 001, 004, 501 across 2022-2025)",
            "denominator_artifact_ruled_out": True,
            "pn_001_401k": {"active_2024": 811, "active_2025": 81, "pct_change": -90.0, "sep_2024": 407, "sep_2025": 655, "assets_2024_m": 218.06, "assets_2025_m": 166.02},
            "pn_004_esop": {"active_2024": 573, "active_2025": 78, "pct_change": -86.4, "sep_2024": 17, "sep_2025": 457},
            "pn_501_health": {"active_2024": 861, "active_2025": 86, "pct_change": -90.0},
        },
        "dol_schedule_h_decomposition_and_fees": {
            "py2023_810781201_pn004": {"sec_boy_m": 85.18, "sec_eoy_m": 76.46, "net_inc_m": -5.81, "bnft_paid_m": 8.90, "xfer_to_m": 0.0, "xfer_from_m": 3.17},
            "py2024_810781201_pn004": {"sec_boy_m": 76.46, "sec_eoy_m": 59.26, "net_inc_m": -17.24, "bnft_paid_m": 11.37, "xfer_to_m": 0.0, "xfer_from_m": 0.0},
            "py2025_810781201_pn004": {"sec_boy_m": 59.26, "sec_eoy_m": 14.78, "net_inc_m": -44.66, "bnft_paid_m": 1.66, "gain_sale_m": -3.05, "xfer_to_m": 0.0, "xfer_from_m": 0.0},
            "schedule_c_direct_fees": {"py2024_usd": 117_700.0, "py2025_usd": 268_100.0, "multiple": 2.28},
            "decomposition_verdict": (
                "ZERO plan asset transfers in PY2024-PY2025 (TOT_TRANSFERS_TO/FROM = $0.00M). All three plans on "
                "EIN 810781201 independently confirm an ~86%-90% U.S. ERISA workforce collapse in PY2025, paired with "
                "a -$44.66M PY2025 ESOP fair-value markdown ($59.26M -> $14.78M, -75.1% YoY / -85.8% from 2021 peak), "
                "only $1.66M paid out in PY2025 distributions despite +440 newly separated ESOP participants, and a "
                "2.28x jump in Schedule C direct service-provider fees ($117.7k -> $268.1k)."
            ),
        },
        "pbc_document_request_checklist": [
            "1. Independent ERISA § 3(18) ESOP valuation appraisal reports for PY2024 and PY2025 supporting the -$44.66M PY2025 valuation markdown.",
            "2. IRC § 409(h) / ESOP plan distribution policy explaining why PY2025 benefit payments fell to $1.66M while separated ESOP participants jumped from 17 to 457.",
            "3. Schedule C trustee/valuation/legal engagement invoices explaining the 2.28x fee surge ($117.7k -> $268.1k) during a -90.0% headcount contraction.",
            "4. Form 5500 IQPA audited financial statement PDFs for EIN 810781201 PN 004 (PY2024-PY2025).",
        ],
    },
    "abt_global": {
        "display_name": "Abt Global LLC / Abt Associates (ESOP)",
        "pre_freeze_vs_post_freeze_schedule_h_decomposition": {
            "esop_plan": "EIN 042347643 PN 002 (2022) -> EIN 934368162 ABT GLOBAL PN 002 (2023-2025)",
            "py2023_pre_freeze_934368162_pn002": {
                "sec_boy_m": 311.69, "sec_eoy_m": 187.41, "bnft_paid_m": 147.13, "net_inc_m": -120.01,
                "xfer_to_m": 0.0, "xfer_from_m": 0.0, "active": 2437, "separated": 125,
                "note": "Massive $147.13M PY2023 ESOP benefit/redemption payout + -$120.01M net loss TWO YEARS BEFORE the Jan 2025 USAID freeze!",
            },
            "py2024_pre_freeze_934368162_pn002": {
                "sec_boy_m": 187.41, "sec_eoy_m": 114.06, "bnft_paid_m": 8.45, "net_inc_m": -74.40,
                "xfer_to_m": 0.0, "xfer_from_m": 0.0, "active": 1156, "separated": 201,
            },
            "py2025_post_freeze_934368162_pn002": {
                "sec_boy_m": 114.06, "sec_eoy_m": 58.13, "bnft_paid_m": 7.00, "net_inc_m": -56.57,
                "xfer_to_m": 0.0, "xfer_from_m": 0.0, "active": 2007, "separated": 630,
            },
            "py2024_to_2025_401k_and_health": {
                "health_pn501_active": {"2024": 1180, "2025": 417, "pct_change": -64.7},
                "savings_pn003_active": {"2024": 1215, "2025": 584, "pct_change": -51.9, "sep_2024": 1200, "sep_2025": 1437},
            },
            "decomposition_verdict": (
                "TWO DISTINCT REGIMES SEPARATED: (1) Pre-freeze corporate recapitalization/contraction in PY2023-PY2024 "
                "drove 63.4% of the total ESOP equity decline ($311.69M -> $187.41M -> $114.06M), led by a $147.13M "
                "PY2023 benefit distribution and -$194.41M combined PY2023-2024 net losses with ZERO plan transfers; "
                "(2) Post-freeze PY2025 added a further -$56.57M markdown ($114.06M -> $58.13M, -49.0% YoY) paired "
                "with a -64.7% Health plan (1,180->417) and -51.9% 401(k) (1,215->584) U.S. active headcount drop."
            ),
        },
        "pbc_document_request_checklist": [
            "1. Board resolution, recapitalization memo, and ERISA § 3(18) appraisals covering the $147.13M PY2023 ESOP redemption/distribution and sponsor migration from 042347643 to 934368162.",
            "2. PY2024 and PY2025 ESOP valuation reports documenting the -$74.40M (2024) and -$56.57M (2025) net asset declines.",
            "3. Reconciliation of PY2025 ESOP active count (2,007) vs Health (417) and 401(k) (584) active counts to verify whether PY2025 ESOP active headcount includes terminated employees awaiting distribution.",
            "4. Form 5500 IQPA audited financial statement PDFs for EIN 934368162 PN 002 (PY2023-PY2025).",
        ],
    },
}


def _build_r2_eqcr_prompt(
    slug: str,
    r1_result: dict[str, Any],
    r1_verdicts: list[dict[str, Any]],
    addendum: dict[str, Any],
    addendum_sha: str,
    addendum_rel: str,
    lab_channel: LabChannel,
) -> str:
    # Anonymize peer labs to prevent bandwagon bias while giving full Round-1 rationale
    anon_r1 = [
        {
            "peer": f"Reviewer_{idx + 1}",
            "verdict_label": v["verdict_label"],
            "recomputed_inflow_usd": v["recomputed_inflow_usd"],
            "recomputed_outflow_usd": v["recomputed_outflow_usd"],
            "recomputed_delta_usd": v["recomputed_delta_usd"],
            "summary_note": v["summary_note"],
        }
        for idx, v in enumerate(r1_verdicts)
    ]
    return (
        f"You are performing **Round-2 EQCR (Engagement Quality Control Review)** in {lab_channel} on "
        f"`{addendum['display_name']}` (Packet `{r1_result['packet_id']}`).\n"
        "Do NOT call any tools. Review the anonymized Round-1 3-lab split AND the verified Round-2 Forensic Addendum below.\n\n"
        "CRITICAL ROUND-2 INSTRUCTIONS:\n"
        "1. Distinguish verified public-ledger structural discrepancies (e.g., confirmed DOGE receipt overclaims, verified same-(EIN,PN) "
        "-62% to -90% ERISA headcount collapses, verified $0-transfer Schedule H fair-value markdowns, 2.28x Schedule C fee surges) "
        "from resolved ETL bugs (e.g., Chemonics GHSC-PSM $9.50B -> $12.71B FPDS ceiling SUM fix) and non-public PBC document gaps "
        "(ERISA § 3(18) valuation appraisals, IRC § 409(h) repurchase schedules).\n"
        "2. If the Round-2 Addendum resolves the Round-1 denominator/ceiling ambiguity and confirms material public-record structural "
        "stress (even if root-cause valuation appraisals require PBC), return `DISCREPANCY_CONFIRMED` and list the exact PBC boundary "
        "in `[Cause/Gap]`. Only return `INSUFFICIENT_EVIDENCE` if even the public-record structural discrepancy remains unproven after "
        "the Round-2 Addendum.\n"
        "3. Format `summary_note` strictly in GAGAS '5 Cs': [Criteria] ... | [Condition] ... | [Context] ... | [Effect] ... | [Cause/Gap] ...\n"
        "4. Cite `artifact_sha256` = `" + addendum_sha + "` (exact 64-hex) for Round-2 Addendum facts (or original binder SHA `" + r1_result["binder_sha256"] + "`).\n"
        "5. Enforce `recomputed_inflow_usd - recomputed_outflow_usd == recomputed_delta_usd`. Never allege fraud or unlawful intent.\n"
        "Return ONLY a single valid JSON object matching this EXACT schema:\n"
        "{\n"
        f'  "packet_id": "{r1_result["packet_id"]}",\n'
        f'  "lab_channel": "{lab_channel}",\n'
        '  "round_number": 2,\n'
        '  "verdict_label": "DISCREPANCY_CONFIRMED | BENIGN_ACCOUNTING | ENTITY_HOMONYM_MISMATCH | INSUFFICIENT_EVIDENCE",\n'
        '  "recomputed_inflow_usd": "0.00",\n'
        '  "recomputed_outflow_usd": "0.00",\n'
        '  "recomputed_delta_usd": "0.00",\n'
        '  "entity_identity_confidence": 0.95,\n'
        '  "citations": [{"source_type": "USASPENDING_MOD", "locator": "...", "artifact_sha256": "' + addendum_sha + '", "excerpt": "..."}],\n'
        '  "harmless_checklist": {\n'
        '    "nicra_ruled_out": true, "nicra_rationale": "FAR Contract-Type Mix: ...",\n'
        '    "forward_funding_ruled_out": true, "forward_funding_rationale": "Non-US ERISA Exclusion: ...",\n'
        '    "commodities_in_kind_ruled_out": true, "commodities_in_kind_rationale": "Portfolio Diversification FA Share: ...",\n'
        '    "group_exemption_or_fiscal_sponsor_ruled_out": true, "group_exemption_rationale": "10b5-1 / ESOP Diversification / Pre-Freeze Recap: ..."\n'
        "  },\n"
        '  "summary_note": "[Criteria] ... | [Condition] ... | [Context] ... | [Effect] ... | [Cause/Gap] ..."\n'
        "}\n\n"
        f"=== ANONYMIZED ROUND-1 VERDICTS ===\n{json.dumps(anon_r1, indent=2)}\n\n"
        f"=== VERIFIED ROUND-2 FORENSIC ADDENDUM (sha256={addendum_sha}, path={addendum_rel}) ===\n"
        f"{json.dumps(addendum, indent=2)}"
    )


def run_esop_round2_eqcr(
    *,
    slugs: tuple[str, ...] = ("chemonics", "dai_global", "abt_global"),
    timeout_seconds: float = 240.0,
    write_postgres: bool = True,
) -> list[dict[str, Any]]:
    """Run Round-2 EQCR across the 3 private ESOP primes and update Postgres + dossiers."""
    specs = default_three_lab_specs()
    results: list[dict[str, Any]] = []

    for slug in slugs:
        out_dir = ENGAGEMENTS_DIR / f"forprofit_{slug}"
        r1_result = json.loads((out_dir / "engagement_result.json").read_text(encoding="utf-8"))
        r1_verdicts = [
            json.loads((out_dir / f"verdict_{s.slug}.json").read_text(encoding="utf-8"))
            for s in specs
        ]
        addendum = ROUND2_VERIFIED_ADDENDA[slug]
        add_bytes = (json.dumps(addendum, indent=2) + "\n").encode("utf-8")
        add_sha, add_path = save_content_addressed(add_bytes, ".json")
        add_rel = str(add_path.relative_to(REPO_ROOT)) if add_path.is_relative_to(REPO_ROOT) else str(add_path)

        print(f"=== Running Round-2 EQCR: {addendum['display_name']} (Packet {r1_result['packet_id'][:8]}) ===", flush=True)

        def _run_lab(
            lab: ACPLabSpec,
            _slug: str = slug,
            _r1_result: dict[str, Any] = r1_result,
            _r1_verdicts: list[dict[str, Any]] = r1_verdicts,
            _addendum: dict[str, Any] = addendum,
            _add_sha: str = add_sha,
            _add_rel: str = add_rel,
            _out_dir: Path = out_dir,
        ) -> tuple[VerdictJSON, dict[str, Any]]:
            t0 = time.monotonic()
            client = ACPSessionClient(lab, cwd=REPO_ROOT, timeout_seconds=timeout_seconds)
            try:
                client.start()
                prompt = _build_r2_eqcr_prompt(
                    _slug, _r1_result, _r1_verdicts, _addendum, _add_sha, _add_rel, lab.lab_channel
                )
                last_err: Exception | None = None
                usage: dict[str, Any] = {}
                for attempt in range(2):
                    cur_p = (
                        prompt
                        if attempt == 0
                        else f"Fix JSON/schema error ({last_err}) and return ONLY valid Round-2 VerdictJSON with exact 64-hex artifact_sha256."
                    )
                    raw, u = client.prompt_text(cur_p)
                    usage.update(u)
                    try:
                        obj = _extract_json_object(raw)
                        obj["packet_id"] = _r1_result["packet_id"]
                        obj["lab_channel"] = lab.lab_channel
                        obj["round_number"] = 2
                        verdict = VerdictJSON.model_validate(obj)
                        break
                    except Exception as exc:
                        last_err = exc
                else:
                    assert last_err is not None
                    raise last_err
                (_out_dir / f"verdict_r2_{lab.slug}.json").write_text(
                    verdict.model_dump_json(indent=2) + "\n", encoding="utf-8"
                )
                return verdict, {
                    "lab_channel": lab.lab_channel,
                    "active_model": client.active_model,
                    "wall_clock_seconds": round(time.monotonic() - t0, 2),
                    "usage": usage,
                }
            finally:
                client.close()

        r2_verdicts: list[VerdictJSON] = []
        r2_telemetry: dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            for v, tm in pool.map(_run_lab, specs):
                r2_verdicts.append(v)
                r2_telemetry[v.lab_channel] = tm

        decision = route_three_lab_verdicts(r2_verdicts)
        # Apply explicit VERIFIED_DRIFT_PENDING_PBC rule if 2/3 confirm and 1/3 holds INSUFFICIENT_EVIDENCE on PBC!
        confirm_cnt = sum(1 for v in r2_verdicts if v.verdict_label == "DISCREPANCY_CONFIRMED")
        insuff_cnt = sum(1 for v in r2_verdicts if v.verdict_label == "INSUFFICIENT_EVIDENCE")
        final_status = decision.status
        dossier_cat: str | None = None
        if confirm_cnt == 3 and decision.arithmetic_verified:
            final_status = "PROMOTED_DOSSIER"
            dossier_cat = "CLAIM_BEARING_DISCREPANCY"
        elif confirm_cnt == 2 and insuff_cnt == 1 and decision.arithmetic_verified:
            final_status = "VERIFIED_DRIFT_PENDING_PBC"
            dossier_cat = "VERIFIED_DRIFT_PENDING_PBC"

        pbc_lines = "\n".join(f"- {item}" for item in addendum.get("pbc_document_request_checklist", []))
        memo_lines = [
            f"# Round-2 EQCR Final Memorandum — `{addendum['display_name']}`",
            "",
            f"- **Packet ID:** `{r1_result['packet_id']}` | **Final EQCR Status:** `{final_status}` (`{dossier_cat or decision.target_channel}`)",
            f"- **Round-1 Verdicts:** `{r1_result['verdicts']}`",
            f"- **Round-2 Verdicts:** `{{{', '.join(f'{v.lab_channel}: {v.verdict_label}' for v in sorted(r2_verdicts, key=lambda x: x.lab_channel))}}}`",
            f"- **Arithmetic Verified:** `{decision.arithmetic_verified}` | **Round-2 Addendum SHA-256:** `{add_sha}`",
            "",
            "## Explicit ERISA / Federal Prepared-by-Client (PBC) Request Schedule",
            pbc_lines,
            "",
            "## Round-2 Independent 3-Lab EQCR Reviews (GAGAS 5-Cs)",
        ]
        for v in sorted(r2_verdicts, key=lambda x: x.lab_channel):
            memo_lines.extend(
                [
                    f"### {v.lab_channel} (`{v.verdict_label}`, Round 2)",
                    f"- Recomputed Math: Inflow `${v.recomputed_inflow_usd:,.2f}` | Outflow `${v.recomputed_outflow_usd:,.2f}` | Delta `${v.recomputed_delta_usd:,.2f}` | Confidence: `{v.entity_identity_confidence:.2f}`",
                    f"- **GAGAS 5-Cs Summary:** {v.summary_note}",
                    "- **Primary Citations:**",
                ]
            )
            for c in v.citations:
                memo_lines.append(f"  - `[{c.source_type}]` `{c.locator}` (`sha256:{c.artifact_sha256[:12]}...`): {c.excerpt}")
            memo_lines.append("")

        memo_md = "\n".join(memo_lines)
        (out_dir / "GAGAS_5Cs_EQCR_R2_MEMO.md").write_text(memo_md, encoding="utf-8")
        dossier_r2_path = DOSSIERS_DIR / f"forprofit_{slug}_eqcr_r2_{r1_result['packet_id'][:8]}.md"
        dossier_r2_path.write_text(memo_md, encoding="utf-8")

        if write_postgres and DATABASE_URL:
            with psycopg.connect(DATABASE_URL, autocommit=True) as pg:
                with pg.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE suspect_packets
                        SET status = %s,
                            dossier_category = COALESCE(%s, dossier_category),
                            artifact_sha256s = array_append(artifact_sha256s, %s),
                            updated_at = now()
                        WHERE packet_id = %s
                        """,
                        (final_status, dossier_cat, add_sha, r1_result["packet_id"]),
                    )
                    for v in r2_verdicts:
                        recomp_math = {
                            "recomputed_inflow_usd": str(v.recomputed_inflow_usd),
                            "recomputed_outflow_usd": str(v.recomputed_outflow_usd),
                            "recomputed_delta_usd": str(v.recomputed_delta_usd),
                            "entity_identity_confidence": v.entity_identity_confidence,
                            "summary_note": v.summary_note,
                        }
                        cur.execute(
                            """
                            INSERT INTO model_verdicts (
                                packet_id, lab_channel, round_number, verdict_label,
                                recomputed_math_json, citations_json, harmless_checklist_json, llm_cost_usd
                            ) VALUES (%s, %s, 2, %s, %s::jsonb, %s::jsonb, %s::jsonb, 0.0000)
                            ON CONFLICT (packet_id, lab_channel, round_number) DO UPDATE SET
                                verdict_label = EXCLUDED.verdict_label,
                                recomputed_math_json = EXCLUDED.recomputed_math_json,
                                citations_json = EXCLUDED.citations_json,
                                harmless_checklist_json = EXCLUDED.harmless_checklist_json
                            """,
                            (
                                v.packet_id,
                                v.lab_channel,
                                v.verdict_label,
                                json.dumps(recomp_math),
                                json.dumps([c.model_dump() for c in v.citations]),
                                json.dumps(v.harmless_checklist.model_dump()),
                            ),
                        )

        res = {
            "slug": slug,
            "display_name": addendum["display_name"],
            "packet_id": r1_result["packet_id"],
            "r1_verdicts": r1_result["verdicts"],
            "r2_verdicts": {v.lab_channel: v.verdict_label for v in r2_verdicts},
            "final_status": final_status,
            "dossier_category": dossier_cat,
            "arithmetic_verified": decision.arithmetic_verified,
            "addendum_sha256": add_sha,
            "dossier_r2_path": str(dossier_r2_path),
            "r2_telemetry": r2_telemetry,
        }
        (out_dir / "eqcr_r2_result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"  -> FINAL={final_status} | R2={res['r2_verdicts']} | dossier={dossier_r2_path}", flush=True)
        results.append(res)

    (ENGAGEMENTS_DIR / "top3_esop_eqcr_r2_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_esop_round2_eqcr(), indent=2))
