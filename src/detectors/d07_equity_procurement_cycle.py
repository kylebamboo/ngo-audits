"""d07_equity_procurement_cycle: Oversight legislator single-issuer equity -> USAID prime/sub/PSC procurement cycle detector."""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa

from detectors.base import (
    DETECTOR_LEAD_SCHEMA,
    DetectorPlugin,
    ValidationReport,
    empty_leads_table,
)

# Strictly exclude diversified mutual funds, ETFs, index funds, Treasuries, and blind trusts (per Stage 1C research brief).
_EXCLUDED_ASSET_RE = re.compile(
    r"\b(ETF|INDEX FUND|MUTUAL FUND|VANGUARD|FIDELITY|ISHARES|SPDR|S&P 500|TREASURY|T-BILL|"
    r"MONEY MARKET|BLIND TRUST|401K|IRA|EIF|BOND FUND|MUNICIPAL BOND|TARGET RETIREMENT)\b",
    re.IGNORECASE,
)


def is_direct_single_issuer_asset(asset_desc: str, is_eif: bool = False) -> bool:
    """Return True strictly for direct single-issuer stocks or private LLC holdings (never EIFs/ETFs/mutual funds)."""
    if is_eif:
        return False
    if not asset_desc or len(asset_desc.strip()) < 2:
        return False
    return not bool(_EXCLUDED_ASSET_RE.search(asset_desc))


def _parse_iso_date(raw: str | None) -> date | None:
    if not raw or len(str(raw)) < 10:
        return None
    try:
        return date.fromisoformat(str(raw)[:10])
    except ValueError:
        return None


class EquityProcurementCycleDetector(DetectorPlugin):
    """Detect oversight committee members holding/buying single-issuer equity in USAID contractors or narrow PSC vendors."""

    detector_id = "d07_equity_procurement_cycle"
    description = (
        "Excludes EIFs/ETFs/mutual funds; joins single-issuer legislator equity holdings/PTRs -> corporate parent/"
        "subsidiary trees -> USAID prime/sub-awards & 990 Part VII-B contractors within [-180, +90] day trade windows, "
        "tagging commercial hardware supply chains as SUPPLY_CHAIN_VENDOR_UNOBSERVABLE where exempt under 2 CFR 170."
    )

    def __init__(
        self,
        *,
        window_before_days: int = 180,
        window_after_days: int = 90,
        max_annual_vendor_freq: float = 12.0,
        abnormal_jump_multiple: float = 3.0,
        abnormal_jump_floor_usd: float = 10_000_000.0,
        enforce_sign_coherence: bool = True,
        n_permutations: int = 200,
        seed: int = 42,
    ) -> None:
        self.window_before_days = window_before_days
        self.window_after_days = window_after_days
        self.max_annual_vendor_freq = max_annual_vendor_freq
        self.abnormal_jump_multiple = abnormal_jump_multiple
        self.abnormal_jump_floor_usd = abnormal_jump_floor_usd
        self.enforce_sign_coherence = enforce_sign_coherence
        self.n_permutations = n_permutations
        self.seed = seed

    def _load_inputs(
        self, duckdb_conn: duckdb.DuckDBPyConnection
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Expect views `v_d07_legislator_holdings` and `v_d07_vendor_awards`."""
        c1 = duckdb_conn.execute(
            """
            SELECT
                bioguide_id, legislator_name_norm, oversight_committees_csv,
                ticker, issuer_name_norm, asset_description,
                COALESCE(is_eif, FALSE) AS is_eif,
                transaction_type, transaction_date, valuation_bracket,
                COALESCE(psc_sector, '') AS psc_sector
            FROM v_d07_legislator_holdings
            """
        )
        cols1 = [d[0] for d in c1.description]
        holdings = [
            row
            for row in (dict(zip(cols1, r, strict=True)) for r in c1.fetchall())
            if is_direct_single_issuer_asset(str(row["asset_description"] or ""), bool(row["is_eif"]))
        ]

        c2 = duckdb_conn.execute(
            """
            SELECT
                generated_unique_award_id, awarding_agency_code, action_date,
                recipient_uei, recipient_parent_uei, recipient_name_norm,
                COALESCE(recipient_parent_name_norm, '') AS recipient_parent_name_norm,
                COALESCE(product_or_service_code, '') AS psc,
                COALESCE(naics_code, '') AS naics_code,
                CAST(COALESCE(award_amount_const_2026, 0.0) AS DOUBLE) AS amount_usd,
                source_ledger
            FROM v_d07_vendor_awards
            WHERE award_amount_const_2026 <> 0
            """
        )
        cols2 = [d[0] for d in c2.description]
        awards = [dict(zip(cols2, r, strict=True)) for r in c2.fetchall()]
        return holdings, awards

    def _find_cycles(
        self,
        holdings: list[dict[str, Any]],
        awards: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        # Index awards by normalized vendor & parent names, plus compute per-vendor annual arrival rate lambda_i
        # and baseline mean obligation so high-frequency mega-cap IT/cloud task orders only trigger on abnormal jumps.
        by_name: dict[str, list[dict[str, Any]]] = {}
        by_psc: dict[str, list[dict[str, Any]]] = {}
        for a in awards:
            for nm in (a["recipient_name_norm"], a["recipient_parent_name_norm"]):
                if nm and len(str(nm)) >= 4:
                    by_name.setdefault(str(nm), []).append(a)
            if a["psc"]:
                by_psc.setdefault(str(a["psc"]).upper(), []).append(a)

        vendor_stats: dict[str, tuple[float, float]] = {}
        for nm, awds in by_name.items():
            yrs = {d.year for d in (_parse_iso_date(a["action_date"]) for a in awds) if d}
            span_yrs = max(1, (max(yrs) - min(yrs) + 1)) if yrs else 1
            lambda_yr = len(awds) / span_yrs
            pos_amts = [float(a["amount_usd"]) for a in awds if float(a["amount_usd"]) > 0]
            mean_amt = (sum(pos_amts) / len(pos_amts)) if pos_amts else 0.0
            vendor_stats[nm] = (lambda_yr, mean_amt)

        leads: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        for h in holdings:
            h_date = _parse_iso_date(h["transaction_date"])
            issuer = str(h["issuer_name_norm"] or "")
            ttype = str(h.get("transaction_type") or "").upper()
            matched_awards: list[tuple[dict[str, Any], str]] = []

            v_lambda, v_mean = vendor_stats.get(issuer, (0.0, 0.0))
            for a in by_name.get(issuer, []):
                amt = float(a["amount_usd"])
                # d07_v2 Arrival-rate cap: exclude high-frequency mega-cap vendors (>12 mods/yr)
                # unless the action is an abnormal obligation jump (>3x mean or >$10M) or large de-obligation.
                if v_lambda > self.max_annual_vendor_freq:
                    is_abnormal = (
                        amt >= self.abnormal_jump_floor_usd
                        or (v_mean > 0 and amt >= self.abnormal_jump_multiple * v_mean)
                        or amt <= -250_000.0
                    )
                    if not is_abnormal:
                        continue
                matched_awards.append((a, "DIRECT_OR_PARENT_VENDOR_MATCH"))

            # Narrow hardware PSC timing match (e.g. PSC 4510 plumbing / 4610 water purification)
            psc_target = str(h["psc_sector"] or "").upper()
            if psc_target and not matched_awards:
                for a in by_psc.get(psc_target, []):
                    matched_awards.append((a, "PSC_HARDWARE_SPIKE_SUPPLY_CHAIN_UNOBSERVABLE"))

            for a, match_kind in matched_awards:
                a_date = _parse_iso_date(a["action_date"])
                amt = float(a["amount_usd"])
                if h_date and a_date:
                    delta_days = (a_date - h_date).days
                    if self.enforce_sign_coherence:
                        if ttype == "PURCHASE":
                            # Buy strictly ahead of positive obligation/award within [0, +180] days.
                            if not (amt > 0 and 0 <= delta_days <= self.window_before_days):
                                continue
                        elif ttype == "SALE":
                            # Sell within [-15, +120] days ahead of DOGE cancellation / negative de-obligation (<-$250k).
                            if not (amt <= -250_000.0 and -15 <= delta_days <= 120):
                                continue
                        else:
                            continue
                    elif not (-self.window_after_days <= delta_days <= self.window_before_days):
                        continue
                else:
                    delta_days = 0

                key = (str(h["bioguide_id"]), issuer or psc_target, str(a["generated_unique_award_id"]))
                if key in seen:
                    continue
                seen.add(key)

                status_flag = (
                    "SUPPLY_CHAIN_VENDOR_UNOBSERVABLE"
                    if "UNOBSERVABLE" in match_kind
                    else "EQUITY_PROCUREMENT_TIMING_MATCH"
                )
                leads.append(
                    {
                        "detector_id": self.detector_id,
                        "canonical_entity_id": None,
                        "ein": None,
                        "uei": str(a["recipient_uei"]) if a.get("recipient_uei") else None,
                        "award_identifier": f"EQUITY:{h['bioguide_id']}:{h['ticker'] or issuer}:{a['generated_unique_award_id']}",
                        "fiscal_year": a_date.year if a_date else 2025,
                        "constant_dollars": float(a["amount_usd"]),
                        "score": round(max(1.0, (180.0 - abs(delta_days)) / 10.0), 4),
                        "status_flag": status_flag,
                        "evidence_json": json.dumps(
                            {
                                "bioguide_id": h["bioguide_id"],
                                "legislator_name": h["legislator_name_norm"],
                                "oversight_committees": h["oversight_committees_csv"],
                                "ticker": h["ticker"],
                                "issuer_name_norm": issuer,
                                "vendor_annual_mod_freq": round(v_lambda, 2),
                                "valuation_bracket": h["valuation_bracket"],
                                "transaction_type": h["transaction_type"],
                                "transaction_date": h["transaction_date"],
                                "award_id": a["generated_unique_award_id"],
                                "award_action_date": a["action_date"],
                                "days_trade_to_award": delta_days,
                                "match_kind": match_kind,
                                "psc": a["psc"],
                                "source_ledger": a["source_ledger"],
                            }
                        ),
                    }
                )
        return leads

    def run(self, duckdb_conn: duckdb.DuckDBPyConnection) -> pa.Table:
        holdings, awards = self._load_inputs(duckdb_conn)
        leads = self._find_cycles(holdings, awards)
        if not leads:
            return empty_leads_table()
        return pa.Table.from_pylist(leads, schema=DETECTOR_LEAD_SCHEMA)

    def validate(self, duckdb_conn: duckdb.DuckDBPyConnection) -> ValidationReport:
        """Stratified date-shift permutation null (200x) checking trade-to-award timing enrichment."""
        holdings, awards = self._load_inputs(duckdb_conn)
        live_leads = self._find_cycles(holdings, awards)
        live_hits = len(live_leads)
        if not holdings or not awards:
            return ValidationReport(
                detector_id=self.detector_id,
                gate_type="PERMUTATION_NULL",
                passed=False,
                live_hit_count=live_hits,
            )

        rng = np.random.default_rng(self.seed)
        null_counts = np.zeros(self.n_permutations, dtype=np.int64)
        for p in range(self.n_permutations):
            perm_h = []
            for h in holdings:
                d = _parse_iso_date(h["transaction_date"])
                if d:
                    shift_days = int(rng.integers(-1800, 1800))
                    if abs(shift_days) < 200:
                        shift_days = 400
                    new_d = date.fromordinal(max(date(2001, 1, 1).toordinal(), d.toordinal() + shift_days))
                    perm_h.append({**h, "transaction_date": new_d.isoformat()})
                else:
                    perm_h.append(h)
            null_counts[p] = len(self._find_cycles(perm_h, awards))

        p95 = float(np.percentile(null_counts, 95))
        null_mean = float(np.mean(null_counts))
        fdr = min(1.0, null_mean / live_hits) if live_hits > 0 else 1.0
        enrich = (live_hits / max(p95, 0.25)) if live_hits > 0 else 0.0
        passed = live_hits > 0 and live_hits > p95 and fdr < 0.25

        return ValidationReport(
            detector_id=self.detector_id,
            gate_type="PERMUTATION_NULL",
            passed=passed,
            live_hit_count=live_hits,
            null_p95_hit_count=round(p95, 4),
            enrichment_ratio=round(enrich, 4),
            empirical_fdr=round(fdr, 4),
            details={"n_permutations": self.n_permutations, "direct_holdings": len(holdings), "awards": len(awards)},
        )
