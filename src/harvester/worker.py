"""Phase 4 Dark-Edge Harvester Worker & CLI (`usaid-harvest`).

Strictly enforces:
  1. Direct `httpx` first on every URL (`$0.00` cost).
  2. Zero LLM calls (`llm_cost_usd` locked to `$0.00` in PostgreSQL `harvester_budget_ledger`).
  3. Zero CAPTCHA bypass (`CAPTCHA_BLOCKED` & `HTTP_NOT_FOUND` stay `UNSCREENED_ARTIFACT_GAP`).
  4. Warm CDP session pooling: opens at most ONE Browser-Use Cloud v4 Chromium session per
     batch when `--allow-cdp-fallback` is set and non-CAPTCHA `httpx` failures remain, then
     guarantees `PATCH /api/v4/browsers/{id} {"action": "stop"}` and exact billing telemetry.
"""

from __future__ import annotations

import argparse
import json
import uuid
from typing import Any

import psycopg

from common.config import BROWSER_USE_API_KEY, DATABASE_URL
from harvester.budget import PostgresHarvesterBudget
from harvester.ngo_corp_tracer import trace_ngo_linked_corporations
from harvester.transport import (
    BrowserUseBaaSClient,
    FetchResult,
    HarvesterBudgetState,
    fetch_httpx_first,
    fetch_via_cdp_browser,
)
from harvester.unpacker import unpack_artifact_file


def get_harvester_status(*, include_live_billing: bool = True) -> dict[str, Any]:
    """Return read-only ($0.00) Browser-Use account status + PostgreSQL queue/budget telemetry."""
    pg_queue: list[dict[str, Any]] = []
    pg_budget: list[dict[str, Any]] = []
    total_llm_usd = 0.0
    total_browser_usd = 0.0
    try:
        with psycopg.connect(DATABASE_URL) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT status, COALESCE(gap_reason, 'NONE'), COUNT(*)
                    FROM dark_edge_queue
                    GROUP BY 1, 2
                    ORDER BY 3 DESC, 1, 2
                    """
                )
                pg_queue = [
                    {"status": r[0], "gap_reason": r[1], "count": int(r[2])}
                    for r in cur.fetchall()
                ]
                cur.execute(
                    """
                    SELECT
                        transport,
                        proxy_mode,
                        COUNT(*) AS entries,
                        ROUND(COALESCE(SUM(proxy_used_mb), 0.0)::numeric, 3) AS proxy_mb,
                        ROUND(COALESCE(SUM(browser_minutes), 0.0)::numeric, 3) AS browser_min,
                        ROUND(COALESCE(SUM(proxy_cost_usd + browser_cost_usd), 0.0)::numeric, 6) AS browser_usd,
                        ROUND(COALESCE(SUM(llm_cost_usd), 0.0)::numeric, 6) AS llm_usd
                    FROM harvester_budget_ledger
                    GROUP BY 1, 2
                    ORDER BY 1, 2
                    """
                )
                for r in cur.fetchall():
                    b_usd = float(r[5] or 0.0)
                    l_usd = float(r[6] or 0.0)
                    total_browser_usd += b_usd
                    total_llm_usd += l_usd
                    pg_budget.append(
                        {
                            "transport": r[0],
                            "proxy_mode": r[1],
                            "entries": int(r[2]),
                            "proxy_used_mb": float(r[3] or 0.0),
                            "browser_minutes": float(r[4] or 0.0),
                            "browser_and_proxy_usd": b_usd,
                            "llm_usd": l_usd,
                        }
                    )
    except Exception as exc:
        pg_queue = [{"error": str(exc)[:200]}]

    bu_info: dict[str, Any] = {
        "api_key_configured": bool(BROWSER_USE_API_KEY),
        "mode": "ZERO_LLM_CDP_FALLBACK_ONLY",
        "forbidden_endpoints": ["/api/v4/runs", "/api/v4/sessions", "/tasks", "/skills"],
    }
    if include_live_billing and BROWSER_USE_API_KEY:
        try:
            client = BrowserUseBaaSClient()
            acct = client.get_billing_account()
            bu_info["live_account"] = {
                "project_name": acct.get("name"),
                "credits_balance_usd": round(float(acct.get("totalCreditsBalanceUsd") or 0.0), 4),
                "active_session_count": int(acct.get("activeSessionCount") or 0),
                "concurrent_session_limit": int(acct.get("concurrentSessionLimit") or 0),
                "rate_limit": int(acct.get("rateLimit") or 0),
            }
        except Exception as exc:
            bu_info["live_account_error"] = str(exc)[:200]

    return {
        "browser_use": bu_info,
        "dark_edge_queue": pg_queue,
        "harvester_budget_ledger": pg_budget,
        "totals": {
            "total_browser_and_proxy_usd": round(total_browser_usd, 6),
            "total_llm_usd": round(total_llm_usd, 6),
        },
    }


class DarkEdgeHarvesterWorker:
    """Two-pass dark-edge queue worker: Pass 1 direct `httpx`, Pass 2 single warm zero-LLM CDP session."""

    def __init__(
        self,
        *,
        run_id: str | None = None,
        database_url: str = DATABASE_URL,
        allow_cdp_fallback: bool = False,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.run_id = run_id or str(uuid.uuid4())
        self.database_url = database_url
        self.allow_cdp_fallback = allow_cdp_fallback
        self.timeout_seconds = timeout_seconds
        self.pg_budget = PostgresHarvesterBudget(run_id=self.run_id, database_url=database_url)
        self.mem_budget = HarvesterBudgetState()

    def fetch_single_url(
        self,
        url: str,
        *,
        wait_selector: str | None = None,
        record_pg: bool = False,
        force_cdp_for_test: bool = False,
    ) -> dict[str, Any]:
        """Fetch one URL (`httpx`-first, zero-LLM CDP fallback only if enabled & httpx fails)."""
        if self.allow_cdp_fallback and record_pg:
            self.pg_budget.assert_within_budget()

        res = fetch_httpx_first(
            url,
            allow_cdp_fallback=self.allow_cdp_fallback,
            wait_selector=wait_selector,
            budget=self.mem_budget,
            timeout_seconds=self.timeout_seconds,
            force_cdp_for_test=force_cdp_for_test,
        )

        if record_pg:
            tel = res.telemetry or {}
            sid = tel.get("session_id")
            valid_sid: str | None = None
            if sid:
                try:
                    valid_sid = str(uuid.UUID(str(sid)))
                except ValueError:
                    valid_sid = None
            self.pg_budget.record_usage(
                transport=res.transport_used,
                proxy_used_mb=float(tel.get("proxy_used_mb") or 0.0),
                browser_minutes=float(tel.get("browser_minutes") or 0.0),
                proxy_cost_usd=float(tel.get("proxy_cost_usd") or 0.0),
                browser_cost_usd=float(tel.get("browser_cost_usd") or 0.0),
                proxy_mode=str(tel.get("proxy_mode") or "direct"),
                browser_session_id=valid_sid,
            )

        unpacked_preview: dict[str, Any] | None = None
        if res.status == "COMPLETED" and res.local_path and res.local_path.suffix.lower() in (".pptx", ".xlsx"):
            try:
                unpacked_preview = unpack_artifact_file(res.local_path)
            except Exception as exc:
                unpacked_preview = {"unpack_error": str(exc)[:200]}

        return {
            "url": res.url,
            "final_url": res.final_url,
            "status": res.status,
            "transport_used": res.transport_used,
            "sha256": res.sha256,
            "local_path": str(res.local_path) if res.local_path else None,
            "media_type": res.media_type,
            "byte_size": res.byte_size,
            "gap_reason": res.gap_reason,
            "telemetry": res.telemetry,
            "unpacked_keys": sorted(unpacked_preview.keys()) if isinstance(unpacked_preview, dict) else None,
        }

    def drain_pending_queue(self, *, limit: int = 20) -> dict[str, Any]:
        """Drain up to `limit` PENDING tasks from PostgreSQL `dark_edge_queue`.

        Pass 1 runs all URLs over direct `httpx`.
        Pass 2 (only if `allow_cdp_fallback=True` and eligible non-CAPTCHA failures remain)
        opens ONE warm zero-LLM Browser-Use v4 CDP session for the entire fallback cohort.
        """
        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT task_id::text, target_url, selector_hint
                    FROM dark_edge_queue
                    WHERE status = 'PENDING'
                    ORDER BY expected_value_score DESC NULLS LAST, created_at ASC
                    LIMIT %s
                    """,
                    (limit,),
                )
                tasks = cur.fetchall()

        if not tasks:
            return {"run_id": self.run_id, "claimed": 0, "httpx_completed": 0, "cdp_completed": 0, "gaps": 0}

        httpx_completed = 0
        cdp_completed = 0
        gaps = 0
        cdp_candidates: list[tuple[str, str, str | None]] = []

        # Pass 1: strict httpx-only across all tasks
        for task_id, url, sel_hint in tasks:
            wait_sel = sel_hint.get("wait_selector") if isinstance(sel_hint, dict) else None
            res = fetch_httpx_first(
                url,
                allow_cdp_fallback=False,
                wait_selector=wait_sel,
                budget=self.mem_budget,
                timeout_seconds=self.timeout_seconds,
            )
            if res.status == "COMPLETED":
                httpx_completed += 1
                self._update_task(task_id, res)
                self.pg_budget.record_usage(transport="httpx", proxy_mode="direct", task_id=task_id)
            elif res.gap_reason in ("CAPTCHA_BLOCKED", "HTTP_NOT_FOUND") or not self.allow_cdp_fallback:
                # Never attempt CDP fallback on CAPTCHA or 404!
                gaps += 1
                self._update_task(task_id, res)
                self.pg_budget.record_usage(transport="httpx", proxy_mode="direct", task_id=task_id)
            else:
                cdp_candidates.append((task_id, url, wait_sel))

        # Pass 2: single warm zero-LLM Browser-Use v4 CDP session for eligible non-CAPTCHA failures
        session_telemetry: dict[str, Any] = {}
        if cdp_candidates and self.allow_cdp_fallback:
            self.pg_budget.assert_within_budget()
            from playwright.sync_api import sync_playwright

            baas = BrowserUseBaaSClient(budget=self.mem_budget)
            with baas.open_browser(
                proxy_country_code=None,
                timeout_minutes=10,
                metadata={"run_id": self.run_id, "mode": "warm-cdp-drain", "llm": "disabled"},
            ) as session:
                session_telemetry = session["_telemetry"]
                cdp_url = session.get("cdpUrl")
                if not cdp_url:
                    for task_id, url, _ in cdp_candidates:
                        gaps += 1
                        self._update_task(
                            task_id,
                            FetchResult(
                                url=url,
                                final_url=url,
                                status="UNSCREENED_ARTIFACT_GAP",
                                transport_used="browser_use_cdp",
                                gap_reason="WAF_OR_403_BLOCKED",
                            ),
                        )
                else:
                    with sync_playwright() as pw:
                        browser = pw.chromium.connect_over_cdp(cdp_url)
                        try:
                            for task_id, url, wait_sel in cdp_candidates:
                                res = fetch_via_cdp_browser(
                                    browser,
                                    url,
                                    wait_selector=wait_sel,
                                    timeout_seconds=self.timeout_seconds,
                                    session_id=str(session.get("id") or ""),
                                )
                                if res.status == "COMPLETED":
                                    cdp_completed += 1
                                else:
                                    gaps += 1
                                self._update_task(task_id, res)
                        finally:
                            browser.close()

            # Record single warm-session billing entry once `open_browser` has stopped the browser!
            valid_sid: str | None = None
            if session_telemetry.get("session_id"):
                try:
                    valid_sid = str(uuid.UUID(str(session_telemetry["session_id"])))
                except ValueError:
                    valid_sid = None
            self.pg_budget.record_usage(
                transport="browser_use_cdp",
                proxy_used_mb=float(session_telemetry.get("proxy_used_mb") or 0.0),
                browser_minutes=float(session_telemetry.get("browser_minutes") or 0.0),
                proxy_cost_usd=float(session_telemetry.get("proxy_cost_usd") or 0.0),
                browser_cost_usd=float(session_telemetry.get("browser_cost_usd") or 0.0),
                proxy_mode=str(session_telemetry.get("proxy_mode") or "direct"),
                browser_session_id=valid_sid,
            )

        return {
            "run_id": self.run_id,
            "claimed": len(tasks),
            "httpx_completed": httpx_completed,
            "cdp_attempted": len(cdp_candidates),
            "cdp_completed": cdp_completed,
            "gaps": gaps,
            "session_telemetry": session_telemetry,
        }

    def _update_task(self, task_id: str, res: FetchResult) -> None:
        with psycopg.connect(self.database_url, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE dark_edge_queue
                    SET status = %s,
                        gap_reason = %s,
                        artifact_sha256 = COALESCE(%s, artifact_sha256),
                        attempts = COALESCE(attempts, 0) + 1,
                        last_error = %s,
                        updated_at = now()
                    WHERE task_id = %s::uuid
                    """,
                    (
                        res.status,
                        res.gap_reason,
                        res.sha256,
                        (res.telemetry or {}).get("error"),
                        task_id,
                    ),
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="usaid-harvest",
        description="Strict httpx-first harvester with zero-LLM Browser-Use Cloud v4 CDP fallback",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stat = sub.add_parser("status", help="Show Browser-Use live balance and Postgres harvester telemetry")
    p_stat.add_argument("--offline", action="store_true", help="Skip live Browser-Use billing check")

    p_fetch = sub.add_parser("fetch", help="Fetch a single URL (httpx first; zero-LLM CDP fallback optional)")
    p_fetch.add_argument("url", help="Target HTTP(S) URL")
    p_fetch.add_argument("--allow-cdp-fallback", action="store_true", help="Enable zero-LLM Browser-Use v4 CDP fallback")
    p_fetch.add_argument("--wait-selector", default=None, help="Optional CSS selector required in rendered DOM")
    p_fetch.add_argument("--record-pg", action="store_true", help="Log usage into Postgres harvester_budget_ledger")

    p_drain = sub.add_parser("drain", help="Drain PENDING dark_edge_queue rows (httpx-first + single warm CDP session)")
    p_drain.add_argument("--limit", type=int, default=20)
    p_drain.add_argument("--allow-cdp-fallback", action="store_true", help="Enable warm zero-LLM CDP pass for non-CAPTCHA failures")

    p_trace = sub.add_parser("trace-ngo", help="Surgically trace corporations linked inside a single NGO EIN")
    p_trace.add_argument("--ein", required=True, help="Target NGO 9-digit EIN")
    p_trace.add_argument("--allow-cdp-fallback", action="store_true", help="Enable single warm zero-LLM Browser-Use v4 CDP pass for open portals & failed corporate URLs")
    p_trace.add_argument("--max-corps", type=int, default=35)
    p_trace.add_argument("--max-cdp-targets", type=int, default=10)

    args = parser.parse_args(argv)
    if args.cmd == "status":
        print(json.dumps(get_harvester_status(include_live_billing=not args.offline), indent=2))
        return 0
    if args.cmd == "fetch":
        worker = DarkEdgeHarvesterWorker(allow_cdp_fallback=args.allow_cdp_fallback)
        out = worker.fetch_single_url(
            args.url,
            wait_selector=args.wait_selector,
            record_pg=args.record_pg,
        )
        print(json.dumps(out, indent=2))
        return 0
    if args.cmd == "drain":
        worker = DarkEdgeHarvesterWorker(allow_cdp_fallback=args.allow_cdp_fallback)
        out = worker.drain_pending_queue(limit=args.limit)
        print(json.dumps(out, indent=2))
        return 0
    if args.cmd == "trace-ngo":
        out = trace_ngo_linked_corporations(
            args.ein,
            allow_cdp_fallback=args.allow_cdp_fallback,
            max_corps=args.max_corps,
            max_cdp_targets=args.max_cdp_targets,
        )
        print(json.dumps(out, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
