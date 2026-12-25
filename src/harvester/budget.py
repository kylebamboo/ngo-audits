"""PostgreSQL-backed Phase 4 harvester budget tripwire & dark-edge gap recorder."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import psycopg

from common.config import DATABASE_URL
from harvester.transport import (
    MAX_BROWSER_MINUTES_PER_RUN,
    MAX_HARVESTER_LLM_USD_PER_RUN,
    MAX_HARVESTER_USD_PER_RUN,
    MAX_PROXY_MB_PER_RUN,
    BudgetCircuitOpen,
)

MAX_ADJUDICATION_LLM_USD_PER_RUN = 25.00


@dataclass(frozen=True)
class BudgetTotals:
    """Current cumulative spend/usage for one run_id from PostgreSQL harvester_budget_ledger."""

    run_id: str
    proxy_used_mb: float
    browser_minutes: float
    total_usd: float
    llm_usd: float


class PostgresHarvesterBudget:
    """Enforces hard budget circuit breakers against PostgreSQL harvester_budget_ledger."""

    def __init__(
        self,
        run_id: str | None = None,
        *,
        database_url: str = DATABASE_URL,
        max_proxy_mb: float = MAX_PROXY_MB_PER_RUN,
        max_browser_minutes: float = MAX_BROWSER_MINUTES_PER_RUN,
        max_usd: float = MAX_HARVESTER_USD_PER_RUN,
        max_llm_usd: float = MAX_HARVESTER_LLM_USD_PER_RUN,
    ) -> None:
        self.run_id = run_id or str(uuid.uuid4())
        self.database_url = database_url
        self.max_proxy_mb = max_proxy_mb
        self.max_browser_minutes = max_browser_minutes
        self.max_usd = max_usd
        self.max_llm_usd = max_llm_usd

    def get_totals(self) -> BudgetTotals:
        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        COALESCE(SUM(proxy_used_mb), 0.0),
                        COALESCE(SUM(browser_minutes), 0.0),
                        COALESCE(SUM(proxy_cost_usd + browser_cost_usd), 0.0),
                        COALESCE(SUM(llm_cost_usd), 0.0)
                    FROM harvester_budget_ledger
                    WHERE run_id = %s::uuid
                    """,
                    (self.run_id,),
                )
                row = cur.fetchone()
        assert row is not None
        return BudgetTotals(
            run_id=self.run_id,
            proxy_used_mb=float(row[0]),
            browser_minutes=float(row[1]),
            total_usd=float(row[2]),
            llm_usd=float(row[3]),
        )

    def assert_within_budget(self) -> BudgetTotals:
        """Raise BudgetCircuitOpen before any browser session if any hard limit is met/exceeded."""
        totals = self.get_totals()
        if totals.llm_usd > self.max_llm_usd:
            raise BudgetCircuitOpen(
                f"Harvester LLM budget violated: ${totals.llm_usd:.4f} > ${self.max_llm_usd:.4f}"
            )
        if totals.proxy_used_mb >= self.max_proxy_mb:
            raise BudgetCircuitOpen(
                f"Proxy MB circuit open: {totals.proxy_used_mb:.2f} >= {self.max_proxy_mb:.2f} MB"
            )
        if totals.browser_minutes >= self.max_browser_minutes:
            raise BudgetCircuitOpen(
                f"Browser minutes circuit open: {totals.browser_minutes:.2f} >= {self.max_browser_minutes:.2f} min"
            )
        if totals.total_usd >= self.max_usd:
            raise BudgetCircuitOpen(
                f"Harvester USD circuit open: ${totals.total_usd:.4f} >= ${self.max_usd:.4f}"
            )
        return totals

    def record_usage(
        self,
        *,
        transport: str,
        proxy_used_mb: float = 0.0,
        browser_minutes: float = 0.0,
        proxy_cost_usd: float = 0.0,
        browser_cost_usd: float = 0.0,
        proxy_mode: str = "direct",
        browser_session_id: str | None = None,
        task_id: str | None = None,
    ) -> None:
        """Atomically append a usage row to harvester_budget_ledger (llm_cost_usd locked to 0)."""
        with psycopg.connect(self.database_url, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO harvester_budget_ledger (
                        run_id, task_id, transport, browser_session_id, proxy_mode,
                        proxy_used_mb, browser_minutes, proxy_cost_usd, browser_cost_usd, llm_cost_usd
                    ) VALUES (%s::uuid, %s::uuid, %s, %s::uuid, %s, %s, %s, %s, %s, 0.0000)
                    """,
                    (
                        self.run_id,
                        task_id,
                        transport,
                        browser_session_id,
                        proxy_mode,
                        float(proxy_used_mb),
                        float(browser_minutes),
                        float(proxy_cost_usd),
                        float(browser_cost_usd),
                    ),
                )


def map_http_or_gate_to_gap_reason(status_code: int | None, *, captcha_detected: bool = False) -> str:
    """Map blocked/CAPTCHA responses deterministically to dark_edge_queue.gap_reason."""
    if captcha_detected:
        return "CAPTCHA_BLOCKED"
    if status_code == 404:
        return "HTTP_NOT_FOUND"
    if status_code in (403, 429, 503):
        return "WAF_OR_403_BLOCKED"
    return "PARSE_ERROR"
