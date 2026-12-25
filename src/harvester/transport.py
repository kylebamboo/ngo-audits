"""Phase 4 strict httpx-first fetcher with zero-LLM Browser-Use Cloud v4 CDP fallback.

Operating constraints enforced structurally in this module:
1. Always attempt direct `httpx` first; never open a Browser-Use session when httpx succeeds.
2. Zero LLM calls: NEVER call `/api/v4/runs`, `/api/v4/sessions`, or any Browser-Use Agent loop.
3. Explicit v4 defaults override:
   - `proxyCountryCode: None` (omitting defaults to paid `"us"` proxy).
   - `solveCaptchas: False` (omitting defaults to `True`; CAPTCHAs are logged as gaps).
   - `pdfRendererEnabled: False` (downloads saved to remote dir, pulled via `/downloads`).
4. Always stop cloud browser sessions in `finally:` via `PATCH /api/v4/browsers/{id}`
   with `{"action": "stop"}` and record exact telemetry (`proxyUsedMb`, `proxyCost`, `browserCost`).
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from common.config import ARTIFACTS_DIR, BROWSER_USE_API_KEY

BROWSER_USE_V4_BASE = "https://api.browser-use.com/api/v4"

# Hard per-run budget caps (Phase 4 is strictly zero-LLM).
MAX_PROXY_MB_PER_RUN = 500.0
MAX_BROWSER_MINUTES_PER_RUN = 60.0
MAX_HARVESTER_USD_PER_RUN = 10.00
MAX_HARVESTER_LLM_USD_PER_RUN = 0.00

_CAPTCHA_MARKERS = re.compile(
    r"(cf-turnstile|challenges\.cloudflare\.com|hcaptcha\.com|recaptcha/api\.js|"
    r"verify you are human|are you a robot|px-captcha|datadome)",
    re.IGNORECASE,
)


class BudgetCircuitOpen(RuntimeError):
    """Raised before any browser API call when a hard budget limit is exceeded."""


class CaptchaBlockedError(RuntimeError):
    """Raised when a portal presents a CAPTCHA/anti-bot gate (never bypassed)."""


@dataclass
class HarvesterBudgetState:
    """In-memory mirror of harvester_budget_ledger for a single run."""

    max_proxy_mb: float = MAX_PROXY_MB_PER_RUN
    max_browser_minutes: float = MAX_BROWSER_MINUTES_PER_RUN
    max_usd: float = MAX_HARVESTER_USD_PER_RUN
    used_proxy_mb: float = 0.0
    used_browser_minutes: float = 0.0
    used_usd: float = 0.0
    llm_usd: float = 0.0

    def check_before_browser_call(self) -> None:
        if self.llm_usd > MAX_HARVESTER_LLM_USD_PER_RUN:
            raise BudgetCircuitOpen("Harvester LLM spend is strictly prohibited (cap = $0.00).")
        if self.used_proxy_mb >= self.max_proxy_mb:
            raise BudgetCircuitOpen(
                f"Proxy MB limit reached: {self.used_proxy_mb:.2f} >= {self.max_proxy_mb:.2f} MB"
            )
        if self.used_browser_minutes >= self.max_browser_minutes:
            raise BudgetCircuitOpen(
                f"Browser minutes limit reached: {self.used_browser_minutes:.2f} >= "
                f"{self.max_browser_minutes:.2f} min"
            )
        if self.used_usd >= self.max_usd:
            raise BudgetCircuitOpen(
                f"Harvester USD limit reached: ${self.used_usd:.4f} >= ${self.max_usd:.4f}"
            )

    def record_session_usage(
        self,
        proxy_used_mb: float,
        browser_minutes: float,
        proxy_cost_usd: float,
        browser_cost_usd: float,
    ) -> None:
        self.used_proxy_mb += max(0.0, float(proxy_used_mb))
        self.used_browser_minutes += max(0.0, float(browser_minutes))
        self.used_usd += max(0.0, float(proxy_cost_usd)) + max(0.0, float(browser_cost_usd))


@dataclass(frozen=True)
class FetchResult:
    """Content-addressed fetch outcome."""

    url: str
    final_url: str
    status: Literal["COMPLETED", "UNSCREENED_ARTIFACT_GAP"]
    transport_used: Literal["httpx", "browser_use_cdp"]
    sha256: str | None = None
    local_path: Path | None = None
    media_type: str | None = None
    byte_size: int = 0
    gap_reason: str | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)


def _has_captcha_gate(html_bytes: bytes) -> bool:
    sample = html_bytes[:65_536].decode("utf-8", errors="ignore")
    return bool(_CAPTCHA_MARKERS.search(sample))


def save_content_addressed(payload: bytes, extension: str = ".bin") -> tuple[str, Path]:
    """Store binary artifact under data/artifacts/<sha256[:2]>/<sha256><ext>."""
    digest = hashlib.sha256(payload).hexdigest()
    ext = extension if extension.startswith(".") else f".{extension}"
    target = ARTIFACTS_DIR / digest[:2] / f"{digest}{ext}"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(target)
    return digest, target


class BrowserUseBaaSClient:
    """Zero-LLM client for Browser-Use Cloud v4 standalone BaaS (/api/v4/browsers only)."""

    def __init__(
        self,
        api_key: str | None = None,
        budget: HarvesterBudgetState | None = None,
        base_url: str = BROWSER_USE_V4_BASE,
    ) -> None:
        self.api_key = api_key or BROWSER_USE_API_KEY
        if not self.api_key:
            raise ValueError("BROWSER_USE_API_KEY is required for Browser-Use CDP fallback.")
        self.budget = budget or HarvesterBudgetState()
        self.base_url = base_url.rstrip("/")
        self._headers = {
            "X-Browser-Use-API-Key": self.api_key,
            "Content-Type": "application/json",
        }

    def create_network_policy(self, name: str, block_domains: list[str]) -> str:
        """Create a domain-blocking network policy via POST /api/v4/network-policies."""
        with httpx.Client(headers=self._headers, timeout=30.0) as client:
            resp = client.post(
                f"{self.base_url}/network-policies",
                json={
                    "name": name,
                    "defaultAction": "allow",
                    "block": {"domains": block_domains},
                },
            )
            resp.raise_for_status()
            return str(resp.json()["id"])

    @contextmanager
    def open_browser(
        self,
        *,
        proxy_country_code: str | None = None,
        network_policy_id: str | None = None,
        profile_id: str | None = None,
        timeout_minutes: int = 10,
        metadata: dict[str, str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Provision a zero-LLM cloud Chromium session and guarantee stop + telemetry on exit."""
        self.budget.check_before_browser_call()
        payload: dict[str, Any] = {
            "proxyCountryCode": proxy_country_code,  # Explicit null disables paid proxy!
            "solveCaptchas": False,  # Never auto-solve CAPTCHAs.
            "pdfRendererEnabled": False,  # Save PDFs to remote download dir.
            "enableRecording": False,
            "timeout": int(timeout_minutes),
        }
        if network_policy_id:
            payload["networkPolicyId"] = network_policy_id
        if profile_id:
            payload["profileId"] = profile_id
        if metadata:
            payload["metadata"] = metadata

        started_mono = time.monotonic()
        session_id: str | None = None
        with httpx.Client(headers=self._headers, timeout=45.0) as client:
            create_resp = client.post(f"{self.base_url}/browsers", json=payload)
            create_resp.raise_for_status()
            session = create_resp.json()
            session_id = str(session["id"])
            try:
                yield session
            finally:
                elapsed_min = (time.monotonic() - started_mono) / 60.0
                # Always stop the remote browser (closing CDP does not stop billing).
                try:
                    client.patch(
                        f"{self.base_url}/browsers/{session_id}",
                        json={"action": "stop"},
                    )
                finally:
                    # Fetch exact billing telemetry after stop.
                    try:
                        view = client.get(f"{self.base_url}/browsers/{session_id}").json()
                        self.budget.record_session_usage(
                            proxy_used_mb=float(view.get("proxyUsedMb") or 0.0),
                            browser_minutes=elapsed_min,
                            proxy_cost_usd=float(view.get("proxyCost") or 0.0),
                            browser_cost_usd=float(view.get("browserCost") or 0.0),
                        )
                    except httpx.HTTPError:
                        self.budget.record_session_usage(0.0, elapsed_min, 0.0, 0.0)

    def switch_proxy_mode(
        self,
        session_id: str,
        mode: Literal["direct", "managed"] = "managed",
        country: str = "us",
    ) -> dict[str, Any]:
        """Switch proxy mode live on an existing session via PATCH /browsers/{id}/proxy."""
        self.budget.check_before_browser_call()
        body: dict[str, Any] = {"mode": mode}
        if mode == "managed":
            body["country"] = country
        with httpx.Client(headers=self._headers, timeout=30.0) as client:
            resp = client.patch(f"{self.base_url}/browsers/{session_id}/proxy", json=body)
            resp.raise_for_status()
            return dict(resp.json())

    def list_downloads(self, session_id: str) -> list[dict[str, Any]]:
        """List remote files downloaded during a session via GET /browsers/{id}/downloads."""
        with httpx.Client(headers=self._headers, timeout=30.0) as client:
            resp = client.get(f"{self.base_url}/browsers/{session_id}/downloads")
            resp.raise_for_status()
            return list(resp.json().get("files", []))


def fetch_httpx_first(
    url: str,
    *,
    allow_cdp_fallback: bool = False,
    wait_selector: str | None = None,
    budget: HarvesterBudgetState | None = None,
    timeout_seconds: float = 30.0,
) -> FetchResult:
    """Fetch a URL over direct httpx first; fall back to zero-LLM Browser-Use CDP only on failure."""
    headers = {
        "User-Agent": "usaid-audit/0.1 (public-record research; httpx-first)",
        "Accept": "*/*",
    }
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout_seconds, headers=headers) as client:
            resp = client.get(url)
            if resp.status_code == 200 and resp.content:
                ctype = resp.headers.get("content-type", "")
                if "html" in ctype.lower() and _has_captcha_gate(resp.content):
                    return FetchResult(
                        url=url,
                        final_url=str(resp.url),
                        status="UNSCREENED_ARTIFACT_GAP",
                        transport_used="httpx",
                        gap_reason="CAPTCHA_BLOCKED",
                    )
                ext = ".pdf" if "pdf" in ctype.lower() else ".html" if "html" in ctype.lower() else ".bin"
                sha, path = save_content_addressed(resp.content, ext)
                return FetchResult(
                    url=url,
                    final_url=str(resp.url),
                    status="COMPLETED",
                    transport_used="httpx",
                    sha256=sha,
                    local_path=path,
                    media_type=ctype,
                    byte_size=len(resp.content),
                )
            if resp.status_code == 404:
                return FetchResult(
                    url=url,
                    final_url=str(resp.url),
                    status="UNSCREENED_ARTIFACT_GAP",
                    transport_used="httpx",
                    gap_reason="HTTP_NOT_FOUND",
                )
            if resp.status_code in (403, 429) and _has_captcha_gate(resp.content):
                return FetchResult(
                    url=url,
                    final_url=str(resp.url),
                    status="UNSCREENED_ARTIFACT_GAP",
                    transport_used="httpx",
                    gap_reason="CAPTCHA_BLOCKED",
                )
    except httpx.HTTPError:
        if not allow_cdp_fallback:
            return FetchResult(
                url=url,
                final_url=url,
                status="UNSCREENED_ARTIFACT_GAP",
                transport_used="httpx",
                gap_reason="WAF_OR_403_BLOCKED",
            )

    if not allow_cdp_fallback:
        return FetchResult(
            url=url,
            final_url=url,
            status="UNSCREENED_ARTIFACT_GAP",
            transport_used="httpx",
            gap_reason="WAF_OR_403_BLOCKED",
        )

    # Tier 2 fallback: zero-LLM Playwright over Browser-Use Cloud v4 CDP.
    from playwright.sync_api import sync_playwright

    baas = BrowserUseBaaSClient(budget=budget)
    with baas.open_browser(proxy_country_code=None, timeout_minutes=5) as session:
        cdp_url = session.get("cdpUrl")
        if not cdp_url:
            return FetchResult(
                url=url,
                final_url=url,
                status="UNSCREENED_ARTIFACT_GAP",
                transport_used="browser_use_cdp",
                gap_reason="WAF_OR_403_BLOCKED",
            )
        with sync_playwright() as pw:
            browser = pw.chromium.connect_over_cdp(cdp_url)
            context = browser.contexts[0] if browser.contexts else browser.new_context()
            page = context.new_page()
            resp = page.goto(url, wait_until="domcontentloaded", timeout=int(timeout_seconds * 1000))
            if wait_selector:
                page.wait_for_selector(wait_selector, timeout=15_000)
            html_bytes = page.content().encode("utf-8")
            final_url = page.url
            status_code = resp.status if resp else 0
            browser.close()

        if _has_captcha_gate(html_bytes):
            return FetchResult(
                url=url,
                final_url=final_url,
                status="UNSCREENED_ARTIFACT_GAP",
                transport_used="browser_use_cdp",
                gap_reason="CAPTCHA_BLOCKED",
            )
        if status_code >= 400:
            return FetchResult(
                url=url,
                final_url=final_url,
                status="UNSCREENED_ARTIFACT_GAP",
                transport_used="browser_use_cdp",
                gap_reason="WAF_OR_403_BLOCKED",
            )

        sha, path = save_content_addressed(html_bytes, ".html")
        return FetchResult(
            url=url,
            final_url=final_url,
            status="COMPLETED",
            transport_used="browser_use_cdp",
            sha256=sha,
            local_path=path,
            media_type="text/html; charset=utf-8",
            byte_size=len(html_bytes),
            telemetry={"session_id": session.get("id")},
        )
