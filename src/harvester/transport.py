"""Phase 4 strict httpx-first fetcher with zero-LLM Browser-Use Cloud v4 CDP fallback.

Operating constraints enforced structurally in this module:
1. Always attempt direct `httpx` first; never open a Browser-Use session when httpx succeeds
   with complete non-SPA content.
2. Zero LLM calls: NEVER call `/api/v4/runs`, `/api/v4/sessions`, `/tasks`, `/skills`,
   or any Browser-Use Agent loop.
3. Explicit v4 defaults override:
   - `proxyCountryCode: None` (omitting defaults to paid `"us"` proxy).
   - `solveCaptchas: False` (omitting defaults to `True`; CAPTCHAs are logged as gaps).
   - `pdfRendererEnabled: False` (downloads saved to remote dir, pulled via `/downloads`).
4. Never bypass CAPTCHAs, Turnstile, WAF challenges, or anti-bot gates: immediately log
   `UNSCREENED_ARTIFACT_GAP (CAPTCHA_BLOCKED)` and stop.
5. Always stop cloud browser sessions in `finally:` via `PATCH /api/v4/browsers/{id}`
   with `{"action": "stop"}` and surface exact billing telemetry (`proxyUsedMb`, `proxyCost`,
   `browserCost`, `llm_cost_usd = 0.0`).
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
BROWSER_USE_BILLING_URL = "https://api.browser-use.com/api/v2/billing/account"

# Hard per-run budget caps (Phase 4 is strictly zero-LLM).
MAX_PROXY_MB_PER_RUN = 500.0
MAX_BROWSER_MINUTES_PER_RUN = 60.0
MAX_HARVESTER_USD_PER_RUN = 10.00
MAX_HARVESTER_LLM_USD_PER_RUN = 0.00

_FORBIDDEN_LLM_ENDPOINTS = ("/runs", "/sessions", "/tasks", "/skills", "/agent")

_CAPTCHA_MARKERS = re.compile(
    r"(cf-turnstile|challenges\.cloudflare\.com|hcaptcha\.com|h-captcha|recaptcha/api\.js|g-recaptcha|"
    r"verify you are human|are you a robot|px-captcha|perimeterx|datadome|"
    r"_incapsula_resource|incapsula|ak_bmsc|"
    r"attention required!\s*\|\s*cloudflare|just a moment\.\.\.|"
    r"<title>\s*security check\s*</title>)",
    re.IGNORECASE,
)

_JS_SPA_SHELL_MARKERS = re.compile(
    r"(<noscript>[^<]*(enable javascript|javascript is required|requires javascript)[^<]*</noscript>|"
    r'<div\s+id=["\'](root|app|__next)["\']\s*>\s*</div>)',
    re.IGNORECASE,
)

_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


class BudgetCircuitOpen(RuntimeError):
    """Raised before any browser API call when a hard budget limit is exceeded."""


class CaptchaBlockedError(RuntimeError):
    """Raised when a portal presents a CAPTCHA/anti-bot gate (never bypassed)."""


class ForbiddenLLMEndpointError(RuntimeError):
    """Raised if any caller attempts to invoke a Browser-Use LLM/Agent endpoint."""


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


def _visible_html_text_len(html_text: str) -> int:
    stripped = _SCRIPT_STYLE_RE.sub(" ", html_text)
    plain = re.sub(r"\s+", " ", _TAG_RE.sub(" ", stripped)).strip()
    return len(plain)


def needs_js_rendering(html_bytes: bytes, *, wait_selector: str | None = None) -> bool:
    """Return True if static HTML looks like an unrendered JS SPA shell (never for CAPTCHAs)."""
    if _has_captcha_gate(html_bytes):
        return False
    text = html_bytes[:131_072].decode("utf-8", errors="ignore")
    if wait_selector:
        # Simple static check for id/class selector presence when caller requires rendered DOM
        sel = wait_selector.strip()
        if sel.startswith("#") and sel[1:] and sel[1:] not in text:
            return True
        if sel.startswith(".") and sel[1:] and sel[1:] not in text:
            return True
    if _JS_SPA_SHELL_MARKERS.search(text) and _visible_html_text_len(text) < 250:
        return True
    return False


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


def _assert_zero_llm_endpoint(path_or_url: str) -> None:
    low = path_or_url.lower()
    for bad in _FORBIDDEN_LLM_ENDPOINTS:
        if bad in low:
            raise ForbiddenLLMEndpointError(
                f"Blocked forbidden Browser-Use LLM endpoint {bad!r} in {path_or_url!r}; "
                "only zero-LLM /browsers CDP API is permitted."
            )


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
        _assert_zero_llm_endpoint(self.base_url)
        self._headers = {
            "X-Browser-Use-API-Key": self.api_key,
            "Content-Type": "application/json",
        }

    def get_billing_account(self) -> dict[str, Any]:
        """Read-only $0.00 billing/account credit & concurrency check."""
        with httpx.Client(headers=self._headers, timeout=15.0) as client:
            resp = client.get(BROWSER_USE_BILLING_URL)
            resp.raise_for_status()
            return dict(resp.json())

    def list_browsers(self, *, page_size: int = 10) -> list[dict[str, Any]]:
        """Read-only list of recent cloud browser sessions (zero LLM)."""
        url = f"{self.base_url}/browsers"
        _assert_zero_llm_endpoint(url)
        with httpx.Client(headers=self._headers, timeout=20.0) as client:
            resp = client.get(url, params={"pageSize": page_size})
            resp.raise_for_status()
            return list(resp.json().get("items", []))

    def create_network_policy(self, name: str, block_domains: list[str]) -> str:
        """Create a domain-blocking network policy via POST /api/v4/network-policies."""
        url = f"{self.base_url}/network-policies"
        _assert_zero_llm_endpoint(url)
        with httpx.Client(headers=self._headers, timeout=30.0) as client:
            resp = client.post(
                url,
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
        timeout_minutes: int = 5,
        metadata: dict[str, str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Provision a zero-LLM cloud Chromium session and guarantee stop + exact telemetry on exit.

        The yielded `session` dict includes a mutable `session["_telemetry"]` dict that is
        populated in `finally:` immediately after stopping the cloud browser, so callers can
        read exact `proxy_used_mb`, `browser_minutes`, `proxy_cost_usd`, `browser_cost_usd`,
        and `llm_cost_usd` (always 0.0) right after the `with` block exits.
        """
        self.budget.check_before_browser_call()
        url = f"{self.base_url}/browsers"
        _assert_zero_llm_endpoint(url)
        payload: dict[str, Any] = {
            "proxyCountryCode": proxy_country_code,  # Explicit null disables paid proxy!
            "solveCaptchas": False,  # Never auto-solve CAPTCHAs.
            "pdfRendererEnabled": False,  # Save PDFs to remote download dir.
            "enableRecording": False,
            "timeout": max(1, min(int(timeout_minutes), 60)),
        }
        if network_policy_id:
            payload["networkPolicyId"] = network_policy_id
        if profile_id:
            payload["profileId"] = profile_id
        if metadata:
            payload["metadata"] = metadata

        started_mono = time.monotonic()
        telemetry_box: dict[str, Any] = {
            "session_id": None,
            "proxy_mode": "managed" if proxy_country_code else "direct",
            "proxy_used_mb": 0.0,
            "browser_minutes": 0.0,
            "proxy_cost_usd": 0.0,
            "browser_cost_usd": 0.0,
            "llm_cost_usd": 0.0,
        }
        session_id: str | None = None
        with httpx.Client(headers=self._headers, timeout=45.0) as client:
            create_resp = client.post(url, json=payload)
            create_resp.raise_for_status()
            session = dict(create_resp.json())
            session_id = str(session["id"])
            telemetry_box["session_id"] = session_id
            session["_telemetry"] = telemetry_box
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
                    proxy_mb = 0.0
                    proxy_cost = 0.0
                    browser_cost = 0.0
                    try:
                        view_resp = client.get(f"{self.base_url}/browsers/{session_id}")
                        if view_resp.status_code == 200:
                            view = view_resp.json()
                            proxy_mb = float(view.get("proxyUsedMb") or 0.0)
                            proxy_cost = float(view.get("proxyCost") or 0.0)
                            browser_cost = float(view.get("browserCost") or 0.0)
                    except (httpx.HTTPError, ValueError, TypeError):
                        pass
                    telemetry_box.update(
                        {
                            "proxy_used_mb": proxy_mb,
                            "browser_minutes": round(elapsed_min, 5),
                            "proxy_cost_usd": proxy_cost,
                            "browser_cost_usd": browser_cost,
                            "llm_cost_usd": 0.0,
                        }
                    )
                    self.budget.record_session_usage(
                        proxy_used_mb=proxy_mb,
                        browser_minutes=elapsed_min,
                        proxy_cost_usd=proxy_cost,
                        browser_cost_usd=browser_cost,
                    )

    def switch_proxy_mode(
        self,
        session_id: str,
        mode: Literal["direct", "managed"] = "managed",
        country: str = "us",
    ) -> dict[str, Any]:
        """Switch proxy mode live on an existing session via PATCH /browsers/{id}/proxy."""
        self.budget.check_before_browser_call()
        url = f"{self.base_url}/browsers/{session_id}/proxy"
        _assert_zero_llm_endpoint(url)
        body: dict[str, Any] = {"mode": mode}
        if mode == "managed":
            body["country"] = country
        with httpx.Client(headers=self._headers, timeout=30.0) as client:
            resp = client.patch(url, json=body)
            resp.raise_for_status()
            return dict(resp.json())

    def list_downloads(self, session_id: str) -> list[dict[str, Any]]:
        """List remote files downloaded during a session via GET /browsers/{id}/downloads."""
        url = f"{self.base_url}/browsers/{session_id}/downloads"
        _assert_zero_llm_endpoint(url)
        with httpx.Client(headers=self._headers, timeout=30.0) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return list(resp.json().get("files", []))

    def download_remote_file(self, session_id: str, filename: str) -> bytes:
        """Retrieve a remote downloaded artifact bytes from GET /browsers/{id}/downloads/{filename}."""
        url = f"{self.base_url}/browsers/{session_id}/downloads/{filename}"
        _assert_zero_llm_endpoint(url)
        with httpx.Client(headers=self._headers, timeout=60.0) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.content


def fetch_via_cdp_browser(
    browser: Any,
    url: str,
    *,
    wait_selector: str | None = None,
    timeout_seconds: float = 30.0,
    session_id: str | None = None,
    telemetry_ref: dict[str, Any] | None = None,
) -> FetchResult:
    """Fetch one URL over an already-connected Playwright CDP browser (zero LLM, zero CAPTCHA bypass)."""
    context = browser.contexts[0] if browser.contexts else browser.new_context()
    page = context.new_page()
    try:
        resp = page.goto(url, wait_until="domcontentloaded", timeout=int(timeout_seconds * 1000))
        if wait_selector:
            page.wait_for_selector(wait_selector, timeout=15_000)
        else:
            # Give lightweight SPAs a brief network settle window without stalling on long-poll sockets
            try:
                page.wait_for_load_state("networkidle", timeout=5_000)
            except Exception:
                pass
        html_bytes = page.content().encode("utf-8")
        final_url = page.url
        status_code = resp.status if resp else 0
    except Exception as exc:
        return FetchResult(
            url=url,
            final_url=url,
            status="UNSCREENED_ARTIFACT_GAP",
            transport_used="browser_use_cdp",
            gap_reason="WAF_OR_403_BLOCKED",
            telemetry={"session_id": session_id, "error": str(exc)[:240]},
        )
    finally:
        try:
            page.close()
        except Exception:
            pass

    if _has_captcha_gate(html_bytes):
        return FetchResult(
            url=url,
            final_url=final_url,
            status="UNSCREENED_ARTIFACT_GAP",
            transport_used="browser_use_cdp",
            gap_reason="CAPTCHA_BLOCKED",
            telemetry=dict(telemetry_ref or {"session_id": session_id}),
        )
    if status_code == 404:
        return FetchResult(
            url=url,
            final_url=final_url,
            status="UNSCREENED_ARTIFACT_GAP",
            transport_used="browser_use_cdp",
            gap_reason="HTTP_NOT_FOUND",
            telemetry=dict(telemetry_ref or {"session_id": session_id}),
        )
    if status_code >= 400:
        return FetchResult(
            url=url,
            final_url=final_url,
            status="UNSCREENED_ARTIFACT_GAP",
            transport_used="browser_use_cdp",
            gap_reason="WAF_OR_403_BLOCKED",
            telemetry=dict(telemetry_ref or {"session_id": session_id}),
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
        telemetry=dict(telemetry_ref or {"session_id": session_id}),
    )


def fetch_httpx_first(
    url: str,
    *,
    allow_cdp_fallback: bool = False,
    wait_selector: str | None = None,
    budget: HarvesterBudgetState | None = None,
    timeout_seconds: float = 30.0,
    force_cdp_for_test: bool = False,
) -> FetchResult:
    """Fetch a URL over direct httpx first; fall back to zero-LLM Browser-Use CDP only on failure.

    Strict rules:
      - If direct `httpx` returns HTTP 200 with complete content (not CAPTCHA, not empty JS SPA shell),
        return immediately at $0.00 without ever calling Browser-Use.
      - If direct `httpx` sees HTTP 404 or any CAPTCHA/anti-bot marker (Turnstile/hCaptcha/reCAPTCHA/
        DataDome/Cloudflare Challenge/Security Check), return `UNSCREENED_ARTIFACT_GAP` immediately
        without calling Browser-Use (never bypass CAPTCHAs!).
      - Only when `allow_cdp_fallback=True` AND `httpx` failed (network/non-CAPTCHA 403/5xx or
        unrendered JS SPA shell) does this open a single zero-LLM Browser-Use Cloud v4 CDP browser
        (`proxyCountryCode=None`, `solveCaptchas=False`), capture the rendered page, stop the browser,
        and return exact billing telemetry.
    """
    headers = {
        "User-Agent": "usaid-audit/0.1 (public-record research; httpx-first)",
        "Accept": "*/*",
    }
    httpx_failure_reason: str | None = None

    if not force_cdp_for_test:
        try:
            with httpx.Client(follow_redirects=True, timeout=timeout_seconds, headers=headers) as client:
                resp = client.get(url)
                if resp.status_code == 200 and resp.content:
                    ctype = resp.headers.get("content-type", "")
                    is_html = "html" in ctype.lower()
                    if is_html and _has_captcha_gate(resp.content):
                        return FetchResult(
                            url=url,
                            final_url=str(resp.url),
                            status="UNSCREENED_ARTIFACT_GAP",
                            transport_used="httpx",
                            gap_reason="CAPTCHA_BLOCKED",
                        )
                    if is_html and needs_js_rendering(resp.content, wait_selector=wait_selector):
                        httpx_failure_reason = "JS_SPA_SHELL_DETECTED"
                    else:
                        ext = (
                            ".pdf"
                            if "pdf" in ctype.lower()
                            else ".json"
                            if "json" in ctype.lower()
                            else ".html"
                            if is_html
                            else ".bin"
                        )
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
                elif resp.status_code == 404:
                    return FetchResult(
                        url=url,
                        final_url=str(resp.url),
                        status="UNSCREENED_ARTIFACT_GAP",
                        transport_used="httpx",
                        gap_reason="HTTP_NOT_FOUND",
                    )
                elif _has_captcha_gate(resp.content) or resp.status_code == 999:
                    # Never invoke Browser-Use to bypass CAPTCHA / anti-bot gates!
                    return FetchResult(
                        url=url,
                        final_url=str(resp.url),
                        status="UNSCREENED_ARTIFACT_GAP",
                        transport_used="httpx",
                        gap_reason="CAPTCHA_BLOCKED",
                    )
                else:
                    httpx_failure_reason = f"HTTP_{resp.status_code}"
        except httpx.HTTPError as exc:
            httpx_failure_reason = f"HTTPX_ERROR:{type(exc).__name__}"

    if not allow_cdp_fallback:
        return FetchResult(
            url=url,
            final_url=url,
            status="UNSCREENED_ARTIFACT_GAP",
            transport_used="httpx",
            gap_reason="WAF_OR_403_BLOCKED",
            telemetry={"httpx_failure_reason": httpx_failure_reason},
        )

    # Tier 2 fallback: zero-LLM Playwright over Browser-Use Cloud v4 CDP.
    from playwright.sync_api import sync_playwright

    baas = BrowserUseBaaSClient(budget=budget)
    telemetry_box: dict[str, Any] = {}
    cdp_result: FetchResult | None = None

    with baas.open_browser(
        proxy_country_code=None,
        timeout_minutes=5,
        metadata={"purpose": "usaid-audit-httpx-fallback", "llm": "disabled"},
    ) as session:
        telemetry_box = session["_telemetry"]
        cdp_url = session.get("cdpUrl")
        if not cdp_url:
            cdp_result = FetchResult(
                url=url,
                final_url=url,
                status="UNSCREENED_ARTIFACT_GAP",
                transport_used="browser_use_cdp",
                gap_reason="WAF_OR_403_BLOCKED",
            )
        else:
            with sync_playwright() as pw:
                browser = pw.chromium.connect_over_cdp(cdp_url)
                try:
                    cdp_result = fetch_via_cdp_browser(
                        browser,
                        url,
                        wait_selector=wait_selector,
                        timeout_seconds=timeout_seconds,
                        session_id=str(session.get("id") or ""),
                    )
                finally:
                    browser.close()

    # Exit `with baas.open_browser(...)` FIRST so `telemetry_box` has exact post-stop billing!
    assert cdp_result is not None
    final_telemetry = dict(cdp_result.telemetry)
    final_telemetry.update(telemetry_box)
    final_telemetry["httpx_failure_reason"] = httpx_failure_reason
    return FetchResult(
        url=cdp_result.url,
        final_url=cdp_result.final_url,
        status=cdp_result.status,
        transport_used=cdp_result.transport_used,
        sha256=cdp_result.sha256,
        local_path=cdp_result.local_path,
        media_type=cdp_result.media_type,
        byte_size=cdp_result.byte_size,
        gap_reason=cdp_result.gap_reason,
        telemetry=final_telemetry,
    )
