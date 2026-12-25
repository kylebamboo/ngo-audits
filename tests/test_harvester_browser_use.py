"""Unit tests for strict httpx-first, zero-LLM Browser-Use Cloud v4 CDP wiring."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import httpx
import pytest

from harvester.transport import (
    BrowserUseBaaSClient,
    BudgetCircuitOpen,
    ForbiddenLLMEndpointError,
    HarvesterBudgetState,
    _assert_zero_llm_endpoint,
    fetch_httpx_first,
    needs_js_rendering,
)


def test_forbidden_llm_endpoints_structurally_blocked() -> None:
    """Zero-LLM rule: /runs, /sessions, /tasks, /skills, /agent MUST always raise."""
    for bad in (
        "https://api.browser-use.com/api/v4/runs",
        "https://api.browser-use.com/api/v4/sessions",
        "https://api.browser-use.com/api/v2/tasks",
        "https://api.browser-use.com/api/v4/skills",
    ):
        with pytest.raises(ForbiddenLLMEndpointError):
            _assert_zero_llm_endpoint(bad)
        with pytest.raises(ForbiddenLLMEndpointError):
            BrowserUseBaaSClient(api_key="test-key", base_url=bad)


def test_js_spa_shell_detection_vs_captcha_and_real_html() -> None:
    """Detect empty JS SPA shells without ever misclassifying CAPTCHAs or normal HTML."""
    spa_html = b'<html><body><noscript>You need to enable JavaScript to run this app.</noscript><div id="root"></div></body></html>'
    assert needs_js_rendering(spa_html) is True

    real_html = b"<html><body><h1>Annual Audit Report</h1><p>" + (b"Verified financial table data. " * 20) + b"</p></body></html>"
    assert needs_js_rendering(real_html) is False
    assert needs_js_rendering(real_html, wait_selector="#dynamic-table") is True

    captcha_html = b'<html><body><div class="cf-turnstile"></div>Please verify you are human</body></html>'
    assert needs_js_rendering(captcha_html) is False


def test_httpx_success_never_opens_browser_use(monkeypatch: pytest.MonkeyPatch) -> None:
    """When httpx returns HTTP 200 non-SPA content, Browser-Use MUST NEVER be invoked."""

    class _FakeResp:
        status_code = 200
        url = "https://example.org/report.html"
        headers = {"content-type": "text/html; charset=utf-8"}
        content = b"<html><body><h1>Public NGO Report</h1><p>" + (b"Detailed ledger row. " * 20) + b"</p></body></html>"

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str) -> _FakeResp:
            return _FakeResp()

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("BrowserUseBaaSClient must NOT be called when httpx succeeds!")

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    monkeypatch.setattr(BrowserUseBaaSClient, "open_browser", _boom)

    res = fetch_httpx_first("https://example.org/report.html", allow_cdp_fallback=True)
    assert res.status == "COMPLETED"
    assert res.transport_used == "httpx"
    assert res.sha256 is not None


def test_captcha_on_httpx_never_falls_back_to_browser_use(monkeypatch: pytest.MonkeyPatch) -> None:
    """CAPTCHA / anti-bot gates MUST log UNSCREENED_ARTIFACT_GAP without invoking Browser-Use."""

    class _CaptchaResp:
        status_code = 403
        url = "https://blocked.example.org/"
        headers = {"content-type": "text/html"}
        content = b"<html><title>Just a moment...</title><div class='cf-turnstile'></div></html>"

    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str) -> _CaptchaResp:
            return _CaptchaResp()

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("BrowserUseBaaSClient must NEVER be called to bypass a CAPTCHA!")

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    monkeypatch.setattr(BrowserUseBaaSClient, "open_browser", _boom)

    res = fetch_httpx_first("https://blocked.example.org/", allow_cdp_fallback=True)
    assert res.status == "UNSCREENED_ARTIFACT_GAP"
    assert res.gap_reason == "CAPTCHA_BLOCKED"
    assert res.transport_used == "httpx"


def test_cdp_fallback_enforces_zero_llm_defaults_and_propagates_post_stop_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When httpx gets an empty JS SPA shell and allow_cdp_fallback=True, CDP runs with exact post-stop telemetry."""

    class _SpaResp:
        status_code = 200
        url = "https://spa.example.org/awards"
        headers = {"content-type": "text/html"}
        content = b'<html><body><noscript>Enable JavaScript</noscript><div id="root"></div></body></html>'

    class _FakeHttpxClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeHttpxClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str) -> _SpaResp:
            return _SpaResp()

    captured_kwargs: dict[str, Any] = {}

    @contextmanager
    def _fake_open_browser(self: Any, **kwargs: Any):
        captured_kwargs.update(kwargs)
        telemetry_box = {
            "session_id": "11111111-2222-3333-4444-555555555555",
            "proxy_mode": "direct",
            "proxy_used_mb": 0.0,
            "browser_minutes": 0.0,
            "proxy_cost_usd": 0.0,
            "browser_cost_usd": 0.0,
            "llm_cost_usd": 0.0,
        }
        try:
            yield {
                "id": "11111111-2222-3333-4444-555555555555",
                "cdpUrl": "wss://fake.browser-use.local/cdp",
                "_telemetry": telemetry_box,
            }
        finally:
            telemetry_box.update(
                {
                    "proxy_used_mb": 0.0,
                    "browser_minutes": 0.12,
                    "proxy_cost_usd": 0.0,
                    "browser_cost_usd": 0.0025,
                    "llm_cost_usd": 0.0,
                }
            )
            self.budget.record_session_usage(0.0, 0.12, 0.0, 0.0025)

    class _FakePage:
        url = "https://spa.example.org/awards"

        def goto(self, url: str, **kwargs: Any) -> Any:
            return type("R", (), {"status": 200})()

        def wait_for_load_state(self, state: str, **kwargs: Any) -> None:
            return None

        def content(self) -> str:
            return "<html><body><div id='root'><h1>Rendered Award Table</h1><p>$15,140,000</p></div></body></html>"

        def close(self) -> None:
            return None

    class _FakeContext:
        def new_page(self) -> _FakePage:
            return _FakePage()

    class _FakeBrowser:
        contexts = [_FakeContext()]

        def close(self) -> None:
            return None

    class _FakePW:
        chromium = type("C", (), {"connect_over_cdp": staticmethod(lambda url: _FakeBrowser())})()

        def __enter__(self) -> _FakePW:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    import playwright.sync_api as pw_sync

    monkeypatch.setattr(httpx, "Client", _FakeHttpxClient)
    monkeypatch.setattr(BrowserUseBaaSClient, "open_browser", _fake_open_browser)
    monkeypatch.setattr(pw_sync, "sync_playwright", lambda: _FakePW())

    budget = HarvesterBudgetState()
    res = fetch_httpx_first("https://spa.example.org/awards", allow_cdp_fallback=True, budget=budget)
    assert res.status == "COMPLETED"
    assert res.transport_used == "browser_use_cdp"
    assert captured_kwargs["proxy_country_code"] is None
    assert res.telemetry["browser_cost_usd"] == pytest.approx(0.0025)
    assert res.telemetry["llm_cost_usd"] == 0.0
    assert res.telemetry["httpx_failure_reason"] == "JS_SPA_SHELL_DETECTED"
    assert budget.used_usd == pytest.approx(0.0025)


def test_budget_circuit_breaker_blocks_llm_or_overspend() -> None:
    """HarvesterBudgetState strictly blocks any LLM spend > $0.00 or USD cap breach."""
    b = HarvesterBudgetState(llm_usd=0.0001)
    with pytest.raises(BudgetCircuitOpen, match="LLM"):
        b.check_before_browser_call()


def test_incapsula_and_grecaptcha_detected_as_captcha_gate() -> None:
    """Imperva Incapsula & g-recaptcha state portals are detected and never bypassed."""
    from harvester.transport import _has_captcha_gate

    assert _has_captcha_gate(b'<html><script src="/_Incapsula_Resource?SWJIYLWA=123"></script></html>') is True
    assert _has_captcha_gate(b'<div class="g-recaptcha" data-sitekey="abc"></div>') is True


def test_extract_ngo_linked_corporations_live_phdc() -> None:
    """Extracting linked corporations from PHDC (23-1664406) yields its 5 Part VII-B contractors."""
    from harvester.ngo_corp_tracer import extract_ngo_linked_corporations

    corps = extract_ngo_linked_corporations("231664406")
    assert len(corps) == 5
    names = {c["corp_name_norm"] for c in corps}
    assert "MC GILLIAN DONNELLY" in names
    assert "3200 GERMANTOWN ASSOCIATES" in names

