"""Zero-dependency HTTP server for the 4-Pane USAID Forensic Workbench (`usaid-workbench`)."""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from harvester.worker import get_harvester_status
from workbench.drilldown import get_investigative_drilldown
from workbench.feedback import add_comment, get_feedback_summary, get_target_feedback, toggle_like
from workbench.queries import (
    get_detector_leads,
    get_dossier_detail,
    get_dossiers_and_engagements,
    get_entity_graph,
    get_investigative_stories,
    get_live_blind_feed,
    get_macro_overview,
    get_ngo_capture_curve,
    get_org_people_cross_section,
    get_person_ground_zero_breakout,
    get_poi_ego_graph,
    get_poi_family_network,
    get_poi_paths,
    get_poi_summary,
    search_entities,
    search_poi_nodes,
)
from workbench.translator import PLAIN_TERMS_GLOSSARY, translate_payload

STATIC_DIR = Path(__file__).resolve().parent / "static"

_STATIC_ICONS: dict[str, tuple[str, str]] = {
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
    "/favicon.ico": ("favicon.ico", "image/x-icon"),
    "/favicon-32x32.png": ("favicon-32x32.png", "image/png"),
    "/apple-touch-icon.png": ("apple-touch-icon.png", "image/png"),
}

_HTML_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.plot.ly https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self'; "
    "font-src 'self' data:; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)

_PROXY_HEADERS = (
    "X-Forwarded-For",
    "X-Real-IP",
    "Forwarded",
    "CF-Connecting-IP",
    "True-Client-IP",
    "X-Forwarded-Host",
)


class _SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding-window rate limiter for public POST endpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], collections.deque[float]] = {}

    def allow(self, bucket: str, ip: str, *, limit: int, window_sec: float = 60.0) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - window_sec
        key = (bucket, ip)
        with self._lock:
            dq = self._hits.setdefault(key, collections.deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(window_sec - (now - dq[0])) + 1)
                return False, retry_after
            dq.append(now)
            if len(self._hits) > 10_000:
                self._hits.clear()
            return True, 0


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with SO_REUSEADDR, daemon worker threads, public-mode flag, and rate limiter."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        public_mode: bool = False,
    ) -> None:
        self.public_mode = public_mode
        self.rate_limiter = _SlidingWindowRateLimiter()
        super().__init__(server_address, handler_cls)


class WorkbenchHandler(BaseHTTPRequestHandler):
    """Serve the single-column investigative workbench app and read-only DuckDB forensic API."""

    timeout = 15.0

    def version_string(self) -> str:
        """Mask Python/OS version fingerprinting in the HTTP Server header."""
        return "usaid-workbench"

    def _sanitize_param(self, qs: dict[str, list[str]], key: str, default: str = "", *, max_len: int = 128) -> str:
        raw = (qs.get(key) or [default])[0]
        if "\x00" in raw:
            raise ValueError(f"Null byte rejected in parameter '{key}'.")
        cleaned = "".join(ch for ch in raw if ch >= " " and ch != "\x7f").strip()
        if len(cleaned) > max_len:
            raise ValueError(f"Parameter '{key}' exceeds maximum length ({max_len}).")
        return cleaned

    def _send_security_headers(self, *, is_html: bool = False) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "geolocation=(), microphone=(), camera=(), interest-cohort=()")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")
        if is_html:
            self.send_header("Content-Security-Policy", _HTML_CSP)

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK, *, head_only: bool = False) -> None:
        raw = (json.dumps(payload, default=str) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self._send_security_headers(is_html=False)
        self.end_headers()
        if not head_only:
            self.wfile.write(raw)

    def _send_html(self, html: str, *, head_only: bool = False) -> None:
        raw = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self._send_security_headers(is_html=True)
        self.end_headers()
        if not head_only:
            self.wfile.write(raw)

    def _send_static_icon(self, filename: str, content_type: str, *, head_only: bool = False) -> None:
        raw = (STATIC_DIR / filename).read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        if not head_only:
            self.wfile.write(raw)

    def do_HEAD(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_html((STATIC_DIR / "index.html").read_text(encoding="utf-8"), head_only=True)
            return
        if parsed.path in _STATIC_ICONS:
            fname, ctype = _STATIC_ICONS[parsed.path]
            self._send_static_icon(fname, ctype, head_only=True)
            return
        if parsed.path == "/api/health":
            self._send_json({"status": "ok", "service": "usaid-audit-workbench"}, head_only=True)
            return
        self._send_json({"error": "not_found", "path": parsed.path}, status=HTTPStatus.NOT_FOUND, head_only=True)

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep terminal output quiet during interactive use and tests.

    def _parse_int_param(self, qs: dict[str, list[str]], key: str, default: int, lo: int, hi: int) -> int:
        raw = (qs.get(key) or [str(default)])[0]
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid integer parameter '{key}': {raw!r}") from exc
        return max(lo, min(val, hi))

    def _is_true_loopback(self) -> bool:
        """Fail closed for Stage 1C / FEC / POI whenever public mode is active OR any reverse-proxy header is present."""
        if getattr(self.server, "public_mode", False):
            return False
        if os.environ.get("USAID_PUBLIC_MODE", "").strip().lower() in ("1", "true", "yes"):
            return False
        for hdr in _PROXY_HEADERS:
            if self.headers.get(hdr):
                return False
        client_ip = self.client_address[0] if self.client_address else ""
        return client_ip in ("127.0.0.1", "::1")

    def _effective_client_ip(self) -> str:
        peer_ip = (self.client_address[0] if self.client_address else "") or "unknown"
        trust_proxy = os.environ.get("USAID_TRUST_PROXY", "").strip().lower() in ("1", "true", "yes")
        # Only honor forwarded IP headers when explicitly behind a local trusted reverse proxy
        if trust_proxy and peer_ip in ("127.0.0.1", "::1"):
            xff = self.headers.get("CF-Connecting-IP") or self.headers.get("X-Forwarded-For") or ""
            if xff:
                return xff.split(",")[0].strip()[:64] or peer_ip
        return peer_ip

    def _require_loopback(self) -> bool:
        if not self._is_true_loopback():
            self._send_json(
                {"error": "forbidden", "detail": "Stage 1C POI/FEC API is restricted to direct localhost loopback (5 U.S.C. § 13107(c))."},
                status=HTTPStatus.FORBIDDEN,
            )
            return False
        return True

    def _require_same_origin_post(self) -> bool:
        """Block cross-site CSRF POSTs using Fetch Metadata and Origin/Host matching."""
        sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sfs == "cross-site":
            self._send_json({"error": "forbidden", "detail": "Cross-site POST rejected."}, status=HTTPStatus.FORBIDDEN)
            return False
        origin = (self.headers.get("Origin") or "").strip()
        host = (self.headers.get("Host") or "").strip().lower()
        if origin and host:
            parsed_o = urllib.parse.urlparse(origin)
            o_netloc = (parsed_o.netloc or "").lower()
            if o_netloc and o_netloc != host:
                self._send_json({"error": "forbidden", "detail": "Origin mismatch rejected."}, status=HTTPStatus.FORBIDDEN)
                return False
        return True

    def do_GET(self) -> None:
        if len(self.path) > 2048:
            self._send_json({"error": "uri_too_long", "detail": "Request URI exceeds 2048 bytes."}, status=HTTPStatus.REQUEST_URI_TOO_LONG)
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                self._send_html((STATIC_DIR / "index.html").read_text(encoding="utf-8"))
                return
            if path in _STATIC_ICONS:
                fname, ctype = _STATIC_ICONS[path]
                self._send_static_icon(fname, ctype)
                return
            if path == "/api/health":
                self._send_json({"status": "ok", "service": "usaid-audit-workbench"})
                return
            if path == "/api/overview":
                self._send_json(get_macro_overview())
                return
            if path == "/api/search":
                q = self._sanitize_param(qs, "q", "", max_len=100)
                self._send_json({"results": search_entities(q)})
                return
            if path == "/api/glossary":
                self._send_json({"terms": PLAIN_TERMS_GLOSSARY})
                return
            if path == "/api/leads":
                det = self._sanitize_param(qs, "detector", "d02_termination_ledger_mismatch", max_len=80)
                if det == "PEOPLE_CONNECTORS" and not self._require_loopback():
                    return
                lim = self._parse_int_param(qs, "limit", 100, 1, 500)
                official = self._sanitize_param(qs, "official", "0", max_len=8).lower() in ("1", "true", "yes")
                payload = {"detector": det, "leads": get_detector_leads(det, limit=lim)}
                self._send_json(payload if official else translate_payload(payload))
                return
            if path == "/api/org-people":
                if not self._require_loopback():
                    return
                ein = self._sanitize_param(qs, "ein", "", max_len=20)
                lim = self._parse_int_param(qs, "limit", 40, 1, 200)
                self._send_json(get_org_people_cross_section(ein, limit=lim))
                return
            if path == "/api/drilldown":
                kind = self._sanitize_param(qs, "kind", "org", max_len=24).lower()
                tid = self._sanitize_param(qs, "id", "", max_len=96)
                is_loopback = self._is_true_loopback()
                if kind == "person" and not self._require_loopback():
                    return
                official = self._sanitize_param(qs, "official", "0", max_len=8).lower() in ("1", "true", "yes")
                payload = get_investigative_drilldown(kind, tid, include_stage1c=is_loopback)
                self._send_json(payload if official else translate_payload(payload))
                return
            if path == "/api/graph":
                ident = self._sanitize_param(qs, "id", "521943638", max_len=64)
                is_loopback = self._is_true_loopback()
                self._send_json(get_entity_graph(ident, include_stage1c=is_loopback))
                return
            if path == "/api/person-connections":
                name = self._sanitize_param(qs, "name", "", max_len=120)
                ctx_ein = self._sanitize_param(qs, "ein", "", max_len=20)
                is_loopback = self._is_true_loopback()
                self._send_json(
                    get_person_ground_zero_breakout(
                        name,
                        context_ein=ctx_ein or None,
                        include_stage1c=is_loopback,
                    )
                )
                return
            if path == "/api/capture-curve":
                ein = self._sanitize_param(qs, "ein", "521943638", max_len=20)
                self._send_json(get_ngo_capture_curve(ein))
                return
            if path == "/api/dossiers":
                self._send_json(get_dossiers_and_engagements())
                return
            if path == "/api/stories":
                official = self._sanitize_param(qs, "official", "0", max_len=8).lower() in ("1", "true", "yes")
                payload = get_investigative_stories()
                self._send_json(payload if official else translate_payload(payload))
                return
            if path == "/api/live-blind-feed":
                official = self._sanitize_param(qs, "official", "0", max_len=8).lower() in ("1", "true", "yes")
                payload = get_live_blind_feed()
                self._send_json(payload if official else translate_payload(payload))
                return
            if path == "/api/feedback/summary":
                cid = self._sanitize_param(qs, "client_id", "", max_len=64)
                self._send_json(get_feedback_summary(client_id=cid))
                return
            if path == "/api/feedback/comments":
                tid = self._sanitize_param(qs, "target_id", "", max_len=140)
                cid = self._sanitize_param(qs, "client_id", "", max_len=64)
                lim = self._parse_int_param(qs, "limit", 100, 1, 200)
                self._send_json(get_target_feedback(tid, client_id=cid, limit=lim))
                return
            if path == "/api/dossier-detail":
                kind = self._sanitize_param(qs, "kind", "", max_len=24)
                item_id = self._sanitize_param(qs, "id", "", max_len=96)
                detail = get_dossier_detail(kind, item_id)
                if detail is None:
                    self._send_json({"error": "not_found", "kind": kind, "id": item_id}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json(detail)
                return
            if path == "/api/harvester/status":
                if not self._require_loopback():
                    return
                offline = (qs.get("offline") or ["0"])[0].lower() in ("1", "true", "yes")
                self._send_json(get_harvester_status(include_live_billing=not offline))
                return
            if path.startswith("/api/poi/"):
                if not self._require_loopback():
                    return
                if path == "/api/poi/summary":
                    self._send_json(get_poi_summary())
                    return
                if path == "/api/poi/search":
                    q = (qs.get("q") or [""])[0]
                    self._send_json({"results": search_poi_nodes(q)})
                    return
                if path == "/api/poi/paths":
                    pt = (qs.get("type") or [None])[0]
                    lim = self._parse_int_param(qs, "limit", 100, 1, 500)
                    self._send_json({"paths": get_poi_paths(path_type=pt, limit=lim)})
                    return
                if path == "/api/poi/graph":
                    nid = (qs.get("id") or [""])[0]
                    hops = self._parse_int_param(qs, "hops", 2, 1, 2)
                    self._send_json(get_poi_ego_graph(nid, hops=hops))
                    return
                if path == "/api/poi/family-network":
                    nid = (qs.get("id") or [""])[0]
                    max_depth = self._parse_int_param(qs, "max_depth", 5, 1, 7)
                    max_people = self._parse_int_param(qs, "max_people", 60, 2, 120)
                    enrich_sec = (qs.get("enrich_sec") or ["0"])[0].lower() in ("1", "true", "yes")
                    self._send_json(
                        get_poi_family_network(
                            nid,
                            max_depth=max_depth,
                            max_people=max_people,
                            enrich_sec=enrich_sec,
                        )
                    )
                    return
            self._send_json({"error": "not_found", "path": path}, status=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": "bad_request", "detail": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            print(f"[workbench] GET {path} internal error: {exc!r}", file=sys.stderr, flush=True)
            self._send_json({"error": "internal_error", "detail": "An internal server error occurred."}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def _read_json_body(self, *, max_bytes: int = 16384) -> dict[str, Any]:
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            raise PermissionError("Content-Type must be application/json.")
        if (self.headers.get("Transfer-Encoding") or "").strip():
            raise ValueError("Chunked transfer encoding is not supported.")
        raw_len = self.headers.get("Content-Length") or "0"
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length <= 0 or length > max_bytes:
            raise ValueError(f"Request body must be between 1 and {max_bytes} bytes.")
        raw = self.rfile.read(length)
        def _reject_nan(tok: str) -> Any:
            raise ValueError(f"Non-standard JSON token rejected: {tok}")
        try:
            data = json.loads(raw.decode("utf-8"), parse_constant=_reject_nan)
        except Exception as exc:
            raise ValueError("Request body must be valid UTF-8 JSON.") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        for k, v in data.items():
            if not isinstance(k, str) or (v is not None and not isinstance(v, (str, int, float, bool))):
                raise ValueError("Nested objects and arrays are not allowed in feedback payload.")
        return data

    def do_POST(self) -> None:
        if len(self.path) > 2048:
            self._send_json({"error": "uri_too_long", "detail": "Request URI exceeds 2048 bytes."}, status=HTTPStatus.REQUEST_URI_TOO_LONG)
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            if not self._require_same_origin_post():
                return
            limiter = getattr(self.server, "rate_limiter", None)
            client_ip = self._effective_client_ip()
            if path == "/api/feedback/like":
                if limiter is not None:
                    ok, retry_after = limiter.allow("like", client_ip, limit=40, window_sec=60.0)
                    if not ok:
                        self._send_json(
                            {"error": "rate_limited", "detail": "Too many requests. Please try again shortly.", "retry_after_sec": retry_after},
                            status=HTTPStatus.TOO_MANY_REQUESTS,
                        )
                        return
                body = self._read_json_body()
                res = toggle_like(
                    str(body.get("target_id") or ""),
                    client_id=str(body.get("client_id") or ""),
                )
                self._send_json(res)
                return
            if path == "/api/feedback/comment":
                if limiter is not None:
                    ok, retry_after = limiter.allow("comment", client_ip, limit=8, window_sec=60.0)
                    if not ok:
                        self._send_json(
                            {"error": "rate_limited", "detail": "Too many comments submitted. Please wait a minute.", "retry_after_sec": retry_after},
                            status=HTTPStatus.TOO_MANY_REQUESTS,
                        )
                        return
                body = self._read_json_body()
                res = add_comment(
                    str(body.get("target_id") or ""),
                    body=str(body.get("body") or ""),
                    author=str(body.get("author") or ""),
                )
                self._send_json(res, status=HTTPStatus.CREATED)
                return
            self._send_json({"error": "not_found", "path": path}, status=HTTPStatus.NOT_FOUND)
        except PermissionError as exc:
            self._send_json({"error": "unsupported_media_type", "detail": str(exc)}, status=HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        except ValueError as exc:
            self._send_json({"error": "bad_request", "detail": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            print(f"[workbench] POST {path} internal error: {exc!r}", file=sys.stderr, flush=True)
            self._send_json({"error": "internal_error", "detail": "An internal server error occurred."}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(host: str = "127.0.0.1", port: int = 8765, *, public_mode: bool = False) -> ThreadingHTTPServer:
    env_pub = os.environ.get("USAID_PUBLIC_MODE", "").strip().lower() in ("1", "true", "yes")
    return ReusableThreadingHTTPServer((host, port), WorkbenchHandler, public_mode=public_mode or env_pub)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="usaid-workbench", description="Launch 4-Pane USAID Forensic Workbench UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--public",
        action="store_true",
        help="Hard public-release mode: permanently disables Stage 1C / FEC / POI endpoints even on localhost.",
    )
    args = parser.parse_args(argv)
    srv = create_server(host=args.host, port=args.port, public_mode=bool(args.public))
    mode_lbl = " [PUBLIC_MODE: Stage 1C/FEC/POI fenced]" if getattr(srv, "public_mode", False) else ""
    print(f"usaid-audit 4-Pane Forensic Workbench listening at http://{args.host}:{args.port}/{mode_lbl}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
