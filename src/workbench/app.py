"""Zero-dependency HTTP server for the 4-Pane USAID Forensic Workbench (`usaid-workbench`)."""

from __future__ import annotations

import argparse
import json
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
    get_poi_ego_graph,
    get_poi_family_network,
    get_poi_paths,
    get_poi_summary,
    search_entities,
    search_poi_nodes,
)
from workbench.translator import PLAIN_TERMS_GLOSSARY, translate_payload

STATIC_DIR = Path(__file__).resolve().parent / "static"

_HTML_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://unpkg.com https://cdn.plot.ly https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self'; "
    "font-src 'self' data:; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with SO_REUSEADDR enabled for clean restarts."""

    allow_reuse_address = True


class WorkbenchHandler(BaseHTTPRequestHandler):
    """Serve the single-column investigative workbench app and read-only DuckDB forensic API."""

    def _send_security_headers(self, *, is_html: bool = False) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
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

    def do_HEAD(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_html((STATIC_DIR / "index.html").read_text(encoding="utf-8"), head_only=True)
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

    def _require_loopback(self) -> bool:
        client_ip = self.client_address[0] if self.client_address else ""
        if client_ip not in ("127.0.0.1", "::1"):
            self._send_json(
                {"error": "forbidden", "detail": "Stage 1C POI API is restricted to localhost loopback (5 U.S.C. § 13107(c))."},
                status=HTTPStatus.FORBIDDEN,
            )
            return False
        return True

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                self._send_html((STATIC_DIR / "index.html").read_text(encoding="utf-8"))
                return
            if path == "/api/health":
                self._send_json({"status": "ok", "service": "usaid-audit-workbench"})
                return
            if path == "/api/overview":
                self._send_json(get_macro_overview())
                return
            if path == "/api/search":
                q = (qs.get("q") or [""])[0]
                self._send_json({"results": search_entities(q)})
                return
            if path == "/api/glossary":
                self._send_json({"terms": PLAIN_TERMS_GLOSSARY})
                return
            if path == "/api/leads":
                det = (qs.get("detector") or ["d02_termination_ledger_mismatch"])[0]
                if det == "PEOPLE_CONNECTORS" and not self._require_loopback():
                    return
                lim = self._parse_int_param(qs, "limit", 100, 1, 500)
                official = (qs.get("official") or ["0"])[0].lower() in ("1", "true", "yes")
                payload = {"detector": det, "leads": get_detector_leads(det, limit=lim)}
                self._send_json(payload if official else translate_payload(payload))
                return
            if path == "/api/org-people":
                if not self._require_loopback():
                    return
                ein = (qs.get("ein") or [""])[0]
                lim = self._parse_int_param(qs, "limit", 40, 1, 200)
                self._send_json(get_org_people_cross_section(ein, limit=lim))
                return
            if path == "/api/drilldown":
                kind = (qs.get("kind") or ["org"])[0].strip().lower()
                tid = (qs.get("id") or [""])[0]
                is_loopback = (self.client_address[0] if self.client_address else "") in ("127.0.0.1", "::1")
                if kind == "person" and not self._require_loopback():
                    return
                official = (qs.get("official") or ["0"])[0].lower() in ("1", "true", "yes")
                payload = get_investigative_drilldown(kind, tid, include_stage1c=is_loopback)
                self._send_json(payload if official else translate_payload(payload))
                return
            if path == "/api/graph":
                ident = (qs.get("id") or ["521943638"])[0]
                self._send_json(get_entity_graph(ident))
                return
            if path == "/api/capture-curve":
                ein = (qs.get("ein") or ["521943638"])[0]
                self._send_json(get_ngo_capture_curve(ein))
                return
            if path == "/api/dossiers":
                self._send_json(get_dossiers_and_engagements())
                return
            if path == "/api/stories":
                official = (qs.get("official") or ["0"])[0].lower() in ("1", "true", "yes")
                payload = get_investigative_stories()
                self._send_json(payload if official else translate_payload(payload))
                return
            if path == "/api/live-blind-feed":
                official = (qs.get("official") or ["0"])[0].lower() in ("1", "true", "yes")
                payload = get_live_blind_feed()
                self._send_json(payload if official else translate_payload(payload))
                return
            if path == "/api/feedback/summary":
                cid = (qs.get("client_id") or [""])[0]
                self._send_json(get_feedback_summary(client_id=cid))
                return
            if path == "/api/feedback/comments":
                tid = (qs.get("target_id") or [""])[0]
                cid = (qs.get("client_id") or [""])[0]
                lim = self._parse_int_param(qs, "limit", 100, 1, 200)
                self._send_json(get_target_feedback(tid, client_id=cid, limit=lim))
                return
            if path == "/api/dossier-detail":
                kind = (qs.get("kind") or [""])[0]
                item_id = (qs.get("id") or [""])[0]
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
            self._send_json({"error": "internal_error", "detail": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def _read_json_body(self, *, max_bytes: int = 16384) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length") or "0"
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length <= 0 or length > max_bytes:
            raise ValueError(f"Request body must be between 1 and {max_bytes} bytes.")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError("Request body must be valid JSON.") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/feedback/like":
                body = self._read_json_body()
                res = toggle_like(
                    str(body.get("target_id") or ""),
                    client_id=str(body.get("client_id") or ""),
                )
                self._send_json(res)
                return
            if path == "/api/feedback/comment":
                body = self._read_json_body()
                res = add_comment(
                    str(body.get("target_id") or ""),
                    body=str(body.get("body") or ""),
                    author=str(body.get("author") or ""),
                )
                self._send_json(res, status=HTTPStatus.CREATED)
                return
            self._send_json({"error": "not_found", "path": path}, status=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": "bad_request", "detail": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": "internal_error", "detail": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ReusableThreadingHTTPServer((host, port), WorkbenchHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="usaid-workbench", description="Launch 4-Pane USAID Forensic Workbench UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    srv = create_server(host=args.host, port=args.port)
    print(f"usaid-audit 4-Pane Forensic Workbench listening at http://{args.host}:{args.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
