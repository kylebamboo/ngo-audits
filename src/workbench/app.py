"""Zero-dependency HTTP server for the 4-Pane USAID Forensic Workbench (`usaid-workbench`)."""

from __future__ import annotations

import argparse
import json
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from workbench.queries import (
    get_detector_leads,
    get_dossiers_and_engagements,
    get_entity_graph,
    get_macro_overview,
    get_ngo_capture_curve,
    search_entities,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class WorkbenchHandler(BaseHTTPRequestHandler):
    """Serve the 4-pane single-page app and read-only DuckDB forensic API."""

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        raw = (json.dumps(payload, default=str) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html: str) -> None:
        raw = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep terminal output quiet during interactive use and tests.

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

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
        if path == "/api/leads":
            det = (qs.get("detector") or ["d02_termination_ledger_mismatch"])[0]
            lim = int((qs.get("limit") or ["100"])[0])
            self._send_json({"detector": det, "leads": get_detector_leads(det, limit=min(lim, 500))})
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
        self._send_json({"error": "not_found", "path": path}, status=HTTPStatus.NOT_FOUND)


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), WorkbenchHandler)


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
