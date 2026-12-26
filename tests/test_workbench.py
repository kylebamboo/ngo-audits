"""End-to-end smoke tests for the 4-Pane Forensic Workbench HTTP API and DuckDB query layer."""

from __future__ import annotations

import re
import threading

import httpx

from workbench.app import create_server


def test_workbench_http_endpoints_and_4_pane_html() -> None:
    srv = create_server("127.0.0.1", 0)
    host, port = srv.server_address
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://{host}:{port}"
    try:
        with httpx.Client(timeout=20.0) as client:
            r_html = client.get(f"{base}/")
            assert r_html.status_code == 200
            assert "cytoscape" in r_html.text.lower()
            assert "plotly" in r_html.text.lower()
            assert "mermaid" in r_html.text.lower()

            r_health = client.get(f"{base}/api/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"

            r_ov = client.get(f"{base}/api/overview")
            assert r_ov.status_code == 200
            ov = r_ov.json()
            assert "totals" in ov and "reconciliation_by_year" in ov

            r_search = client.get(f"{base}/api/search", params={"q": "521943638"})
            assert r_search.status_code == 200
            assert "results" in r_search.json()

            r_leads = client.get(
                f"{base}/api/leads",
                params={"detector": "d02_termination_ledger_mismatch", "limit": 5},
            )
            assert r_leads.status_code == 200
            assert "leads" in r_leads.json()

            r_graph = client.get(f"{base}/api/graph", params={"id": "521943638"})
            assert r_graph.status_code == 200
            assert "elements" in r_graph.json()

            r_curve = client.get(f"{base}/api/capture-curve", params={"ein": "521943638"})
            assert r_curve.status_code == 200
            assert "series" in r_curve.json()

            r_dos = client.get(f"{base}/api/dossiers")
            assert r_dos.status_code == 200
            assert "dossiers" in r_dos.json() and "engagements" in r_dos.json()

            # Input validation & XSS hardening regressions (C3/M1)
            r_bad_lim = client.get(f"{base}/api/leads", params={"limit": "notanint"})
            assert r_bad_lim.status_code == 400
            r_neg_lim = client.get(f"{base}/api/leads", params={"limit": "-5"})
            assert r_neg_lim.status_code == 200
            assert "innerHTML = `POI:" not in r_html.text
            assert 'onclick="loadPoiGraph(' not in r_html.text

            # Responsive single-column UX & natural vertical scroll regressions
            assert 'name="viewport"' in r_html.text
            assert not re.search(r"(?<![a-z-])height\s*:\s*100vh", r_html.text)
            assert "grid-template-columns:1fr1fr" not in r_html.text.replace(" ", "")
            assert "overflow-y: auto" in r_html.text
            assert "userZoomingEnabled: wheelZoomEnabled" in r_html.text
    finally:
        srv.shutdown()
        srv.server_close()
