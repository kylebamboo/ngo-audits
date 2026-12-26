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
            assert r_html.headers.get("x-content-type-options") == "nosniff"
            assert r_html.headers.get("x-frame-options") == "DENY"
            assert r_html.headers.get("referrer-policy") == "no-referrer"
            assert "object-src 'none'" in (r_html.headers.get("content-security-policy") or "")

            r_head_root = client.head(f"{base}/")
            assert r_head_root.status_code == 200
            r_head_health = client.head(f"{base}/api/health")
            assert r_head_health.status_code == 200

            r_health = client.get(f"{base}/api/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"
            assert r_health.headers.get("x-content-type-options") == "nosniff"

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

            r_stories = client.get(f"{base}/api/stories")
            assert r_stories.status_code == 200
            st = r_stories.json()
            assert len(st["featured_stories"]) >= 5
            assert "huggingface.co/datasets/kylebamboo/usaid-full-history" in st["hf_dataset_url"]
            for story in st["featured_stories"]:
                blob = f"{story['headline']} {story['deck']} {story['what_we_found']}"
                assert "sha256:" not in blob.lower()
                assert "xml_xpath" not in blob.lower()
            # Lean stories payload: raw_markdown is fetched lazily via /api/dossier-detail
            for dg in st.get("dossier_digests", []):
                assert "raw_markdown" not in dg

            # Lazy /api/dossier-detail endpoint + path-traversal defense
            if st.get("dossier_digests"):
                first_dg = st["dossier_digests"][0]
                r_det = client.get(
                    f"{base}/api/dossier-detail",
                    params={"kind": first_dg["kind"], "id": first_dg["item_id"]},
                )
                assert r_det.status_code == 200
                assert "markdown" in r_det.json()
            assert client.get(f"{base}/api/dossier-detail", params={"kind": "dossier", "id": "../etc/passwd"}).status_code == 400
            assert client.get(f"{base}/api/dossier-detail", params={"kind": "bad", "id": "abc"}).status_code == 400
            assert client.get(f"{base}/api/dossier-detail", params={"kind": "dossier", "id": "does_not_exist_999"}).status_code == 404

            # Input validation & XSS hardening regressions (C3/M1)
            r_bad_lim = client.get(f"{base}/api/leads", params={"limit": "notanint"})
            assert r_bad_lim.status_code == 400
            r_neg_lim = client.get(f"{base}/api/leads", params={"limit": "-5"})
            assert r_neg_lim.status_code == 200
            assert "innerHTML = `POI:" not in r_html.text
            assert 'onclick="loadPoiGraph(' not in r_html.text

            # Responsive single-column UX, plain-English rounding, & hardening regressions
            assert 'name="viewport"' in r_html.text
            assert not re.search(r"(?<![a-z-])height\s*:\s*100vh", r_html.text)
            assert "grid-template-columns:1fr1fr" not in r_html.text.replace(" ", "")
            assert "overflow-y: auto" in r_html.text
            assert "userZoomingEnabled: wheelZoomEnabled" in r_html.text
            assert "huggingface.co/datasets/kylebamboo/usaid-full-history" in r_html.text
            assert "formatHumanUsd" in r_html.text
            assert "securityLevel: 'strict'" in r_html.text
            assert "async function fetchJson" in r_html.text
            assert 'aria-live="polite"' in r_html.text
    finally:
        srv.shutdown()
        srv.server_close()


def test_plain_english_human_rounding_and_hash_stripping() -> None:
    from workbench.queries import format_human_usd, summarize_dossier_plain_english

    assert format_human_usd(3_120_000_000) == "$3.1 Billion"
    assert format_human_usd(454_996_694.85) == "$455.0 Million"
    assert format_human_usd(191_148) == "$191 Thousand"
    assert format_human_usd(-191_148) == "-$191 Thousand"

    raw_md = (
        "# Verified Forensic Dossier — `12345678-1234-1234-1234-1234567890ab`\n\n"
        "- The charity reported $932,265.00 in revenue and $1,123,413.00 in expenses identically in two years (`sha256:8f4187c8724a`).\n"
        "- `[XML_XPATH]` `ReturnData/IRS990/TotalRevenueCurrentYear` (`sha256:deadbeef`): raw xml\n"
    )
    brief = summarize_dossier_plain_english(raw_md)
    assert "sha256:" not in brief["summary"].lower()
    assert "xml_xpath" not in brief["summary"].lower()
    assert "$932 Thousand" in brief["summary"]
    assert "$1.1 Million" in brief["summary"]

