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
            assert "cytoscape" not in r_html.text.lower()
            assert "connections-breakout" in r_html.text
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

            r_top = client.get(f"{base}/api/leads", params={"detector": "TOP_RECIPIENTS", "limit": 5})
            assert r_top.status_code == 200
            top_rows = r_top.json()["leads"]
            assert len(top_rows) >= 3
            assert all(row.get("display_name") and "funded" in row.get("tldr", "").lower() for row in top_rows)

            r_unm = client.get(f"{base}/api/leads", params={"detector": "UNMASKED_REDACTED", "limit": 10})
            assert r_unm.status_code == 200
            unm_rows = r_unm.json()["leads"]
            assert len(unm_rows) >= 5
            for row in unm_rows:
                nm = row.get("display_name", "")
                assert nm and not re.fullmatch(r"[0-9-]+", nm)
                assert "MISCELLANEOUS" not in nm.upper()
                assert "UNDISCLOSED" not in nm.upper()
                assert "unmasked via" in row.get("tldr", "").lower()

            r_ppl = client.get(f"{base}/api/org-people", params={"ein": "530242962", "limit": 10})
            assert r_ppl.status_code == 200
            ppl_body = r_ppl.json()
            assert ppl_body["ein"] == "530242962"
            assert ppl_body["people_count"] >= 5

            r_conn = client.get(f"{base}/api/leads", params={"detector": "PEOPLE_CONNECTORS", "limit": 5})
            assert r_conn.status_code == 200
            conn_rows = r_conn.json()["leads"]
            assert len(conn_rows) >= 3
            assert all(r.get("display_name") and r.get("tldr") for r in conn_rows)

            r_leads = client.get(
                f"{base}/api/leads",
                params={"detector": "d02_termination_ledger_mismatch", "limit": 5},
            )
            assert r_leads.status_code == 200
            leads_data = r_leads.json()["leads"]
            assert len(leads_data) >= 1
            first_lead = leads_data[0]
            assert first_lead.get("display_name")
            assert not first_lead["display_name"].startswith("ASST_NON_")
            assert first_lead.get("short_tag")
            assert len(first_lead.get("tldr", "")) >= 20
            assert any(w in first_lead["tldr"].lower() for w in ("funded", "paid out"))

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
                blob = f"{story['headline']} {story['deck']} {story['what_we_found']} {story['why_it_matters']} {story['open_question']}"
                assert "sha256:" not in blob.lower()
                assert "xml_xpath" not in blob.lower()
                for cliché in ("plain english", "plain-english", "plain reading", "textbook", "effortless", "dramatically", " — "):
                    assert cliché not in blob.lower(), f"AI phrasing tell {cliché!r} found in story {story['id']}"
            # Visible HTML copy free of AI meta-phrasing tells
            html_lower = r_html.text.lower()
            for cliché in ("in plain english", "plain-english", "for plain reading", "why it matters:", "deep-dive audit", "stays effortless", " — "):
                assert cliché not in html_lower, f"AI phrasing tell {cliché!r} found in index.html"
            # Lean stories payload: raw_markdown is fetched lazily via /api/dossier-detail
            for dg in st.get("dossier_digests", []):
                assert "raw_markdown" not in dg
                assert dg.get("select_label")
                assert dg["title"] != "Verified Forensic Dossier"
                assert "Detector:**" not in dg["plain_summary"]
                assert "**" not in dg["plain_summary"]
                assert "OID-" not in dg["plain_summary"]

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
            assert "loadPersonBreakout(" in r_html.text
            assert "huggingface.co/datasets/kylebamboo/usaid-full-history" in r_html.text
            assert "formatHumanUsd" in r_html.text
            assert "securityLevel: 'strict'" in r_html.text
            assert "async function fetchJson" in r_html.text
            assert 'aria-live="polite"' in r_html.text

            # WCAG 2.2 Level AA compliance regressions
            assert 'class="skip-link"' in r_html.text  # SC 2.4.1 Bypass Blocks
            assert '<main id="main-content" class="page" tabindex="-1">' in r_html.text  # SC 2.4.1
            assert "scroll-padding-top:" in r_html.text  # SC 2.4.11 Focus Not Obscured
            assert "scroll-margin-top:" in r_html.text  # SC 2.4.11
            assert ":focus-visible" in r_html.text  # SC 2.4.7 Focus Visible
            assert 'id="conn-trail"' in r_html.text  # Keyboard-accessible Ground Zero drilldown trail (no dragging needed)
            assert "--control-border:" in r_html.text  # SC 1.4.11 Non-text Contrast
            assert 'id="chart-sr-summary"' in r_html.text  # SC 1.1.1 Non-text Content
            assert 'id="graph-sr-summary"' in r_html.text  # SC 1.1.1
            assert '<caption class="sr-only">' in r_html.text  # SC 1.3.1 Info & Relationships
            assert '<th scope="col">' in r_html.text  # SC 1.3.1
            assert "prefers-reduced-motion: reduce" in r_html.text  # SC 2.3.3
            assert "tr.setAttribute('role', 'button')" not in r_html.text  # Real <button> inside cells
            assert "buildActionCell(" in r_html.text
            assert 'for="det-select"' in r_html.text  # SC 3.3.2 Labels or Instructions
            assert 'for="doc-select"' in r_html.text
            assert ".scrollIntoView({ behavior: 'smooth' })" not in r_html.text  # Always via scrollToSection()

            # Top-Down Ground Zero Connections Breakout & Mermaid polish regressions
            assert 'id="connections-breakout"' in r_html.text
            assert 'id="btn-view-breakout"' in r_html.text
            assert 'id="btn-view-list"' in r_html.text  # Accessible Breakout/Table view toggle
            assert "renderPersonBreakout(" in r_html.text
            assert "renderOrgBreakout(" in r_html.text
            assert ".toolbar > input" in r_html.text  # Prevents checkbox stretching inside .checkbox-pill
            assert "mermaidRenderSeq" in r_html.text  # Async Mermaid race guard
            # Readable Mermaid labels (no raw internal Slack/model handles)
            if st.get("dossier_digests"):
                for dg in st["dossier_digests"]:
                    if dg["kind"] == "dossier":
                        r_m = client.get(f"{base}/api/dossier-detail", params={"kind": "dossier", "id": dg["item_id"]})
                        assert r_m.status_code == 200
                        mmd = r_m.json().get("mermaid", "")
                        assert "Blind Review Panel A" in mmd
                        assert "#ngo-usaid-codex" not in mmd
                        break
    finally:
        srv.shutdown()
        srv.server_close()


def _wcag_contrast_ratio(hex_a: str, hex_b: str) -> float:
    def _rel_lum(h: str) -> float:
        h = h.lstrip("#")
        rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    l1, l2 = _rel_lum(hex_a), _rel_lum(hex_b)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def test_wcag22_aa_color_contrast_tokens() -> None:
    """Verify Light and Dark CSS variables satisfy WCAG 2.2 AA (4.5:1 text, 3.0:1 UI borders)."""
    from pathlib import Path

    html = Path("src/workbench/static/index.html").read_text(encoding="utf-8")
    root_block = re.search(r":root\s*\{([^}]+)\}", html)
    dark_block = re.search(r"body\.dark\s*\{([^}]+)\}", html)
    assert root_block and dark_block

    def _parse_vars(block: str) -> dict[str, str]:
        return {m.group(1): m.group(2) for m in re.finditer(r"--([\w-]+)\s*:\s*(#[0-9a-fA-F]{6})", block)}

    light = _parse_vars(root_block.group(1))
    dark = _parse_vars(dark_block.group(1))

    for mode_name, v in (("light", light), ("dark", dark)):
        # Normal text >= 4.5:1 (SC 1.4.3)
        text_pairs = [
            ("ink", "paper"),
            ("ink", "bg"),
            ("ink-soft", "paper"),
            ("muted", "paper"),
            ("muted", "bg"),
            ("navy", "paper"),
            ("navy", "navy-soft"),
            ("primary-ink", "primary-bg"),
            ("crimson", "paper"),
            ("crimson", "crimson-soft"),
            ("forest", "paper"),
            ("forest", "forest-soft"),
            ("amber", "paper"),
            ("amber", "amber-soft"),
        ]
        for fg, bg in text_pairs:
            ratio = _wcag_contrast_ratio(v[fg], v[bg])
            assert ratio >= 4.5, f"{mode_name} {fg} on {bg} contrast {ratio:.2f}:1 < 4.5:1"

        # UI component borders & focus rings >= 3.0:1 (SC 1.4.11)
        ui_pairs = [
            ("control-border", "paper"),
            ("control-border", "bg"),
            ("focus-ring", "paper"),
            ("focus-ring", "bg"),
        ]
        for fg, bg in ui_pairs:
            ratio = _wcag_contrast_ratio(v[fg], v[bg])
            assert ratio >= 3.0, f"{mode_name} {fg} on {bg} UI contrast {ratio:.2f}:1 < 3.0:1"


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


def test_fec_donor_name_parsing_and_highlight_formatting() -> None:
    from ingest.fec_people_contributions import _classify_committee, parse_fec_donor_name
    from workbench.queries import _format_fec_highlight

    fl, mi, last = parse_fec_donor_name("O'CONNOR, DR. ROBERT M. JR.")
    assert fl == "ROBERT OCONNOR"
    assert mi == "M"
    assert last == "OCONNOR"

    assert _classify_committee("C00401224", "W", "U", "ACTBLUE") == "CONDUIT"
    assert _classify_committee("C00694323", "W", "U", "WINRED") == "CONDUIT"
    assert _classify_committee("C00712345", "O", "U", "FUTURE FORWARD USA PAC") == "SUPER_PAC"
    assert _classify_committee("C00712346", "Q", "D", "LEADERSHIP FUND") == "LEADERSHIP_PAC"
    assert _classify_committee("C00712347", "H", "P", "FRIENDS OF JANE") == "CANDIDATE"

    hl = _format_fec_highlight(
        total_usd=48_500.0,
        dem_usd=44_000.0,
        rep_usd=4_500.0,
        party_lean="DEM",
        super_pac_usd=15_000.0,
        super_pac_count=2,
        pac_usd=8_000.0,
        pac_count=3,
        min_cycle=2008,
        max_cycle=2024,
        super_pac_names="FUTURE FORWARD USA PAC ($10000) | PRIORITIES USA ($5000)",
        top_recipients="FUTURE FORWARD USA PAC [Super PAC]; BIDEN FOR PRESIDENT",
    )
    assert hl is not None
    assert "$49 Thousand" in hl["headline"] or "$48 Thousand" in hl["headline"]
    assert "91% Dem" in hl["headline"]
    assert "2008–2024" in hl["headline"]
    assert "Super PACs:" in hl["pac_line"]
    assert "PACs:" in hl["pac_line"]

    # Non-party PAC dilution guard: $10,000 non-party PAC + $500 Dem must NOT render as 100% Dem!
    hl_np = _format_fec_highlight(
        total_usd=10_500.0,
        dem_usd=500.0,
        rep_usd=0.0,
        party_lean="NONPARTY_PAC",
        super_pac_usd=0.0,
        super_pac_count=0,
        pac_usd=10_000.0,
        pac_count=2,
        min_cycle=2020,
        max_cycle=2024,
        super_pac_names="",
        top_recipients="INDUSTRY TRADE PAC [PAC]",
    )
    assert hl_np is not None
    assert "95% Non-Party PAC" in hl_np["headline"]
    assert "100% Dem" not in hl_np["headline"]


def test_world_bank_buckets_and_regime_zones_live() -> None:
    from workbench.queries import (
        get_crisis_zone_aid,
        get_investigative_stories,
        get_world_bank_buckets,
    )

    wb = get_world_bank_buckets()
    assert len(wb) >= 6
    by_id = {r["award_identifier"]: r for r in wb}
    assert "ASST_NON_7200EE22IO00002_072" in by_id
    peace = by_id["ASST_NON_7200EE22IO00002_072"]
    assert peace["nominal_obligated_usd"] > 25e9
    assert peace["actual_outlays_usd"] > 25e9
    assert "USAID (072)" in peace["short_tag"]
    # Green Climate Fund must be explicitly tagged State Dept. (019), not USAID (072)
    gcf = by_id["ASST_NON_SAQMIP23GR0027_019"]
    assert "State Dept. (019)" in gcf["short_tag"]
    # ARTF must clarify $0.00 post-Aug 2021
    artf = by_id["ASST_NON_AID306IO1200001_072"]
    assert "FY2002-2019" in artf["tldr"] and "$0.00" in artf["tldr"]

    rz = get_crisis_zone_aid()
    tags = {r["status_flag"] for r in rz}
    assert {"SEC_7008_COUP_JUNTA", "SANCTIONED_OR_UNRECOGNIZED_TERRITORY", "CIVIL_SOCIETY_IN_AUTOCRACIES"} <= tags
    # Syria must split Assad era vs post-Assad transition
    syr_rows = [r for r in rz if r["evidence"]["country_iso3"] == "SYR"]
    assert len(syr_rows) == 2
    for r in rz:
        assert "nominal_obligated_usd" in r and "actual_outlays_usd" in r

    # Verify new investigative stories exist & contain zero AI-tells
    st = get_investigative_stories()
    stories = st.get("featured_stories") or st.get("stories") or []
    ids = {s["id"] for s in stories}
    assert "story-world-bank-buckets" in ids
    assert "story-sec7008-crisis-zones" in ids
    for s in stories:
        blob = " ".join(str(s.get(k, "")) for k in ("headline", "deck", "what_we_found", "why_it_matters", "open_question")).lower()
        assert "in plain english" not in blob
        assert " — " not in blob
        assert isinstance(s.get("timeline"), list) and len(s["timeline"]) >= 3, f"Missing timeline on {s['id']}"
        assert "?" in str(s.get("open_question", "")), f"Open question should pose a sharp question on {s['id']}"


def test_investigative_drilldown_lenses_and_journalism_style() -> None:
    """Confirm every drilldown lens returns verified investigative-journalism prose with zero raw jargon/AI tells."""
    from workbench.drilldown import get_investigative_drilldown

    cases = [
        ("org", "042679824", True),
        ("org", "LJ47VMQX7KM4", True),
        ("wb_bucket", "UKRAINE_PEACE", False),
        ("wb_bucket", "AFG_ARTF_UNMASKED", False),
        ("year", "2023", False),
        ("zone", "AFG:2021-2026", False),
        ("person", "JOEL LAMSTEIN", True),
        ("kpi", "total_aid", False),
        ("kpi", "unmasked", False),
    ]
    for kind, tid, s1c in cases:
        d = get_investigative_drilldown(kind, tid, include_stage1c=s1c)
        assert d.get("headline") and len(d["headline"]) >= 18, f"Weak headline on {kind}:{tid}"
        assert d.get("lede") and len(d["lede"]) >= 40, f"Weak lede on {kind}:{tid}"
        assert len(d.get("metrics") or []) >= 3, f"Missing metrics strip on {kind}:{tid}"
        assert len(d.get("sections") or []) >= 1, f"Missing breakdown sections on {kind}:{tid}"
        assert len(d.get("journalist_notes") or []) >= 1, f"Missing journalist notes on {kind}:{tid}"

        # Confirm investigative-journalism voice: zero AI tells, zero raw hashes or XPaths
        text_blob = " ".join(
            [
                str(d.get("kicker", "")),
                str(d.get("headline", "")),
                str(d.get("lede", "")),
                *(str(n.get("heading", "")) + " " + str(n.get("body", "")) for n in (d.get("journalist_notes") or [])),
            ]
        ).lower()
        assert "in plain english" not in text_blob
        assert "textbook" not in text_blob
        assert "effortless" not in text_blob
        assert "sha256:" not in text_blob
        assert "xml_xpath" not in text_blob
        assert " — " not in text_blob

    # Loopback guard: person drilldown MUST fail closed when include_stage1c=False
    blocked = get_investigative_drilldown("person", "JOEL LAMSTEIN", include_stage1c=False)
    assert blocked.get("error") == "forbidden"


def test_federal_translation_layer_eliminates_raw_codes_while_preserving_ids() -> None:
    """Ensure reader-facing API payloads translate agency/accounting codes while keeping exact IDs & URLs intact."""
    from workbench.drilldown import get_investigative_drilldown
    from workbench.queries import get_investigative_stories
    from workbench.translator import translate_federal_text, translate_payload

    assert (
        translate_federal_text("USAspending summarizes U.S. foreign assistance (USAID 072 + State 019) via File C outlays.")
        == "💵 Official Federal Spending Ledger (USAspending.gov) summarizes U.S. foreign assistance (USAID and the U.S. State Department) via cash actually paid out."
    )
    assert "not a single new dollar added after" in translate_federal_text("($0 obligated after)")
    assert "canceled from the unspent tab" in translate_federal_text("Only $300K was de-obligated.")
    assert "clawed back" not in translate_federal_text("Only $300K was de-obligated.")
    assert "original-year dollars" in translate_federal_text("$27.5B nominal paid out")
    assert "maximum spending cap (credit limit" in translate_federal_text("award ceiling")
    assert "unused credit-limit headroom" in translate_federal_text("unfunded ceiling")
    assert translate_federal_text("501(c)(3) charity") == "Tax-exempt charity (501(c)(3))"
    assert translate_federal_text("a 501(c)(3) charity") == "a tax-exempt charity (501(c)(3))"
    # Strict case-sensitivity on PEACE: 'Peace Corps' must NEVER become Ukraine payroll!
    assert translate_federal_text("Peace Corps volunteers support peace talks.") == "Peace Corps volunteers support peace talks."
    # No green checkmark on audits (use 📋 / 🧮 instead); USAID OIG -> Internal Watchdog
    assert "📋 Federal Grant Audit (Single Audit)" in translate_federal_text("Single Audit flagged $8.9M")
    assert "✅" not in translate_federal_text("Single Audit flagged $8.9M by Independent CPA auditors")
    assert "🚨 USAID Internal Watchdog (USAID OIG)" in translate_federal_text("USAID OIG reviewed records")
    # No trailing-noun stutter on FOIA request / IRS Form 990 filing + emoji-aware a/an agreement
    assert translate_federal_text("without a single FOIA request") == "without a single 📂 Public-Records Request (FOIA)"
    assert translate_federal_text("filed an IRS Form 990 return") == "filed a 🧾 Nonprofit Tax Filing (IRS 990)"
    # Possessive smoothing + new drilldown cast members (IBRD, Gavi, ESOP, FEC, Super PAC)
    assert "Congressional Watchdog's (GAO)" in translate_federal_text("GAO's 2024 report")
    assert "🏦 World Bank (IBRD)" in translate_federal_text("IBRD account")
    assert "💉 Global Vaccine Alliance (Gavi)" in translate_federal_text("Gavi grant")
    assert "👷 Employee Retirement Stock Plan (ESOP)" in translate_federal_text("ESOP valuation")
    assert "🗳️ Federal Campaign Records (FEC)" in translate_federal_text("FEC filings")
    assert "📣 Unlimited-Donations Political Group (Super PAC)" in translate_federal_text("Super PAC spending")
    # First-mention-per-card scoping: second GAO mention in same card stays crisp bare 'GAO'
    card = translate_payload({"headline": "GAO audited USAID", "lede": "GAO later released a second note."})
    assert card["headline"].count("🔍") == 1
    assert "🔍" not in card["lede"] and "GAO" in card["lede"]

    gao_sample = translate_federal_text(
        "GAO flags USAID verification gaps on PEACE reimbursements; SIGAR warns ~$57.6M in residual Afghan funds may have been reachable by the Taliban."
    )
    assert "🔍 Congress's Watchdog (GAO)" in gao_sample
    assert "\U0001F6E1\uFE0F Afghanistan Aid Watchdog (SIGAR)" in gao_sample
    assert "🇺🇦 Ukraine Gov Payroll & Pension Fund (PEACE)" in gao_sample
    assert "leftover Afghan funds" in gao_sample
    # Idempotency check: translating twice must NEVER double-wrap icons
    assert translate_federal_text(gao_sample) == gao_sample
    assert "U.S. anti-coup aid law" in translate_federal_text("Section 7008 bars direct assistance.")
    assert translate_federal_text("Schedule L related-party disclosures") == "Insider & family business deals list (Schedule L)"
    assert translate_federal_text("via Schedule L related-party disclosures") == "via insider & family business deals list (Schedule L)"

    # Translated stories must contain zero raw agency codes or accounting jargon
    st = translate_payload(get_investigative_stories())
    for s in st["featured_stories"]:
        blob = " ".join(
            [
                str(s.get("headline", "")),
                str(s.get("deck", "")),
                str(s.get("what_we_found", "")),
                str(s.get("why_it_matters", "")),
                str(s.get("open_question", "")),
                str(s.get("verdict_badge", "")),
                *(str(b.get("event", "")) for b in (s.get("timeline") or [])),
            ]
        )
        for raw_jargon in (
            "(072)",
            "USAID 072",
            "(019)",
            "State 019",
            "File C",
            "P.L. 117-128",
            "IRC Section 409(o)",
            "State 19.510",
            "obligated",
            "de-obligation",
            "tranches",
            "on-budget",
            "off-budget",
            "closeout mod",
            "disbursed",
            "nominal",
            "csv",
            "comma-shift",
            " ukr ",
            "obligates",
            "outlays",
            "notwithstanding",
            "fy20",
        ):
            assert raw_jargon.lower() not in blob.lower(), f"Untranslated jargon {raw_jargon!r} in story {s['id']}"
    # Grandmother-friendly spreadsheet glitch translation regression
    csv_out = translate_federal_text("while a CSV comma-shift blanks out UKR on $25B+.")
    assert "csv" not in csv_out.lower() and "comma-shift" not in csv_out.lower() and "UKR" not in csv_out
    assert "spreadsheet" in csv_out.lower() and "Ukraine" in csv_out

    # Farmer & Grandmother Readability Gate: block 'number-soup' walls of 3+ dollar figures
    # or dual-currency stutters in any front-page story narrative!
    from workbench.translator import audit_prose_readability

    for s in st["featured_stories"]:
        for field in ("deck", "what_we_found", "why_it_matters", "open_question"):
            issues = audit_prose_readability(str(s.get(field) or ""))
            assert not issues, f"Readability gate failed on {s['id']}.{field}: {issues}"

    # Verify the readability detector catches synthetic number-soup sentences!
    soup_issues = audit_prose_readability(
        "Another $10.2 Billion original-year dollars ($14.4 Billion in today's dollars) sat in one account, "
        "$1.5 Billion went to climate, and $3.8 Billion ($5.4 Billion in today's dollars) went to rebuilding."
    )
    assert any("NUMBER_SOUP" in x for x in soup_issues)
    assert any("DUAL_CURRENCY_STUTTER" in x for x in soup_issues)

    # Drilldown keeps exact USAspending award_id & URL intact while translating headline/metrics
    wb = translate_payload(get_investigative_drilldown("wb_bucket", "UKRAINE_PEACE"))
    assert "(072)" not in wb["kicker"]
    assert wb["sections"][1]["items"][0]["award_id"] == "ASST_NON_7200EE22IO00002_072"
    assert "usaspending.gov/award/ASST_NON_7200EE22IO00002_072" in wb["sections"][1]["items"][0]["usaspending_url"]


def test_cast_first_mention_only_across_bare_and_possessive_orders() -> None:
    from workbench.translator import translate_plain_english

    poss_first = translate_plain_english(
        "GAO's 2024 audit found PEACE trust fund gaps; GAO later briefed Congress on PEACE."
    )
    assert poss_first == (
        "The 🔍 Congressional Watchdog's (GAO) 2024 audit found "
        "🇺🇦 Ukraine Gov Payroll & Pension Fund (PEACE) gaps; "
        "GAO later briefed Congress on PEACE."
    )

    bare_first = translate_plain_english(
        "GAO briefed Congress in May, and GAO's October report confirmed it."
    )
    assert bare_first == (
        "🔍 Congress's Watchdog (GAO) briefed Congress in May, "
        "and GAO's October report confirmed it."
    )


def test_possessive_determiner_and_trailing_noun_dedup() -> None:
    from workbench.translator import translate_plain_english

    out = translate_plain_english(
        "In the GAO's report and on DOGE's receipt wall, they cited an IRS Form 990 return, "
        "a FOIA request, an HHS grant, and a Super PAC."
    )
    assert "the the" not in out.lower()
    assert "Request (FOIA) request" not in out
    assert "Filing (IRS 990) return" not in out
    assert "a 🧾 Nonprofit Tax Filing (IRS 990)" in out
    assert "a 🏥 U.S. Health Dept. (HHS) grant" in out
    assert "an 📣 Unlimited-Donations Political Group (Super PAC)" in out


def test_case_guards_variation_selectors_and_no_green_checkmark() -> None:
    from workbench.translator import translate_plain_english

    out = translate_plain_english(
        "Peace Corps volunteers joined peace talks while USAID OIG and SIGAR reviewed "
        "Single Audit reports, IDA disaster aid, and IBRD/IDA transfers. OIG followed up."
    )
    assert "Peace Corps" in out and "peace talks" in out
    assert "🇺🇦" not in out
    assert "IDA disaster aid" in out  # bare USAID IDA account is never mislabeled World Bank
    assert "🏦 World Bank (IBRD / IDA)" in out
    assert "🚨 USAID Internal Watchdog (USAID OIG)" in out
    assert out.endswith("OIG followed up.")  # generic OIG suppressed after USAID OIG
    assert "✅" not in out and "📋 Federal Grant Audit (Single Audit)" in out
    assert "🛡\ufe0f" in out


def test_deobligation_nominal_esop_and_strict_idempotency() -> None:
    from workbench.translator import translate_plain_english

    raw = (
        "The firm's ESOP bought appraised ESOP stock, filed Form 990 (Schedule L and Part VII-B), "
        "and Mod P0011 de-obligated $300K in nominal USD across Senate LDA filings and FEC records."
    )
    once = translate_plain_english(raw)
    twice = translate_plain_english(once)
    assert once == twice
    assert "👷 Employee Retirement Stock Plan (ESOP) bought employee retirement stock" in once
    assert "(insider & family business deals list (Schedule L) and top outside contractors list (Part VII-B))" in once
    assert "canceled from the unspent tab" in once and "clawed back" not in once
    assert "original-year dollars (not adjusted for inflation)" in once


def test_html_tooltips_xss_safe_and_reversible() -> None:
    from workbench.translator import translate_plain_english

    html_out = translate_plain_english(
        "GAO checked $300K de-obligated <script>alert(1)</script>.",
        html_tooltips=True,
    )
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    assert 'data-official="GAO"' in html_out
    assert 'data-official="de-obligated"' in html_out


def test_website_etl_live_blind_feed_and_local_fenced_exclusion() -> None:
    """Verify website ETL syncs public blind dossiers, excludes local_fenced SoS files, and powers /api/live-blind-feed."""
    from workbench.queries import get_detector_leads, get_dossier_detail
    from workbench.website_etl import run_website_etl

    feed = run_website_etl()
    assert feed["total_public_blind_dossiers"] >= 5
    assert feed["promoted_3of3_count"] >= 4
    items = feed["items"]
    for it in items:
        assert "local_fenced" not in str(it.get("item_id", "")).lower()
        assert "m1_undisc" not in str(it.get("item_id", "")).lower()
        assert "m1_ctrl" not in str(it.get("item_id", "")).lower()
        assert it.get("display_name") and it.get("plain_summary")
        assert not re.match(r"^\d{4}\s+", it["display_name"])

    # BLIND_VERIFIED watchlist view returns live feed items
    leads = get_detector_leads("BLIND_VERIFIED", limit=10)
    assert len(leads) >= 5

    # Path-traversal & local_fenced protection on blind_dossier detail endpoint
    first_slug = items[0]["item_id"]
    det = get_dossier_detail("blind_dossier", first_slug)
    assert det is not None and det["kind"] == "blind_dossier" and len(det["markdown"]) > 100
    assert get_dossier_detail("blind_dossier", "v20a_m1_undisc_01_v20a_m1_208295721_pa_0002786529_d1f50339") is None

    # Also verify HTTP endpoint /api/live-blind-feed works end-to-end
    srv = create_server("127.0.0.1", 0)
    host, port = srv.server_address
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with httpx.Client(timeout=15.0) as client:
            r = client.get(f"http://{host}:{port}/api/live-blind-feed")
            assert r.status_code == 200
            body = r.json()
            assert body["total_public_blind_dossiers"] >= 5
            assert isinstance(body.get("items"), list) and len(body["items"]) >= 5
    finally:
        srv.shutdown()
        srv.server_close()


def test_feedback_likes_and_comments_persistence_and_http_api(tmp_path) -> None:
    """Verify per-point SQLite likes toggle, comments persistence, validation, and HTTP endpoints."""
    from workbench import feedback as fb

    db_p = tmp_path / "test_feedback.db"
    # Direct unit test: toggle like on -> off -> on, add comments, batch summary
    r1 = fb.toggle_like("story:story-boston-hq", client_id="u_testclient_01", db_path=db_p)
    assert r1["likes"] == 1 and r1["liked"] is True
    r2 = fb.toggle_like("story:story-boston-hq", client_id="u_testclient_02", db_path=db_p)
    assert r2["likes"] == 2 and r2["liked"] is True
    r3 = fb.toggle_like("story:story-boston-hq", client_id="u_testclient_01", db_path=db_p)
    assert r3["likes"] == 1 and r3["liked"] is False

    c1 = fb.add_comment(
        "story:story-boston-hq",
        author="Grandma Jane",
        body="How did the IRS miss a $39.9M mismatch across two pages?",
        db_path=db_p,
    )
    assert c1["comments"] == 1
    assert c1["comment"]["author"] == "Grandma Jane"

    summary = fb.get_feedback_summary(client_id="u_testclient_02", db_path=db_p)
    assert summary["counts"]["story:story-boston-hq"] == {"likes": 1, "comments": 1, "liked": True}

    detail = fb.get_target_feedback("story:story-boston-hq", client_id="u_testclient_02", db_path=db_p)
    assert detail["likes"] == 1 and detail["liked"] is True and detail["comment_count"] == 1

    # End-to-end HTTP API test (with isolated monkeypatched DB path)
    orig_db = fb.DEFAULT_FEEDBACK_DB
    fb.DEFAULT_FEEDBACK_DB = tmp_path / "http_feedback.db"
    srv = create_server("127.0.0.1", 0)
    host, port = srv.server_address
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with httpx.Client(timeout=15.0) as client:
            rl = client.post(
                f"http://{host}:{port}/api/feedback/like",
                json={"target_id": "drill:wb_bucket:UKRAINE_PEACE", "client_id": "u_browser_abc123"},
            )
            assert rl.status_code == 200
            assert rl.json()["likes"] == 1 and rl.json()["liked"] is True

            rc = client.post(
                f"http://{host}:{port}/api/feedback/comment",
                json={
                    "target_id": "drill:wb_bucket:UKRAINE_PEACE",
                    "author": "Farmer Bob",
                    "body": "Thanks for explaining what the World Bank PEACE fund actually pays.",
                },
            )
            assert rc.status_code == 201
            assert rc.json()["comments"] == 1

            rg = client.get(
                f"http://{host}:{port}/api/feedback/comments",
                params={"target_id": "drill:wb_bucket:UKRAINE_PEACE", "client_id": "u_browser_abc123"},
            )
            assert rg.status_code == 200
            assert rg.json()["likes"] == 1 and rg.json()["comment_count"] == 1

            # Validation guards: reject empty comment & bad target_id
            r_bad_c = client.post(
                f"http://{host}:{port}/api/feedback/comment",
                json={"target_id": "drill:wb_bucket:UKRAINE_PEACE", "body": "a"},
            )
            assert r_bad_c.status_code == 400
            r_bad_t = client.post(
                f"http://{host}:{port}/api/feedback/like",
                json={"target_id": "../bad target!", "client_id": "u_browser_abc123"},
            )
            assert r_bad_t.status_code == 400
    finally:
        srv.shutdown()
        srv.server_close()
        fb.DEFAULT_FEEDBACK_DB = orig_db


def test_public_release_security_hardening(tmp_path) -> None:
    """Verify reverse-proxy Stage 1C fence, public_mode kill switch, CSRF, rate limiting, SRI, and headers."""
    from workbench import feedback as fb

    orig_db = fb.DEFAULT_FEEDBACK_DB
    fb.DEFAULT_FEEDBACK_DB = tmp_path / "sec_feedback.db"

    # 1. Even on normal localhost server, reverse-proxy headers MUST fail-closed on Stage 1C / FEC / POI
    srv_local = create_server("127.0.0.1", 0, public_mode=False)
    h1, p1 = srv_local.server_address
    t1 = threading.Thread(target=srv_local.serve_forever, daemon=True)
    t1.start()

    # 2. Hard public_mode=True server blocks Stage 1C / FEC / POI even on direct localhost
    srv_pub = create_server("127.0.0.1", 0, public_mode=True)
    h2, p2 = srv_pub.server_address
    t2 = threading.Thread(target=srv_pub.serve_forever, daemon=True)
    t2.start()

    try:
        with httpx.Client(timeout=15.0) as client:
            # Security headers & SRI check on root HTML
            r_root = client.get(f"http://{h2}:{p2}/")
            assert r_root.status_code == 200
            assert "form-action 'self'" in (r_root.headers.get("content-security-policy") or "")
            assert r_root.headers.get("cross-origin-opener-policy") == "same-origin"
            assert "geolocation=()" in (r_root.headers.get("permissions-policy") or "")
            assert r_root.text.count('integrity="sha384-') == 2
            assert "mermaid@11.4.1" in r_root.text
            assert "mb.innerHTML = svg" not in r_root.text

            # Reverse-proxy header bypass check (simulating Nginx/Caddy/Cloudflare Tunnel on localhost)
            for path in (
                "/api/org-people?ein=530242962",
                "/api/poi/summary",
                "/api/leads?detector=PEOPLE_CONNECTORS",
                "/api/drilldown?kind=person&id=JOEL%20LAMSTEIN",
                "/api/harvester/status",
            ):
                r_xff = client.get(f"http://{h1}:{p1}{path}", headers={"X-Forwarded-For": "203.0.113.42"})
                assert r_xff.status_code == 403, f"Proxy bypass on {path}!"
                r_cf = client.get(f"http://{h1}:{p1}{path}", headers={"CF-Connecting-IP": "198.51.100.7"})
                assert r_cf.status_code == 403, f"Cloudflare proxy bypass on {path}!"
                r_pm = client.get(f"http://{h2}:{p2}{path}")
                assert r_pm.status_code == 403, f"public_mode bypass on {path}!"

            # Public routes remain fully operational in public_mode=True
            assert client.get(f"http://{h2}:{p2}/api/stories").status_code == 200
            assert client.get(f"http://{h2}:{p2}/api/live-blind-feed").status_code == 200
            assert client.get(f"http://{h2}:{p2}/api/drilldown?kind=wb_bucket&id=ALL").status_code == 200

            # CSRF defense on POST
            r_csrf1 = client.post(
                f"http://{h2}:{p2}/api/feedback/like",
                json={"target_id": "story:story-boston-hq", "client_id": "u_csrf_test01"},
                headers={"Sec-Fetch-Site": "cross-site"},
            )
            assert r_csrf1.status_code == 403
            r_csrf2 = client.post(
                f"http://{h2}:{p2}/api/feedback/comment",
                json={"target_id": "story:story-boston-hq", "body": "Cross-origin test"},
                headers={"Origin": "https://evil.example"},
            )
            assert r_csrf2.status_code == 403

            # Per-IP rate limiter on POST /api/feedback/comment (limit 8/min -> 9th gets 429)
            statuses = [
                client.post(
                    f"http://{h2}:{p2}/api/feedback/comment",
                    json={"target_id": "story:story-boston-hq", "body": f"Rate limit test #{i}"},
                ).status_code
                for i in range(9)
            ]
            assert statuses[:8] == [201] * 8
            assert statuses[8] == 429
    finally:
        srv_local.shutdown()
        srv_local.server_close()
        srv_pub.shutdown()
        srv_pub.server_close()
        fb.DEFAULT_FEEDBACK_DB = orig_db


def test_red_team_input_sanitization_and_common_tricks(tmp_path) -> None:
    """Verify defense against Unicode bidi/zero-width spoofing, HTML/URI injection, form-CSRF, LIKE wildcards, and XFF rate-limit spoofing."""
    from workbench import feedback as fb

    orig_db = fb.DEFAULT_FEEDBACK_DB
    fb.DEFAULT_FEEDBACK_DB = tmp_path / "redteam_feedback.db"
    srv = create_server("127.0.0.1", 0, public_mode=True)
    host, port = srv.server_address
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with httpx.Client(timeout=15.0) as client:
            base = f"http://{host}:{port}"

            # 1. Server header must NOT leak Python version
            r_h = client.get(f"{base}/api/health")
            assert "python" not in (r_h.headers.get("server") or "").lower()

            # 2. Zero-width invisible characters cannot bypass min-length check
            r_zw = client.post(
                f"{base}/api/feedback/comment",
                json={"target_id": "story:story-boston-hq", "body": "\u200b\u200c\u200d\ufeff  "},
            )
            assert r_zw.status_code == 400

            # 3. HTML tags & javascript: URI schemes rejected in comments/authors
            for bad_body in (
                "<script>alert(1)</script> hello",
                "Check this out: javascript:alert(1)",
                "<iframe src='https://evil.example'></iframe>",
            ):
                r_xss = client.post(
                    f"{base}/api/feedback/comment",
                    json={"target_id": "story:story-boston-hq", "body": bad_body},
                )
                assert r_xss.status_code == 400, f"Should reject {bad_body!r}"

            # 4. Unicode bidi override stripped cleanly from legitimate comment + duplicate rejected
            r_ok = client.post(
                f"{base}/api/feedback/comment",
                json={"target_id": "story:story-boston-hq", "author": "Admin\u202eSpoof", "body": "Good\u202e finding!"},
            )
            assert r_ok.status_code == 201
            assert "\u202e" not in r_ok.json()["comment"]["author"]
            assert "\u202e" not in r_ok.json()["comment"]["body"]

            r_dup = client.post(
                f"{base}/api/feedback/comment",
                json={"target_id": "story:story-boston-hq", "author": "Other", "body": "Good finding!"},
            )
            assert r_dup.status_code == 400

            # 5. Classic HTML <form enctype="text/plain"> CSRF trick rejected with 415
            r_ct = client.post(
                f"{base}/api/feedback/like",
                content=b'{"target_id":"story:story-boston-hq","client_id":"u_form_csrf_01"}',
                headers={"Content-Type": "text/plain"},
            )
            assert r_ct.status_code == 415

            # 6. Nested JSON objects & NaN rejected
            r_nest = client.post(
                f"{base}/api/feedback/like",
                json={"target_id": "story:story-boston-hq", "client_id": {"nested": "bad"}},
            )
            assert r_nest.status_code == 400

            # 7. Null-byte in query parameter rejected (400) & oversized URI rejected (414)
            r_nul = client.get(f"{base}/api/search?q=care%00drop")
            assert r_nul.status_code == 400
            r_big = client.get(f"{base}/api/search?q=" + ("a" * 2200))
            assert r_big.status_code == 414

            # 8. SQL LIKE wildcard injection ('%%%%%') must NOT match everything
            r_like = client.get(f"{base}/api/search", params={"q": "%%%%%"})
            assert r_like.status_code == 200
            assert r_like.json()["results"] == []

            # 9. Spoofing random X-Forwarded-For headers must NOT bypass rate limiter!
            hit_429 = False
            for i in range(10):
                rr = client.post(
                    f"{base}/api/feedback/comment",
                    json={"target_id": "story:story-gavi-vaccines", "body": f"Unique comment #{i} with spoofed XFF"},
                    headers={"X-Forwarded-For": f"10.0.0.{i + 10}"},
                )
                if rr.status_code == 429:
                    hit_429 = True
                    break
            assert hit_429, "Spoofed X-Forwarded-For bypassed per-IP rate limiter!"
    finally:
        srv.shutdown()
        srv.server_close()
        fb.DEFAULT_FEEDBACK_DB = orig_db


def test_favicon_assets_served_with_headers() -> None:
    """Verify SVG, ICO, 32x32 PNG, and Apple touch icons are wired in HTML and served cleanly."""
    from workbench.app import create_server

    srv = create_server(host="127.0.0.1", port=0, public_mode=True)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(timeout=10.0) as client:
            html_resp = client.get(f"{base}/")
            assert html_resp.status_code == 200
            for href in ('href="/favicon.svg"', 'href="/favicon.ico"', 'href="/favicon-32x32.png"', 'href="/apple-touch-icon.png"'):
                assert href in html_resp.text, f"Missing {href} in index.html"
            # Collapsible scroll-to-hamburger header (mobile + desktop)
            assert 'id="floating-nav-toggle"' in html_resp.text
            assert 'id="floating-nav-drawer"' in html_resp.text
            assert "function initScrollCollapseHeader()" in html_resp.text
            assert "header.masthead {\n      position: relative;" in html_resp.text

            expected = [
                ("/favicon.svg", "image/svg+xml", b"<svg"),
                ("/favicon.ico", "image/x-icon", b"\x00\x00\x01\x00"),
                ("/favicon-32x32.png", "image/png", b"\x89PNG"),
                ("/apple-touch-icon.png", "image/png", b"\x89PNG"),
            ]
            for path, ctype, magic in expected:
                r = client.get(f"{base}{path}")
                assert r.status_code == 200, f"{path} returned {r.status_code}"
                assert r.headers.get("content-type") == ctype
                assert r.headers.get("x-content-type-options") == "nosniff"
                assert r.content.startswith(magic)
                h = client.head(f"{base}{path}")
                assert h.status_code == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_six_desk_newsroom_homepage_and_etl() -> None:
    """Verify the 6-Desk newsroom directory, desk tags, and HTML workspace are wired cleanly."""
    from workbench.app import create_server
    from workbench.website_etl import DESK_CATALOG, run_website_etl

    etl = run_website_etl()
    desks = etl.get("desks") or []
    assert len(desks) == len(DESK_CATALOG) == 6
    valid_slugs = {d["slug"] for d in desks}
    assert valid_slugs == {
        "phantom-savings",
        "insiders-boards",
        "middlemen-hidden",
        "audit-warnings",
        "private-contractors",
        "bans-exclusions",
    }
    for item in etl.get("items") or []:
        assert item.get("desk") in valid_slugs
    ps_desk = next(d for d in desks if d["slug"] == "phantom-savings")
    assert ps_desk.get("curated_count") == 50
    assert ps_desk.get("top50_unique_orgs") >= 40
    assert ps_desk.get("top50_median_label")

    srv = create_server(host="127.0.0.1", port=0, public_mode=True)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(timeout=15.0) as client:
            r_html = client.get(f"{base}/")
            assert r_html.status_code == 200
            for marker in ('id="sec-desks"', 'id="desk-grid"', 'id="desk-workspace"', 'id="desk-search-input"', 'id="btn-toggle-stories"'):
                assert marker in r_html.text, f"Missing {marker} in 6-Desk homepage"

            r_feed = client.get(f"{base}/api/live-blind-feed")
            assert r_feed.status_code == 200
            feed = r_feed.json()
            assert len(feed.get("desks") or []) == 6
            assert all(d.get("title") and d.get("hook") for d in feed["desks"])

            # Wikipedia-style inline entity linking & new address/award/zone drilldowns
            assert "appendWikiLinkedText(" in r_html.text
            assert "button.wiki-link" in r_html.text
            r_addr = client.get(f"{base}/api/drilldown", params={"kind": "address", "id": "44 FARNSWORTH ST"})
            assert r_addr.status_code == 200
            addr_data = r_addr.json()
            assert "Farnsworth" in addr_data["headline"]
            assert len(addr_data.get("sections") or []) >= 1
            r_awd = client.get(f"{base}/api/drilldown", params={"kind": "award", "id": "ASST_NON_7200GH22IO00006_072"})
            assert r_awd.status_code == 200
            assert "ASST_NON_7200GH22IO00006_072" in r_awd.json()["headline"]
            r_zone = client.get(f"{base}/api/drilldown", params={"kind": "zone", "id": "AFG"})
            assert r_zone.status_code == 200
            assert "Afghanistan" in r_zone.json()["headline"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_ground_zero_person_breakout_and_payment_aggregation() -> None:
    """Verify Top-Down Ground Zero Connections Breakout, deduplicated aggregate person pay, and public/loopback fencing."""
    from workbench.queries import get_person_ground_zero_breakout, get_person_payment_aggregate

    # 1. Joel Lamstein: captures related-org pay + direct pay + benefits across years & 7 connected NGOs
    joel = get_person_ground_zero_breakout("JOEL LAMSTEIN", context_ein="042679824", include_stage1c=True)
    assert joel["found"] is True
    assert joel["ground_zero"]["total_ngos"] >= 6
    assert joel["payments"]["total_reported_pay_usd"] >= 4_000_000.0
    assert joel["payments"]["related_org_pay_usd"] >= 3_500_000.0
    assert joel["payments"]["direct_org_pay_usd"] >= 100_000.0
    assert any(n["ein"] == "042679824" and n["is_context_org"] for n in joel["connected_ngos"])
    assert any(n["ein"] == "131804349" and not n["is_context_org"] for n in joel["connected_ngos"])

    # 2. Andrew Stern: anti-double-counting deduplicates sister 990s reporting the same GDI salary in one tax year
    stern_pay = get_person_payment_aggregate("ANDREW STERN")
    assert stern_pay["deduped_sister_filings_total"] >= 4
    yr_2025 = next((y for y in stern_pay["by_year"] if y["tax_year"] == 2025), None)
    assert yr_2025 is not None
    assert 200_000.0 <= yr_2025["total_usd"] <= 350_000.0, f"Sister 990 pay was double-counted: {yr_2025}"

    # 3. Kenneth Wollack: multi-NGO breakout reveals $3M+ NDI aggregate pay + CEPPS + NED
    wollack = get_person_ground_zero_breakout("KENNETH WOLLACK", context_ein="521943638", include_stage1c=True)
    assert wollack["found"] is True
    assert wollack["payments"]["total_reported_pay_usd"] >= 2_500_000.0
    assert {"521943638", "521338892", "521344831"} <= {n["ein"] for n in wollack["connected_ngos"]}

    # 4. HTTP API checks: loopback vs public_mode fencing on /api/graph and /api/person-connections
    srv_local = create_server("127.0.0.1", 0, public_mode=False)
    h1, p1 = srv_local.server_address
    t1 = threading.Thread(target=srv_local.serve_forever, daemon=True)
    t1.start()

    srv_pub = create_server("127.0.0.1", 0, public_mode=True)
    h2, p2 = srv_pub.server_address
    t2 = threading.Thread(target=srv_pub.serve_forever, daemon=True)
    t2.start()

    try:
        with httpx.Client(timeout=20.0) as client:
            # Org breakout includes aggregate pay, other connected NGOs, and strips 'SEE SCHEDULE O'
            r_cepps = client.get(f"http://{h1}:{p1}/api/graph", params={"id": "521943638"})
            assert r_cepps.status_code == 200
            b_cepps = r_cepps.json()["breakout"]
            assert all("SCHEDULE O" not in o["display_name"].upper() for o in b_cepps["officers"])
            assert any(o["fl_key"] == "KENNETH WOLLACK" and o["other_ngo_count"] >= 2 for o in b_cepps["officers"])

            # Local loopback person breakout returns Stage 1C cross-sector ties + FEC
            r_loc = client.get(f"http://{h1}:{p1}/api/person-connections", params={"name": "JOEL LAMSTEIN", "ein": "042679824"})
            assert r_loc.status_code == 200
            loc_data = r_loc.json()
            assert loc_data["stage1c_included"] is True
            assert loc_data["payments"]["total_reported_pay_usd"] >= 4_000_000.0
            assert len(loc_data["connected_ngos"]) >= 6

            # Public mode person breakout returns ONLY public IRS 990 Part VII data (zero Stage 1C / FEC leakage!)
            r_pub = client.get(f"http://{h2}:{p2}/api/person-connections", params={"name": "JOEL LAMSTEIN", "ein": "042679824"})
            assert r_pub.status_code == 200
            pub_data = r_pub.json()
            assert pub_data["stage1c_included"] is False
            assert pub_data["payments"]["total_reported_pay_usd"] >= 4_000_000.0
            assert len(pub_data["connected_ngos"]) >= 5
            cs_pub = pub_data["cross_sector"]
            assert cs_pub["companies"] == []
            assert cs_pub["lobbying"] == []
            assert cs_pub["government"] == []
            assert cs_pub["schedule_l_deals"] == []
            assert cs_pub["political_giving"] is None
            assert cs_pub["poi_kinship"] == []

            # Reverse-proxy header on local server also strips Stage 1C cleanly
            r_prox = client.get(
                f"http://{h1}:{p1}/api/person-connections",
                params={"name": "JOEL LAMSTEIN"},
                headers={"X-Forwarded-For": "203.0.113.42"},
            )
            assert r_prox.status_code == 200
            assert r_prox.json()["stage1c_included"] is False
            assert r_prox.json()["cross_sector"]["political_giving"] is None

            # Bookmarkable deep-link URLs with query parameters serve cleanly & wire URL state hydration
            for bm_qs in (
                "/?person=JOEL+LAMSTEIN&from=042679824&cfilter=ngos",
                "/?org=042679824&chart=org&chart_ein=042679824&watchlist=WORLD_BANK_BUCKETS",
                "/?desk=insiders-boards&drill=wb_bucket:UKRAINE_PEACE&official=1",
            ):
                r_bm = client.get(f"http://{h2}:{p2}{bm_qs}")
                assert r_bm.status_code == 200
                assert "function updateUrlParams(" in r_bm.text
                assert "function applyUrlStateFromLocation(" in r_bm.text
                assert "window.addEventListener('popstate'" in r_bm.text
                assert 'id="btn-copy-conn-link"' in r_bm.text
                assert 'id="btn-copy-drill-link"' in r_bm.text
    finally:
        srv_local.shutdown()
        srv_local.server_close()
        srv_pub.shutdown()
        srv_pub.server_close()


