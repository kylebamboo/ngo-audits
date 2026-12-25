#!/usr/bin/env python3
"""Publish rendered verified dossiers, cross-exam payloads, and detector PRs to #ngo-usaid-* Buzz channels once created."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOSSIERS_DIR = REPO_ROOT / "data/artifacts/dossiers"


def _list_channels() -> dict[str, str]:
    res = subprocess.run(["buzz", "--format", "compact", "channels", "list"], capture_output=True, text=True, check=True)
    return {c["name"]: c["channel_id"] for c in json.loads(res.stdout)}


def main() -> int:
    channels = _list_channels()
    report_path = DOSSIERS_DIR / "dry_run_adjudication_report.json"
    if not report_path.exists():
        print(f"Missing {report_path}; run M4 dry run first.", file=sys.stderr)
        return 1

    report = json.loads(report_path.read_text(encoding="utf-8"))
    posted = 0
    for outcome in report.get("outcomes", []):
        ch_name = str(outcome["target_channel"]).lstrip("#")
        cid = channels.get(ch_name)
        if not cid:
            print(f"[SKIP] Channel #{ch_name} not yet created on Buzz Desktop (Kind 9007 requires Buzz UI).")
            continue
        art = Path(outcome["output_artifact"])
        body = art.read_text(encoding="utf-8")[:3500]
        subprocess.run(["buzz", "messages", "send", "--channel", cid, "--content", body], check=True)
        posted += 1
        print(f"[POSTED] {outcome['packet_id']} -> #{ch_name} ({cid})")

    # Also publish the CEPPS (EIN 521943638) Single-NGO Big 4 GAGAS 5-Cs Engagement Memorandum & Round-2 EQCR report.
    cepps_memo = REPO_ROOT / "data/artifacts/engagements/521943638/gagas_5cs_memorandum.md"
    if cepps_memo.exists() and "ngo-usaid-cross-exam" in channels:
        cid = channels["ngo-usaid-cross-exam"]
        subprocess.run(
            ["buzz", "messages", "send", "--channel", cid, "--content", cepps_memo.read_text(encoding="utf-8")[:3500]],
            check=True,
        )
        posted += 1
        print(f"[POSTED] CEPPS EIN 521943638 Big 4 GAGAS 5-Cs Memo -> #ngo-usaid-cross-exam ({cid})")

    r2_path = REPO_ROOT / "data/artifacts/cross_exam/round2_eqcr_report.json"
    if r2_path.exists() and "ngo-usaid-cross-exam" in channels:
        cid = channels["ngo-usaid-cross-exam"]
        r2_body = "## Round-2 Adversarial EQCR Cold-Partner Report\n```json\n" + r2_path.read_text(encoding="utf-8")[:3200] + "\n```"
        subprocess.run(["buzz", "messages", "send", "--channel", cid, "--content", r2_body], check=True)
        posted += 1
        print(f"[POSTED] Round-2 EQCR Report -> #ngo-usaid-cross-exam ({cid})")

    # Post compact per-lab dry-run telemetry summaries into the 3 private lab channels.
    verdicts_dir = REPO_ROOT / "data/artifacts/verdicts"
    for ch_name, slug in (
        ("ngo-usaid-codex", "ngo_usaid_codex"),
        ("ngo-usaid-neon", "ngo_usaid_neon"),
        ("ngo-usaid-deepseek", "ngo_usaid_deepseek"),
    ):
        cid = channels.get(ch_name)
        if not cid or not verdicts_dir.exists():
            continue
        lines = [f"### M4 Blind Review Summary — `#{ch_name}`"]
        for vf in sorted(verdicts_dir.glob(f"*_{slug}.json")):
            v = json.loads(vf.read_text(encoding="utf-8"))
            lines.append(
                f"- `{v['packet_id'][:8]}`: **{v['verdict_label']}** "
                f"(delta `${v['recomputed_delta_usd']}`, conf `{v['entity_identity_confidence']}`)"
            )
        subprocess.run(["buzz", "messages", "send", "--channel", cid, "--content", "\n".join(lines)[:3500]], check=True)
        posted += 1
        print(f"[POSTED] Blind review log -> #{ch_name} ({cid})")

    print(f"Published {posted} items to Buzz.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
