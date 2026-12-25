"""Real ACP (Agent Client Protocol) JSON-RPC stdio client for 3-lab blind adjudication.

Strictly uses the 3 approved non-Claude lab models & transports:
1. `#ngo-usaid-codex`:    codex-acp (`~/.config/buzz-agents/codex-acp-shim.py` -> `/opt/homebrew/bin/codex-acp`)
                          model `gpt-6.2-sol`, reasoning_effort `high`
2. `#ngo-usaid-neon`:     agy acp (`/opt/homebrew/bin/agy acp --sandbox`)
                          model `gemini-4-neon-high`
3. `#ngo-usaid-deepseek`: goose acp (`/opt/homebrew/bin/goose acp`)
                          GOOSE_PROVIDER=`deepseek_api`, GOOSE_MODEL=`deepseek-flash`
"""

from __future__ import annotations

import json
import os
import re
import select
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adjudicate.schemas import LabChannel, VerdictJSON
from common.config import REPO_ROOT


@dataclass(frozen=True)
class ACPLabSpec:
    """Configuration for one isolated blind ACP lab worker."""

    lab_channel: LabChannel
    slug: str
    command: list[str]
    model_candidates: tuple[str, ...]
    effort_level: str | None = None
    extra_env: dict[str, str] | None = None
    env_file: Path | None = None


def _parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def default_three_lab_specs() -> list[ACPLabSpec]:
    """Return the exact 3 approved non-Claude ACP lab specifications."""
    agents_dir = Path(os.environ.get("BUZZ_AGENTS_DIR", str(Path.home() / ".config/buzz-agents")))
    codex_shim = agents_dir / "codex-acp-shim.py"
    codex_cmd = [str(codex_shim)] if codex_shim.exists() else ["codex-acp"]
    return [
        ACPLabSpec(
            lab_channel="#ngo-usaid-codex",
            slug="ngo_usaid_codex",
            command=codex_cmd,
            model_candidates=("gpt-6.2-sol", "gpt-sol-6.2"),
            effort_level="high",
        ),
        ACPLabSpec(
            lab_channel="#ngo-usaid-neon",
            slug="ngo_usaid_neon",
            command=["agy", "acp", "--sandbox", "--add-dir", str(REPO_ROOT)],
            model_candidates=("gemini-4-neon-high", "neon-high"),
            effort_level=None,
        ),
        ACPLabSpec(
            lab_channel="#ngo-usaid-deepseek",
            slug="ngo_usaid_deepseek",
            command=["goose", "acp"],
            model_candidates=("deepseek-flash",),
            effort_level=None,
            extra_env={
                "GOOSE_MODE": "auto",
                "GOOSE_PROVIDER": "deepseek_api",
                "GOOSE_MODEL": "deepseek-flash",
            },
            env_file=agents_dir / "keys/deepseek.env",
        ),
    ]


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract the final valid VerdictJSON object using json.JSONDecoder.raw_decode (string-aware)."""
    # 1. Try fenced ```json ... ``` blocks first (from last to first).
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    for block in reversed(fenced):
        try:
            obj = json.loads(block)
            if isinstance(obj, dict) and "verdict_label" in obj:
                return obj
        except json.JSONDecodeError:
            continue

    # 2. Scan every '{' with JSONDecoder.raw_decode (properly ignores braces inside quoted strings).
    for strict_mode in (True, False):
        dec = json.JSONDecoder(strict=strict_mode)
        best: dict[str, Any] | None = None
        for m in re.finditer(r"\{", text):
            try:
                obj, _end = dec.raw_decode(text, m.start())
                if isinstance(obj, dict) and "verdict_label" in obj:
                    best = obj
            except json.JSONDecodeError:
                continue
        if best is not None:
            return best

    raise ValueError(f"Could not extract valid VerdictJSON object from ACP response (len={len(text)}): {text[-400:]}")


class ACPSessionClient:
    """Minimal synchronous JSON-RPC 2.0 ACP client over stdio."""

    def __init__(
        self,
        spec: ACPLabSpec,
        cwd: Path = REPO_ROOT,
        timeout_seconds: float = 300.0,
        max_total_seconds: float = 900.0,
    ) -> None:
        self.spec = spec
        self.cwd = cwd
        self.timeout_seconds = timeout_seconds  # Idle-stream watchdog (resets on every JSON-RPC line received)
        self.max_total_seconds = max(max_total_seconds, timeout_seconds)
        self._req_id = 0
        self._proc: subprocess.Popen[str] | None = None
        self.session_id: str | None = None
        self.active_model: str | None = None
        self.active_effort: str | None = None

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _send(self, payload: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()

    def _read_until_response(self, expected_id: int) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
        assert self._proc is not None and self._proc.stdout is not None
        chunks: list[str] = []
        usage_meta: dict[str, Any] = {}
        now = time.monotonic()
        idle_deadline = now + self.timeout_seconds
        hard_deadline = now + self.max_total_seconds
        stdout_fd = self._proc.stdout.fileno()

        while True:
            now = time.monotonic()
            if now > hard_deadline:
                raise TimeoutError(
                    f"ACP {self.spec.lab_channel} exceeded hard ceiling ({self.max_total_seconds:.0f}s) waiting for id={expected_id}"
                )
            if now > idle_deadline:
                raise TimeoutError(
                    f"ACP {self.spec.lab_channel} idle timeout ({self.timeout_seconds:.0f}s without output) waiting for id={expected_id}"
                )
            wait_s = min(idle_deadline - now, hard_deadline - now, 5.0)
            ready, _, _ = select.select([stdout_fd], [], [], max(0.05, wait_s))
            if not ready:
                continue
            line = self._proc.stdout.readline()
            idle_deadline = time.monotonic() + self.timeout_seconds
            if not line:
                stderr_tail = ""
                if self._proc.stderr is not None:
                    try:
                        stderr_tail = self._proc.stderr.read()[-500:]
                    except Exception:
                        pass
                raise RuntimeError(f"ACP {self.spec.lab_channel} exited prematurely: {stderr_tail}")
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue

            # Auto-approve read-only permission requests if an ACP server asks.
            if "method" in msg and "id" in msg and "permission" in str(msg.get("method", "")).lower():
                options = (msg.get("params") or {}).get("options") or []
                pick = None
                for opt in options:
                    if isinstance(opt, dict) and str(opt.get("kind", "")).startswith("allow"):
                        pick = opt.get("optionId")
                        break
                self._send(
                    {
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": {"outcome": {"outcome": "selected", "optionId": pick or "allow_once"}},
                    }
                )
                continue

            # Collect streamed agent text from session/update notifications.
            if msg.get("method") == "session/update":
                upd = (msg.get("params") or {}).get("update") or {}
                utype = upd.get("sessionUpdate") or upd.get("type") or ""
                if "agent_message" in str(utype):
                    content = upd.get("content")
                    if isinstance(content, dict) and content.get("type") == "text":
                        chunks.append(str(content.get("text") or ""))
                    elif isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and item.get("type") == "text":
                                chunks.append(str(item.get("text") or ""))
                if "usage" in upd and isinstance(upd["usage"], dict):
                    usage_meta.update(upd["usage"])
                continue

            # Check response matching expected_id.
            if msg.get("id") == expected_id and "method" not in msg:
                if "error" in msg:
                    raise RuntimeError(f"ACP {self.spec.lab_channel} error: {msg['error']}")
                res = msg.get("result") or {}
                if isinstance(res, dict) and isinstance(res.get("usage"), dict):
                    usage_meta.update(res["usage"])
                return res, chunks, usage_meta

    def start(self) -> None:
        env = dict(os.environ)
        env["PATH"] = f"{Path.home() / '.local/bin'}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:{env.get('PATH', '')}"
        if self.spec.env_file:
            env.update(_parse_env_file(self.spec.env_file))
        if self.spec.extra_env:
            env.update(self.spec.extra_env)

        self._proc = subprocess.Popen(
            self.spec.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(self.cwd),
            env=env,
            bufsize=1,
        )

        # 1. ACP initialize
        init_id = self._next_id()
        self._send(
            {
                "jsonrpc": "2.0",
                "id": init_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": 1,
                    "clientCapabilities": {},
                    "clientInfo": {"name": "usaid-audit-adjudicator", "version": "0.1.0"},
                },
            }
        )
        self._read_until_response(init_id)

        # 2. ACP session/new
        sess_id = self._next_id()
        self._send(
            {
                "jsonrpc": "2.0",
                "id": sess_id,
                "method": "session/new",
                "params": {"cwd": str(self.cwd), "mcpServers": []},
            }
        )
        sess_res, _, _ = self._read_until_response(sess_id)
        self.session_id = str(sess_res["sessionId"])

        # 3. Inspect advertised configOptions and explicitly pin requested model + effort!
        cfg_opts = sess_res.get("configOptions") or []
        models_block = sess_res.get("models") or {}
        avail_models: list[str] = []
        model_cfg_id: str | None = None
        effort_cfg_id: str | None = None
        effort_values: list[str] = []

        for opt in cfg_opts:
            if not isinstance(opt, dict):
                continue
            oid = str(opt.get("id", ""))
            vals = [str(o.get("value")) for o in (opt.get("options") or []) if isinstance(o, dict) and o.get("value")]
            if oid == "model" or opt.get("category") == "model":
                model_cfg_id = oid
                avail_models.extend(vals)
            elif oid in ("reasoning_effort", "effort", "thought_level") or "effort" in oid.lower():
                effort_cfg_id = oid
                effort_values.extend(vals)

        for m in models_block.get("availableModels") or []:
            if isinstance(m, dict) and m.get("modelId"):
                avail_models.append(str(m["modelId"]))

        chosen_model: str | None = None
        for cand in self.spec.model_candidates:
            for am in avail_models:
                if am == cand or cand in am:
                    chosen_model = am
                    break
            if chosen_model:
                break
        if chosen_model is None and self.spec.model_candidates:
            chosen_model = self.spec.model_candidates[0]

        if chosen_model and model_cfg_id:
            mid = self._next_id()
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "method": "session/set_config_option",
                    "params": {"sessionId": self.session_id, "configId": model_cfg_id, "value": chosen_model},
                }
            )
            self._read_until_response(mid)
            self.active_model = chosen_model
        elif chosen_model and models_block:
            mid = self._next_id()
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": mid,
                    "method": "session/set_model",
                    "params": {"sessionId": self.session_id, "modelId": chosen_model},
                }
            )
            try:
                self._read_until_response(mid)
                self.active_model = chosen_model
            except RuntimeError:
                self.active_model = str(models_block.get("currentModelId") or chosen_model)
        else:
            self.active_model = chosen_model

        if self.spec.effort_level and effort_cfg_id:
            val = self.spec.effort_level
            if effort_values and val not in effort_values:
                for ev in effort_values:
                    if val in ev.lower():
                        val = ev
                        break
            eid = self._next_id()
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": eid,
                    "method": "session/set_config_option",
                    "params": {"sessionId": self.session_id, "configId": effort_cfg_id, "value": val},
                }
            )
            self._read_until_response(eid)
            self.active_effort = val

    def prompt_text(self, text: str) -> tuple[str, dict[str, Any]]:
        assert self.session_id is not None
        pid = self._next_id()
        self._send(
            {
                "jsonrpc": "2.0",
                "id": pid,
                "method": "session/prompt",
                "params": {
                    "sessionId": self.session_id,
                    "prompt": [{"type": "text", "text": text}],
                },
            }
        )
        res, chunks, usage = self._read_until_response(pid)
        full = "".join(chunks)
        if not full.strip() and isinstance(res, dict):
            # Some servers include final text in result content.
            full = json.dumps(res)
        return full, usage

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


def build_blind_review_prompt(packet_path: Path, lab_channel: LabChannel) -> str:
    """Build a self-contained blind-review prompt embedding the packet manifest and primary ledger slice."""
    manifest = json.loads(packet_path.read_text(encoding="utf-8"))
    pmode = str(manifest.get("packet_mode") or "RAW_USD")
    is_common_size = pmode in ("BLIND_COMMON_SIZE_100", "BLIND_CLUSTER_100")
    is_cluster_blind = pmode == "BLIND_CLUSTER_100"
    artifact_base = packet_path.parent if is_common_size else REPO_ROOT

    embedded_docs: list[str] = []
    for art in manifest.get("artifacts", []):
        rel = art["relative_path"]
        p = artifact_base / rel if not Path(rel).is_absolute() else Path(rel)
        if not p.exists() and not is_common_size:
            p = packet_path.parent / rel
        if p.exists():
            raw = p.read_text(encoding="utf-8", errors="ignore")
            max_chars = 40_000
            excerpt = raw if len(raw) <= max_chars else raw[:max_chars] + "\n... [TRUNCATED AT 40000 CHARS]"
            embedded_docs.append(
                f"--- ARTIFACT role={art['role']} sha256={art['sha256']} path={rel} ---\n{excerpt}\n"
            )

    blinding_block = ""
    if is_common_size:
        anchor_lbl = manifest.get("index_anchor_label") or "BASELINE_ANCHOR = 100.00"
        cluster_extra = (
            "- MULTI-ENTITY CLUSTER SCALAR (`BLIND_CLUSTER_100`): ALL co-located entities (`ORG_C3_01..k`, "
            "`ORG_FP_01..m`, `ORG_OTHER_01..q`), ERISA plans (`PLAN_5500_01..p`), and shared officers (`OFFICER_01..n`) "
            "share ONE single cluster-wide `Index = 100.00` anchor so cross-boundary Part VII-B, Schedule L, Schedule R, "
            "FSRS same-roof sub-awards, and DOL Form 5500 totals reconcile directly across tabs to `<= 0.01`.\n"
            "- Distinguish strictly between (a) verifiable undisclosed/inconsistent related-party reporting, shared-control "
            "omissions, or cross-boundary fee/subaward discrepancies (`DISCREPANCY_CONFIRMED`), (b) benign shared commercial "
            "office/co-working co-tenancy or fully disclosed at-cost parent/affiliate structures (`BENIGN_ACCOUNTING`), "
            "and (c) cases requiring non-public PBC workpapers (`INSUFFICIENT_EVIDENCE`).\n"
            if is_cluster_blind
            else ""
        )
        blinding_block = (
            "=== COMMON-SIZE BLINDING PROTOCOL (STRICT) ===\n"
            f"- ALL monetary amounts in this packet are scaled to common-size Index = 100.00 ({anchor_lbl}).\n"
            "- ALL entity, vendor, person, award, and address identifiers are opaque tokens (ORG_TARGET, ORG_C3_01, ORG_FP_01, PLAN_5500_01, OFFICER_01, VENDOR_01, etc.).\n"
            "- Do NOT attempt to guess real-world entity names; evaluate purely on accounting structure and ratios.\n"
            "- Set value_unit = \"INDEX_100\" and compute recomputed_inflow_usd - recomputed_outflow_usd == recomputed_delta_usd "
            "in Index = 100.00 units exact to 0.01.\n"
            "- ATOMIC CITATION RULE: Only emit DISCREPANCY_CONFIRMED if you can cite at least one atomic row-level token "
            "(e.g., AWARD_01..AWARD_20, ORG_C3_01/ORG_FP_01, PLAN_5500_01, specific tax_year row, or TRIANGLE row) inside the embedded artifact; never confirm solely from portfolio rollup headers.\n"
            f"{cluster_extra}\n"
        )

    prior_block = ""
    if manifest.get("statistical_prior"):
        prior_block = (
            "=== STATISTICAL BASE-RATE PRIOR (DUCKDB ZERO-TOKEN) ===\n"
            f"{json.dumps(manifest['statistical_prior'], indent=2)}\n"
            "Cite these precomputed combinatorial base rates (scrutiny_index, calibrated_surprise_bits, "
            "archetype_bh_q_value, and expected_random_overlaps / chung_lu_surprise_bits when present) "
            "in your GAGAS Criteria/Cause analysis, and note UNDATED_EDGE_BOUNDED PBC needs if flagged.\n\n"
        )

    value_unit_field = '  "value_unit": "INDEX_100",\n' if is_common_size else '  "value_unit": "USD",\n'

    return (
        f"You are an independent forensic accounting reviewer assigned exclusively to {lab_channel}.\n"
        f"Do NOT call any tools or read any other lab channels; all primary evidence for packet "
        f"{manifest['packet_id']} is provided verbatim below.\n\n"
        f"{blinding_block}"
        f"{prior_block}"
        "Evidentiary rules:\n"
        "1. State strictly verifiable numerical and documentary discrepancies without alleging fraud, motive, or intent.\n"
        "2. Recompute exact inflow, outflow, and delta (`recomputed_inflow_usd - recomputed_outflow_usd == recomputed_delta_usd`).\n"
        "   For DOGE/USAspending d02 leads: set recomputed_inflow_usd = claimed_savings (or net_obligated) and "
        "   recomputed_outflow_usd = verifiable_unliquidated_or_baseline so delta = inflow - outflow.\n"
        "   For d04 missing Single Audit / excess hours leads: set inflow = federal_outlays_or_total_hours, "
        "   outflow = era_threshold_or_90_hours, delta = inflow - outflow.\n"
        "3. Cite at least one exact artifact_sha256 from the manifest below with source_type in "
        "   ['XML_XPATH','USASPENDING_MOD','PDF_PAGE_BBOX','PPTX_SLIDE','FAC_ROW'].\n"
        "4. Explicitly rule on all 4 Harmless Federal Accounting Checklist items:\n"
        "   - nicra_ruled_out / nicra_rationale\n"
        "   - forward_funding_ruled_out / forward_funding_rationale\n"
        "   - commodities_in_kind_ruled_out / commodities_in_kind_rationale\n"
        "   - group_exemption_or_fiscal_sponsor_ruled_out / group_exemption_rationale\n"
        "5. verdict_label MUST be one of: 'DISCREPANCY_CONFIRMED', 'BENIGN_ACCOUNTING', "
        "   'ENTITY_HOMONYM_MISMATCH', 'INSUFFICIENT_EVIDENCE'.\n"
        "6. Keep citations concise (2-6 entries) and summary_note under 2500 characters; keep all JSON strings single-line (escape newlines as \\n).\n\n"
        "Return ONLY a single valid JSON object (no prose outside JSON) matching this exact schema:\n"
        "{\n"
        f'  "packet_id": "{manifest["packet_id"]}",\n'
        f'  "lab_channel": "{lab_channel}",\n'
        '  "round_number": 1,\n'
        '  "verdict_label": "DISCREPANCY_CONFIRMED | BENIGN_ACCOUNTING | ENTITY_HOMONYM_MISMATCH | INSUFFICIENT_EVIDENCE",\n'
        f"{value_unit_field}"
        '  "recomputed_inflow_usd": "0.00",\n'
        '  "recomputed_outflow_usd": "0.00",\n'
        '  "recomputed_delta_usd": "0.00",\n'
        '  "entity_identity_confidence": 0.95,\n'
        '  "citations": [{"source_type": "USASPENDING_MOD", "locator": "...", "artifact_sha256": "<64-hex>", "excerpt": "..."}],\n'
        '  "harmless_checklist": {\n'
        '    "nicra_ruled_out": true, "nicra_rationale": "...",\n'
        '    "forward_funding_ruled_out": true, "forward_funding_rationale": "...",\n'
        '    "commodities_in_kind_ruled_out": true, "commodities_in_kind_rationale": "...",\n'
        '    "group_exemption_or_fiscal_sponsor_ruled_out": true, "group_exemption_rationale": "..."\n'
        "  },\n"
        '  "summary_note": "..."\n'
        "}\n\n"
        f"=== PACKET MANIFEST ===\n{json.dumps(manifest, indent=2)}\n\n"
        f"=== PRIMARY ARTIFACTS ===\n{''.join(embedded_docs)}"
    )


def _isolate_spec_for_sandbox(spec: ACPLabSpec, sandbox_dir: Path) -> ACPLabSpec:
    """Replace any `--add-dir REPO_ROOT` mount with isolated `sandbox_dir` for double-blind sessions."""
    new_cmd: list[str] = []
    skip_next = False
    for tok in spec.command:
        if skip_next:
            new_cmd.append(str(sandbox_dir))
            skip_next = False
            continue
        if tok == "--add-dir":
            new_cmd.append(tok)
            skip_next = True
            continue
        new_cmd.append(tok)
    return ACPLabSpec(
        lab_channel=spec.lab_channel,
        slug=spec.slug,
        command=new_cmd,
        model_candidates=spec.model_candidates,
        effort_level=spec.effort_level,
        extra_env=spec.extra_env,
        env_file=spec.env_file,
    )


def run_blind_packet_review(
    spec: ACPLabSpec,
    packet_path: Path,
    *,
    timeout_seconds: float = 300.0,
) -> tuple[VerdictJSON, dict[str, Any]]:
    """Run one fresh isolated ACP session for one packet and return validated VerdictJSON + telemetry."""
    t0 = time.monotonic()
    manifest = json.loads(packet_path.read_text(encoding="utf-8"))
    is_common_size = manifest.get("packet_mode") in ("BLIND_COMMON_SIZE_100", "BLIND_CLUSTER_100")
    run_cwd = packet_path.parent if is_common_size else REPO_ROOT
    eff_spec = _isolate_spec_for_sandbox(spec, run_cwd) if is_common_size else spec

    client = ACPSessionClient(eff_spec, cwd=run_cwd, timeout_seconds=timeout_seconds)
    try:
        client.start()
        prompt = build_blind_review_prompt(packet_path, spec.lab_channel)
        last_err: Exception | None = None
        usage: dict[str, Any] = {}
        for attempt in range(2):
            cur_prompt = (
                prompt
                if attempt == 0
                else (
                    f"Your previous JSON failed strict VerdictJSON validation with error: {last_err}\n"
                    "Return ONLY a single valid RFC-8259 JSON object matching VerdictJSON (with exact 64-char hex "
                    "artifact_sha256 from the manifest and valid source_type)."
                )
            )
            raw_text, u = client.prompt_text(cur_prompt)
            usage.update(u)
            try:
                obj = _extract_json_object(raw_text)
                obj["packet_id"] = manifest["packet_id"]
                obj["lab_channel"] = spec.lab_channel
                obj["round_number"] = 1
                verdict = VerdictJSON.model_validate(obj)
                break
            except Exception as exc:
                last_err = exc
        else:
            assert last_err is not None
            raise last_err
        meta = {
            "lab_channel": spec.lab_channel,
            "active_model": client.active_model,
            "active_effort": client.active_effort,
            "wall_clock_seconds": round(time.monotonic() - t0, 2),
            "usage": usage,
        }
        return verdict, meta
    finally:
        client.close()


def run_eqcr_cross_exam_round2(
    spec: ACPLabSpec,
    packet_path: Path,
    cross_exam_payload: dict[str, Any],
    *,
    timeout_seconds: float = 300.0,
) -> tuple[VerdictJSON, dict[str, Any]]:
    """Run Round 2 adversarial EQCR Cold-Partner cross-examination on a dissenting lab using ONLY flagged spans."""
    t0 = time.monotonic()
    manifest = json.loads(packet_path.read_text(encoding="utf-8"))
    is_common_size = manifest.get("packet_mode") in ("BLIND_COMMON_SIZE_100", "BLIND_CLUSTER_100")
    artifact_base = packet_path.parent if is_common_size else REPO_ROOT
    run_cwd = packet_path.parent if is_common_size else REPO_ROOT
    eff_spec = _isolate_spec_for_sandbox(spec, run_cwd) if is_common_size else spec

    # Include only the artifacts explicitly cited in flagged_document_spans.
    cited_hashes = {
        c["artifact_sha256"]
        for span in cross_exam_payload.get("flagged_document_spans", [])
        for c in span.get("citations", [])
        if c.get("artifact_sha256")
    }
    docs: list[str] = []
    for art in manifest.get("artifacts", []):
        if cited_hashes and art["sha256"] not in cited_hashes:
            continue
        rel = art["relative_path"]
        p = artifact_base / rel if not Path(rel).is_absolute() else Path(rel)
        if not p.exists() and not is_common_size:
            p = packet_path.parent / rel
        if p.exists():
            raw = p.read_text(encoding="utf-8", errors="ignore")
            excerpt = raw if len(raw) <= 40_000 else raw[:40_000] + "\n... [TRUNCATED AT 40000 CHARS]"
            docs.append(
                f"--- CITED ARTIFACT role={art['role']} sha256={art['sha256']} ---\n{excerpt}\n"
            )

    blind_rule = (
        'You are in BLIND_COMMON_SIZE_100 mode: set `value_unit: "INDEX_100"`, compute inflow/outflow/delta in '
        "Index = 100.00 units exact to 0.01, and do NOT guess entity names or raw USD magnitudes.\n"
        if is_common_size
        else ""
    )
    value_unit_field = '  "value_unit": "INDEX_100",\n' if is_common_size else '  "value_unit": "USD",\n'
    prompt = (
        f"You are the EQCR ('Cold Partner') executing Round 2 targeted cross-examination in {spec.lab_channel}.\n"
        "You MUST inspect ONLY the flagging lab's cited document spans and referenced SHA-256 artifacts below.\n"
        f"{blind_rule}"
        "Determine strictly whether the cited span proves a documentary discrepancy (DISCREPANCY_CONFIRMED) OR "
        "reflects a parser misread / harmless federal accounting rule (BENIGN_ACCOUNTING / INSUFFICIENT_EVIDENCE).\n"
        "Format `summary_note` in GAGAS 5-Cs (<=2500 chars, single-line escaped \\n). Keep citations concise (2-6 entries).\n"
        "Return ONLY a single valid JSON object (no prose outside JSON) matching this exact schema:\n"
        "{\n"
        f'  "packet_id": "{manifest["packet_id"]}",\n'
        f'  "lab_channel": "{spec.lab_channel}",\n'
        '  "round_number": 2,\n'
        '  "verdict_label": "DISCREPANCY_CONFIRMED | BENIGN_ACCOUNTING | ENTITY_HOMONYM_MISMATCH | INSUFFICIENT_EVIDENCE",\n'
        f"{value_unit_field}"
        '  "recomputed_inflow_usd": "0.00",\n'
        '  "recomputed_outflow_usd": "0.00",\n'
        '  "recomputed_delta_usd": "0.00",\n'
        '  "entity_identity_confidence": 0.95,\n'
        '  "citations": [{"source_type": "XML_XPATH", "locator": "...", "artifact_sha256": "<64-hex>", "excerpt": "..."}],\n'
        '  "harmless_checklist": {\n'
        '    "nicra_ruled_out": true, "nicra_rationale": "...",\n'
        '    "forward_funding_ruled_out": true, "forward_funding_rationale": "...",\n'
        '    "commodities_in_kind_ruled_out": true, "commodities_in_kind_rationale": "...",\n'
        '    "group_exemption_or_fiscal_sponsor_ruled_out": true, "group_exemption_rationale": "..."\n'
        "  },\n"
        '  "summary_note": "..."\n'
        "}\n\n"
        f"=== CROSS-EXAM FLAGGED SPANS ===\n{json.dumps(cross_exam_payload, indent=2)}\n\n"
        f"=== REFERENCED SHA-256 ARTIFACTS ===\n{''.join(docs)}"
    )

    client = ACPSessionClient(eff_spec, cwd=run_cwd, timeout_seconds=timeout_seconds)
    try:
        client.start()
        last_err: Exception | None = None
        usage: dict[str, Any] = {}
        for attempt in range(2):
            cur_p = (
                prompt
                if attempt == 0
                else f"Fix JSON/schema error ({last_err}) and return ONLY valid VerdictJSON with round_number=2."
            )
            raw_text, u = client.prompt_text(cur_p)
            usage.update(u)
            try:
                obj = _extract_json_object(raw_text)
                obj["packet_id"] = manifest["packet_id"]
                obj["lab_channel"] = spec.lab_channel
                obj["round_number"] = 2
                if is_common_size:
                    obj["value_unit"] = "INDEX_100"
                verdict = VerdictJSON.model_validate(obj)
                break
            except Exception as exc:
                last_err = exc
        else:
            assert last_err is not None
            raise last_err
        return verdict, {
            "lab_channel": spec.lab_channel,
            "round_number": 2,
            "active_model": client.active_model,
            "active_effort": client.active_effort,
            "wall_clock_seconds": round(time.monotonic() - t0, 2),
            "usage": usage,
        }
    finally:
        client.close()
