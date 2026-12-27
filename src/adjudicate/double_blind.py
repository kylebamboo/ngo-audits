"""Double-Blind Common-Size (`Index = 100.00`) Round-1 Packetizer & Post-Lock Re-Hydrator (`v1.7`).

Strips RLHF whale/reputation bias from Round-1 3-lab blind adjudication by:
  1. Scaling ALL monetary values to common-size `Index = 100.00` relative to an explicit packet
     anchor $D_0$ (with Hamilton largest-remainder footing so additive sub-tables foot to `0.00`),
     accompanied only by a coarse magnitude band (`BAND_5M_75M`, `BAND_75M_500M`, etc.).
  2. Tokenizing all identifying fields (EINs, UEIs, DUNS, CAGEs, PIID/FAINs, IRS `object_id`s,
     organization names, vendor names, officer names, physical streets, ZIP5s, and ProPublica URLs)
     into typed opaque tokens (`ORG_TARGET`, `AFFILIATE_01`, `VENDOR_01`, `OFFICER_01`, `AWARD_001`).
  3. Staging blinded artifacts into an isolated directory (`blind_stage/<blind_packet_id>/`) with
     NO raw `.sql` queries and NO `REPO_ROOT` mount, running a hard `assert_zero_leakage()` check
     before dispatching to any ACP lab.
  4. Keeping `token_map.json` strictly local in Python (`private_maps/<packet_id>.token_map.json`)
     and re-hydrating locked Round-1 / Round-2 verdicts back to cent-exact USD + canonical SHA-256s
     only AFTER 3-lab verdicts lock.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from adjudicate.schemas import (
    DocumentCitation,
    PacketArtifactRef,
    StatisticalPrior,
    SuspectPacketManifest,
    VerdictJSON,
)
from common.config import ARTIFACTS_DIR, REPO_ROOT
from common.patterns import HomographSafeRedactor

BLIND_STAGE_DIR = ARTIFACTS_DIR / "blind_stage"
PRIVATE_MAPS_DIR = ARTIFACTS_DIR / "private_maps"

_MONETARY_KEY_RE = re.compile(
    r"(usd|amt|amount|oblig|outlay|revenue|expense|grant|comp|fee|asset|liab|ceiling|savings|claimed_value|delta|inflow|outflow|sched_f|line_11g|mgmt_general|paid|balance|unliquidated|contrib|transfer|deob|overstated|esop|indbt|distrib|net_income|admin_exp|credit)",
    re.IGNORECASE,
)
_CORP_SUFFIX_RE = re.compile(
    r",?\s*\b(?:INC\.?|INCORPORATED|LLC|L\.L\.C\.?|CORP\.?|CORPORATION|LTD\.?|LIMITED|LP|L\.P\.?|LLP|PBC|CO\.?|THE)\b\.?",
    re.IGNORECASE,
)
_EXACT_EIN_RE = re.compile(r"\b\d{2}-\d{7}\b")
_PIID_FAIN_RE = re.compile(r"\b(?:ASST_NON|CONT_AWD|CONT_IDV)_[A-Z0-9_-]+\b|\b(?:AID-[A-Z0-9-]+|720[A-Z0-9]{6,}|19AQMM[A-Z0-9]+)\b")
_URL_RE = re.compile(r"https?://[^\s\"']+")
_DOMAIN_RE = re.compile(r"\b[a-z0-9][a-z0-9-]{2,}\.(?:com|org|net|gov|edu|io)\b", re.IGNORECASE)
_ACRONYM_PROJECT_RE = re.compile(
    r"\b(GHSC-PSM|GHFP-II|CEPPS|USAID|PEPFAR|USCCB|WFP|UNICEF|UNHCR|UNDP|UNOPS|UNRWA|WHO|GAVI|FAO|IOM|OCHA|ICRC|IBRD|IDA|CBPF|WBTF|NED|PFSCM|IBTCI|JSI|FHI|CHEMONICS|ABT|DEXIS|CDM|WESTAT|ICF|TCDI|PANAGORA|BLUEFORCE|HIGHLIGHT)\b"
)
_CURRENCY_LITERAL_RE = re.compile(r"\$\s*[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]{1,2})?")
_RAW_LARGE_USD_IN_STR_RE = re.compile(
    r"(?:claimed_savings|net_obligated|cumulative_outlays|claimed_value|unliquidated)[^0-9\-]{1,12}([0-9]{6,}(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_PROSE_MAGNITUDE_WORD_RE = re.compile(
    r"\$?\s*\b([0-9]+(?:\.[0-9]+)?)\s*(million|billion|trillion)\b",
    re.IGNORECASE,
)
_PROSE_MAGNITUDE_SUFFIX_RE = re.compile(r"\$\s*([0-9]+(?:\.[0-9]+)?)\s*([MBK])\b")
_SOS_CHARTER_ID_RE = re.compile(r"\b(?:001t000000[A-Za-z0-9]{8}|000\d{7})\b")
_FEC_LEAK_RE = re.compile(
    r"\b(?:fec_total|fec_dem|fec_rep|super_pac|party_lean|actblue|winred|52\s*u\.?s\.?c)\b",
    re.IGNORECASE,
)


class BlindingLeakageError(RuntimeError):
    """Raised when any sensitive identifier or raw path survives inside a blinded packet directory."""


def hamilton_common_size_100(values: list[Decimal], anchor: Decimal) -> list[Decimal]:
    """Scale additive amounts to `Index = 100.00` using Hamilton largest-remainder rounding (`0.01` footing)."""
    if anchor <= 0:
        raise ValueError(f"Common-size anchor must be positive, got {anchor}")
    if not values:
        return []
    scale = Decimal("100") / anchor
    exact = [v * scale for v in values]
    target_total = sum(exact, Decimal("0")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    floors = [e.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) for e in exact]
    diff_cents = int(((target_total - sum(floors, Decimal("0"))) * Decimal("100")).to_integral_value(rounding=ROUND_HALF_UP))
    if diff_cents != 0:
        step = Decimal("0.01") if diff_cents > 0 else Decimal("-0.01")
        remainders = sorted(
            range(len(exact)),
            key=lambda i: (exact[i] - floors[i]) if diff_cents > 0 else (floors[i] - exact[i]),
            reverse=True,
        )
        for idx in remainders[: abs(diff_cents)]:
            floors[idx] = floors[idx] + step
    return floors


def scale_decimal_to_index100(val: float | int | Decimal, anchor: Decimal) -> float:
    """Scale a single monetary figure to Index = 100.00 (2 decimal places)."""
    d = Decimal(str(val))
    return float((d * Decimal("100") / anchor).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def hamilton_scale_rows_to_index100(
    rows: list[dict[str, Any]],
    value_key: str,
    anchor: Decimal,
    *,
    output_key: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Hamilton-scale one additive monetary column across rows to Index=100.00 (footing <= 0.01)."""
    if not rows:
        return [], {"expected_total_index_100": 0.0, "sum_rows_index_100": 0.0, "footing_diff": 0.0}
    raw_vals = [Decimal(str(r.get(value_key) or 0.0)) for r in rows]
    scaled = hamilton_common_size_100(raw_vals, anchor)
    out_k = output_key or value_key
    out_rows = []
    for r, sc in zip(rows, scaled, strict=True):
        nr = dict(r)
        nr[out_k] = float(sc)
        out_rows.append(nr)
    expected = (sum(raw_vals, Decimal("0")) * Decimal("100") / anchor).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    got = sum(scaled, Decimal("0"))
    return out_rows, {
        "expected_total_index_100": float(expected),
        "sum_rows_index_100": float(got),
        "footing_diff": float(abs(expected - got)),
    }


_CORP_ENTITY_HINT_RE = re.compile(
    r"\b(?:LLC|L\.?L\.?C\.?|INC|INCORPORATED|CORP|CORPORATION|LP|LLP|PLLC|LTD|LIMITED|"
    r"GROUP|PARTNERS|MANAGEMENT|PROPERTIES|LOGISTICS|HOLDINGS|FOUNDATION|TRUST|ASSOCIATES|CONSULTING)\b",
    re.IGNORECASE,
)


def _strip_corp_suffixes(name: str) -> str:
    cleaned = re.sub(r"\(THE\)", "", name, flags=re.IGNORECASE)
    cleaned = _CORP_SUFFIX_RE.sub("", cleaned)
    cleaned = re.sub(r"[\s,]+", " ", cleaned).strip(" ,.-")
    return cleaned


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _TokenRegistry:
    """Deterministic reversible token registry for one blinded packet."""

    def __init__(self) -> None:
        self.forward: dict[str, str] = {}
        self.reverse: dict[str, str] = {}
        self._counters: dict[str, int] = {}

    def register_explicit(self, raw: str | None, token: str, *, primary: bool = True) -> str:
        """Bind `raw` (and optionally aliases with `primary=False`) to an explicit opaque token."""
        if not raw or not str(raw).strip():
            return token
        clean = str(raw).strip()
        key = clean.upper()
        if key not in self.forward:
            self.forward[key] = token
        if primary and token not in self.reverse:
            self.reverse[token] = clean
        return self.forward[key]

    def register(self, raw: str | None, prefix: str) -> str:
        if not raw or not str(raw).strip():
            return ""
        clean = str(raw).strip()
        key = clean.upper()
        if key in self.forward:
            return self.forward[key]
        alias_key = _strip_corp_suffixes(clean).upper() if prefix.startswith("ORG") else ""
        if len(alias_key) >= 4 and alias_key in self.forward:
            tok = self.forward[alias_key]
            self.forward[key] = tok
            return tok
        cnt = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = cnt
        tok = f"{prefix}_{cnt:02d}"
        self.forward[key] = tok
        if len(alias_key) >= 4 and alias_key not in self.forward:
            self.forward[alias_key] = tok
        self.reverse[tok] = clean
        return tok

    def scrub_text(self, text: str, anchor: Decimal) -> str:
        # Longest-match Aho-Corasick trie with homograph-safe exact-uppercase gate for short English NGO acronyms
        redactor = HomographSafeRedactor(self.forward)
        out = redactor.scrub(text)
        out = _PIID_FAIN_RE.sub(lambda m: self.register(m.group(0), "AWARD"), out)
        out = _EXACT_EIN_RE.sub(lambda m: self.register(m.group(0), "EIN"), out)
        out = _SOS_CHARTER_ID_RE.sub(lambda m: self.register(m.group(0), "SOS_ID"), out)
        out = _URL_RE.sub("[REDACTED_URL]", out)
        out = _DOMAIN_RE.sub("[REDACTED_DOMAIN]", out)
        out = _ACRONYM_PROJECT_RE.sub(lambda m: self.register(m.group(0), "PROGRAM"), out)
        out = _CURRENCY_LITERAL_RE.sub(
            lambda m: f"INDEX_{scale_decimal_to_index100(m.group(0).replace('$', '').replace(',', '').strip(), anchor):.2f}",
            out,
        )
        out = _RAW_LARGE_USD_IN_STR_RE.sub(
            lambda m: m.group(0).replace(
                m.group(1),
                f"{scale_decimal_to_index100(m.group(1), anchor):.2f}",
            ),
            out,
        )
        _mult_word = {"million": 1e6, "billion": 1e9, "trillion": 1e12}
        out = _PROSE_MAGNITUDE_WORD_RE.sub(
            lambda m: f"INDEX_{scale_decimal_to_index100(float(m.group(1)) * _mult_word[m.group(2).lower()], anchor):.2f}",
            out,
        )
        _mult_suf = {"K": 1e3, "M": 1e6, "B": 1e9}
        out = _PROSE_MAGNITUDE_SUFFIX_RE.sub(
            lambda m: f"INDEX_{scale_decimal_to_index100(float(m.group(1)) * _mult_suf[m.group(2)], anchor):.2f}",
            out,
        )
        return out


def _scrub_strings_pass2(obj: Any, reg: _TokenRegistry, anchor: Decimal) -> Any:
    """Second-pass string-only scrub using the finalized token registry (eliminates key/tab ordering leaks)."""
    if isinstance(obj, dict):
        return {reg.scrub_text(str(k), anchor): _scrub_strings_pass2(v, reg, anchor) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_strings_pass2(item, reg, anchor) for item in obj]
    if isinstance(obj, str):
        return reg.scrub_text(obj, anchor)
    return obj


def _transform_obj(
    obj: Any,
    reg: _TokenRegistry,
    anchor: Decimal,
    *,
    key_hint: str = "",
) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            kl = k.lower()
            k_out = reg.register(k, "EIN") if re.fullmatch(r"\d{9}", str(k)) else reg.scrub_text(str(k), anchor)
            if kl in ("ein", "auditee_ein", "paying_ein", "related_ein", "spons_dfe_ein", "crosswalk_ein"):
                out[k_out] = reg.register(str(v), "EIN") if v else None
            elif kl in ("c3_eins", "eins", "related_eins") and isinstance(v, list):
                out[k_out] = [reg.register(str(item), "EIN") for item in v if item]
            elif kl in ("uei", "prime_uei", "subawardee_uei", "sub_uei", "recipient_uei"):
                out[k_out] = reg.register(str(v), "UEI") if v else None
            elif kl in ("iati_org_ref", "reporting_org_canon_ref", "receiver_org_canon_ref", "provider_org_canon_ref", "publisher_slug"):
                out[k_out] = reg.register(str(v), "PIO_ID") if v else None
            elif kl in ("cage", "duns", "canonical_entity_id", "object_id", "ack_id"):
                out[k_out] = reg.register(str(v), "ID") if v else None
            elif kl in ("entity_id", "sos_entity_id", "charter_id", "dos_id", "dos_filing_id", "filing_id", "fei_ein"):
                out[k_out] = reg.register(str(v), "SOS_ID") if v else None
            elif kl in (
                "org_name",
                "legal_name",
                "sam_legal_name",
                "crosswalk_name",
                "display_name",
                "filer_name",
                "related_org_name",
                "contractor_name",
                "vendor_name",
                "entity_name",
                "entity_name_norm",
                "sponsor_name",
                "sponsor_name_norm",
                "recipient",
                "recipient_name",
                "prime_name",
                "subawardee_name",
                "receiver_org_name",
                "provider_org_name",
                "dest_org_names",
                "sub_name",
            ):
                out[k_out] = reg.register(str(v), "ORG") if v else None
            elif kl in ("plan_name",):
                out[k_out] = reg.register(str(v), "PLAN_5500") if v else None
            elif kl in ("provider_name", "provider_name_norm"):
                out[k_out] = reg.register(str(v), "PROVIDER") if v else None
            elif kl in ("interested_person", "registered_agent_name", "registered_agent_name_norm"):
                if not v:
                    out[k_out] = None
                else:
                    s_v = str(v)
                    pref = "ORG" if _CORP_ENTITY_HINT_RE.search(s_v) else "OFFICER"
                    out[k_out] = reg.register(s_v, pref)
            elif kl in (
                "person_name",
                "person_name_norm",
                "ngo_officer_name",
                "state_officer_name",
                "person_or_agent_name",
                "person_or_agent_name_norm",
                "politician_name",
                "lobbyist_name",
            ):
                out[k_out] = reg.register(str(v), "OFFICER") if v else None
            elif kl in ("agency_name", "committee_name"):
                out[k_out] = reg.register(str(v), "AGENCY") if v else None
            elif kl in ("party", "political_party"):
                out[k_out] = "[REDACTED_PARTY]" if v else None
            elif kl in (
                "phy_addr_norm",
                "phy_line1",
                "phy_address_1",
                "phy_city",
                "phy_zip5",
                "zip5",
                "off_zip5",
                "cluster_slug",
                "addr_norm",
                "address_line1",
                "city",
                "mail_address",
                "registered_agent_addr_norm",
            ):
                out[k_out] = reg.register(str(v), "LOC") if v else None
            elif kl in (
                "award_identifier",
                "raw_award_identifier",
                "root_idv",
                "generated_unique_award_id",
                "parent_award_key",
                "piid",
                "fain",
                "iati_identifier",
                "subaward_number",
                "prime_award_unique_key",
            ):
                out[k_out] = reg.register(str(v), "AWARD") if v else None
            elif kl in ("xml_local_path", "local_path", "relative_path", "url", "entity_url"):
                out[k_out] = "[REDACTED_PATH]"
            else:
                out[k_out] = _transform_obj(v, reg, anchor, key_hint=k)
        return out
    if isinstance(obj, list):
        return [_transform_obj(item, reg, anchor, key_hint=key_hint) for item in obj]
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        kl_h = key_hint.lower()
        if kl_h.endswith(("_index_100", "_idx100", "_pct", "_ratio", "_count", "_cnt", "_years", "_year", "_power10", "_diff")):
            return obj
        if _MONETARY_KEY_RE.search(key_hint):
            return scale_decimal_to_index100(obj, anchor)
        return obj
    if isinstance(obj, str):
        s_strip = obj.strip()
        if s_strip.startswith("{") and s_strip.endswith("}"):
            try:
                nested = json.loads(s_strip)
                if isinstance(nested, dict):
                    return _transform_obj(nested, reg, anchor, key_hint=key_hint)
            except json.JSONDecodeError:
                pass
        return reg.scrub_text(obj, anchor)
    return obj


def assert_zero_leakage(blind_dir: Path, forbidden_literals: list[str]) -> None:
    """Hard CI/runtime guard: refuse dispatch if any forbidden literal or REPO_ROOT path survives."""
    leaks: list[str] = []
    repo_str = str(REPO_ROOT)
    checked = [s.strip() for s in forbidden_literals if s and len(s.strip()) >= 5]
    for fp in sorted(blind_dir.rglob("*")):
        if not fp.is_file():
            continue
        text = fp.read_text(encoding="utf-8", errors="ignore")
        low = text.lower()
        if repo_str.lower() in low:
            leaks.append(f"{fp.name}:REPO_ROOT")
        for lit in checked:
            if lit.lower() in low:
                leaks.append(f"{fp.name}:{lit[:24]}")
        if _RAW_LARGE_USD_IN_STR_RE.search(text):
            leaks.append(f"{fp.name}:UNSCALED_RAW_USD_LITERAL")
        if _PROSE_MAGNITUDE_WORD_RE.search(text) or _PROSE_MAGNITUDE_SUFFIX_RE.search(text):
            leaks.append(f"{fp.name}:UNSCALED_PROSE_MAGNITUDE")
        if _SOS_CHARTER_ID_RE.search(text):
            leaks.append(f"{fp.name}:UNSCRUBBED_SOS_CHARTER_ID")
        if _FEC_LEAK_RE.search(text):
            leaks.append(f"{fp.name}:FORBIDDEN_FEC_RECORD_LEAK")
    if leaks:
        raise BlindingLeakageError(f"Blinding leakage guard failed ({len(leaks)} hits): {leaks[:8]}")


def blind_suspect_packet(
    canonical_manifest_path: Path,
    *,
    anchor_usd: Decimal,
    anchor_label: str,
    statistical_prior: StatisticalPrior,
    sensitive_literals: list[str] | None = None,
    blind_stage_root: Path = BLIND_STAGE_DIR,
    private_maps_root: Path = PRIVATE_MAPS_DIR,
) -> tuple[Path, Path]:
    """Create an isolated double-blind `Index = 100.00` packet directory and local-only `token_map.json`."""
    if anchor_usd > 0 and anchor_usd < Decimal("5000000.00") and statistical_prior.rounding_1k_in_index_units is None:
        statistical_prior = statistical_prior.model_copy(
            update={"rounding_1k_in_index_units": round(1000.0 * 100.0 / float(anchor_usd), 4)}
        )
    raw_manifest = json.loads(canonical_manifest_path.read_text(encoding="utf-8"))
    canonical_packet_id = str(raw_manifest["packet_id"])
    blind_packet_id = str(uuid.uuid4())

    reg = _TokenRegistry()
    for lit in sensitive_literals or []:
        if lit and len(lit.strip()) >= 4:
            reg.register(lit, "ENTITY")

    blind_dir = blind_stage_root / blind_packet_id
    blind_dir.mkdir(parents=True, exist_ok=True)
    private_maps_root.mkdir(parents=True, exist_ok=True)

    blind_artifacts: list[PacketArtifactRef] = []
    artifact_hash_map: dict[str, dict[str, str]] = {}

    art_idx = 0
    for art in raw_manifest.get("artifacts", []):
        role = str(art.get("role") or "artifact")
        # Exclude raw .sql queries and raw ProPublica API JSONs from blind stage!
        if role in ("reproducible_duckdb_query", "propublica_nonprofit_api_json"):
            continue
        rel = art["relative_path"]
        src_p = REPO_ROOT / rel if not Path(rel).is_absolute() else Path(rel)
        if not src_p.exists():
            src_p = canonical_manifest_path.parent / rel
        if not src_p.exists():
            continue

        art_idx += 1
        raw_text = src_p.read_text(encoding="utf-8", errors="ignore")
        if src_p.suffix.lower() == ".json":
            parsed = json.loads(raw_text)
            blinded_obj = _scrub_strings_pass2(_transform_obj(parsed, reg, anchor_usd), reg, anchor_usd)
            blind_bytes = (json.dumps(blinded_obj, indent=2) + "\n").encode("utf-8")
            ext = ".json"
            mtype = "application/json"
        else:
            blind_bytes = reg.scrub_text(raw_text, anchor_usd).encode("utf-8")
            ext = ".txt"
            mtype = "text/plain"

        blind_name = f"artifact_{art_idx:02d}{ext}"
        (blind_dir / blind_name).write_bytes(blind_bytes)
        b_sha = _sha256_bytes(blind_bytes)
        artifact_hash_map[b_sha] = {
            "canonical_sha256": str(art["sha256"]),
            "canonical_relative_path": rel,
            "role": role,
        }
        blind_artifacts.append(
            PacketArtifactRef(
                relative_path=blind_name,
                sha256=b_sha,
                media_type=mtype,
                role=role,
            )
        )

    # SuspectPacketManifest requires min_length=2 artifacts; emit a structured blinding methodology card as artifact #2 if needed
    if len(blind_artifacts) < 2:
        card = {
            "protocol": "DOUBLE_BLIND_COMMON_SIZE_100",
            "index_anchor_label": anchor_label,
            "statistical_prior": statistical_prior.model_dump(),
        }
        c_bytes = (json.dumps(card, indent=2) + "\n").encode("utf-8")
        c_name = "blinding_protocol_card.json"
        (blind_dir / c_name).write_bytes(c_bytes)
        c_sha = _sha256_bytes(c_bytes)
        artifact_hash_map[c_sha] = {
            "canonical_sha256": c_sha,
            "canonical_relative_path": c_name,
            "role": "blinding_protocol_card",
        }
        blind_artifacts.append(
            PacketArtifactRef(
                relative_path=c_name,
                sha256=c_sha,
                media_type="application/json",
                role="blinding_protocol_card",
            )
        )

    blinded_slice = _transform_obj(raw_manifest.get("ledger_slice") or {}, reg, anchor_usd)
    blind_manifest = SuspectPacketManifest(
        packet_id=blind_packet_id,
        detector_id=str(raw_manifest["detector_id"]),
        canonical_entity_id=None,
        award_identifier=f"BLIND_CASE_{blind_packet_id[:8].upper()}",
        constant_dollars=Decimal("100.00"),
        ledger_slice=blinded_slice,
        artifacts=blind_artifacts[:8],
        packet_mode="BLIND_COMMON_SIZE_100",
        index_anchor_label=anchor_label,
        statistical_prior=statistical_prior,
    )
    blind_manifest_path = blind_dir / "blind_manifest.json"
    blind_manifest_path.write_text(blind_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # Automated zero-leakage gate BEFORE returning
    all_forbidden = list(sensitive_literals or []) + list(reg.reverse.values())
    assert_zero_leakage(blind_dir, all_forbidden)

    token_map = {
        "canonical_packet_id": canonical_packet_id,
        "blind_packet_id": blind_packet_id,
        "anchor_usd_D0": str(anchor_usd),
        "index_anchor_label": anchor_label,
        "reverse_tokens": reg.reverse,
        "artifact_hash_map": artifact_hash_map,
    }
    token_map_path = private_maps_root / f"{canonical_packet_id}.token_map.json"
    token_map_path.write_text(json.dumps(token_map, indent=2) + "\n", encoding="utf-8")
    return blind_manifest_path, token_map_path


def blind_cluster_packet(
    canonical_manifest_path: Path,
    *,
    cluster_anchor_usd: Decimal,
    cluster_members: list[dict[str, Any]],
    anchor_label: str = "COMBINED_CLUSTER_MEAN_ANNUAL_EXPENSE_OR_OUTLAY = 100.00",
    statistical_prior: StatisticalPrior,
    plan_5500_names: list[str] | None = None,
    officer_names: list[str] | None = None,
    sensitive_literals: list[str] | None = None,
    blind_stage_root: Path = BLIND_STAGE_DIR,
    private_maps_root: Path = PRIVATE_MAPS_DIR,
) -> tuple[Path, Path]:
    """Create a multi-entity `BLIND_CLUSTER_100` packet using ONE shared cluster-wide scalar `D_0`.

    Assigns typed opaque tokens across all tabs (`ORG_C3_01..k`, `ORG_FP_01..m`, `ORG_OTHER_01..q`,
    `PLAN_5500_01..p`, `OFFICER_01..n`) so cross-entity Part VII-B, Schedule L, Schedule R, FSRS `d10b`,
    and DOL Form 5500 flows reconcile across tabs at `<= 0.01` with zero raw USD or entity-name leakage.
    """
    if cluster_anchor_usd <= 0:
        raise ValueError(f"Cluster anchor must be positive, got {cluster_anchor_usd}")

    if cluster_anchor_usd < Decimal("5000000.00") and statistical_prior.rounding_1k_in_index_units is None:
        statistical_prior = statistical_prior.model_copy(
            update={"rounding_1k_in_index_units": round(1000.0 * 100.0 / float(cluster_anchor_usd), 4)}
        )

    raw_manifest = json.loads(canonical_manifest_path.read_text(encoding="utf-8"))
    canonical_packet_id = str(raw_manifest["packet_id"])
    blind_packet_id = str(uuid.uuid4())

    reg = _TokenRegistry()
    extra_forbidden: list[str] = []

    c3_idx = 0
    fp_idx = 0
    other_idx = 0
    cluster_role_legend: list[dict[str, str]] = []

    for m in cluster_members:
        eclass = str(m.get("entity_class") or "UNCLASSIFIED").upper()
        if eclass == "US_501C3":
            c3_idx += 1
            org_tok = f"ORG_C3_{c3_idx:02d}"
            ein_tok = f"EIN_C3_{c3_idx:02d}"
            uei_tok = f"UEI_C3_{c3_idx:02d}"
        elif eclass == "FOR_PROFIT":
            fp_idx += 1
            org_tok = f"ORG_FP_{fp_idx:02d}"
            ein_tok = f"EIN_FP_{fp_idx:02d}"
            uei_tok = f"UEI_FP_{fp_idx:02d}"
        else:
            other_idx += 1
            org_tok = f"ORG_OTHER_{other_idx:02d}"
            ein_tok = f"EIN_OTHER_{other_idx:02d}"
            uei_tok = f"UEI_OTHER_{other_idx:02d}"

        primary_name = str(m.get("sam_legal_name") or m.get("legal_name") or m.get("crosswalk_name") or "").strip()
        if primary_name:
            reg.register_explicit(primary_name, org_tok, primary=True)
            extra_forbidden.append(primary_name)
            base_nm = _strip_corp_suffixes(primary_name)
            if len(base_nm) >= 5 and base_nm.upper() != primary_name.upper():
                reg.register_explicit(base_nm, org_tok, primary=False)
                extra_forbidden.append(base_nm)
        for alias_k in ("crosswalk_name", "legal_name", "sam_legal_name"):
            al = str(m.get(alias_k) or "").strip()
            if al:
                reg.register_explicit(al, org_tok, primary=False)
                extra_forbidden.append(al)
                al_base = _strip_corp_suffixes(al)
                if len(al_base) >= 5:
                    reg.register_explicit(al_base, org_tok, primary=False)
                    extra_forbidden.append(al_base)
        for extra_al in m.get("aliases") or []:
            al = str(extra_al or "").strip()
            if len(al) >= 4:
                reg.register_explicit(al, org_tok, primary=False)
                if len(al) >= 5:
                    extra_forbidden.append(al)

        ein_raw = re.sub(r"[^0-9]", "", str(m.get("ein") or m.get("crosswalk_ein") or ""))
        if len(ein_raw) == 9:
            dashed = f"{ein_raw[:2]}-{ein_raw[2:]}"
            reg.register_explicit(ein_raw, ein_tok, primary=True)
            reg.register_explicit(dashed, ein_tok, primary=False)
            extra_forbidden.extend([ein_raw, dashed])

        uei_raw = str(m.get("uei") or "").strip().upper()
        if uei_raw:
            reg.register_explicit(uei_raw, uei_tok, primary=True)
            extra_forbidden.append(uei_raw)

        cluster_role_legend.append(
            {
                "org_token": org_tok,
                "entity_class": eclass,
                "uei_token": uei_tok if uei_raw else "",
                "ein_token": ein_tok if len(ein_raw) == 9 else "",
            }
        )

    for p_idx, pname in enumerate(dict.fromkeys(p.strip() for p in (plan_5500_names or []) if p and p.strip()), start=1):
        ptok = f"PLAN_5500_{p_idx:02d}"
        reg.register_explicit(pname, ptok, primary=True)
        extra_forbidden.append(pname)

    for o_idx, oname in enumerate(dict.fromkeys(o.strip() for o in (officer_names or []) if o and o.strip()), start=1):
        otok = f"OFFICER_{o_idx:02d}"
        reg.register_explicit(oname, otok, primary=True)
        extra_forbidden.append(oname)

    for lit in sensitive_literals or []:
        if lit and len(lit.strip()) >= 4:
            reg.register(lit, "LOC" if "|" in lit else "ENTITY")
            extra_forbidden.append(lit.strip())

    blind_dir = blind_stage_root / blind_packet_id
    blind_dir.mkdir(parents=True, exist_ok=True)
    private_maps_root.mkdir(parents=True, exist_ok=True)

    blind_artifacts: list[PacketArtifactRef] = []
    artifact_hash_map: dict[str, dict[str, str]] = {}

    art_idx = 0
    for art in raw_manifest.get("artifacts", []):
        role = str(art.get("role") or "artifact")
        if role in ("reproducible_duckdb_query", "propublica_nonprofit_api_json"):
            continue
        rel = art["relative_path"]
        src_p = REPO_ROOT / rel if not Path(rel).is_absolute() else Path(rel)
        if not src_p.exists():
            src_p = canonical_manifest_path.parent / rel
        if not src_p.exists():
            continue

        art_idx += 1
        raw_text = src_p.read_text(encoding="utf-8", errors="ignore")
        if src_p.suffix.lower() == ".json":
            parsed = json.loads(raw_text)
            blinded_obj = _scrub_strings_pass2(_transform_obj(parsed, reg, cluster_anchor_usd), reg, cluster_anchor_usd)
            blind_bytes = (json.dumps(blinded_obj, indent=2) + "\n").encode("utf-8")
            ext = ".json"
            mtype = "application/json"
        else:
            blind_bytes = reg.scrub_text(raw_text, cluster_anchor_usd).encode("utf-8")
            ext = ".txt"
            mtype = "text/plain"

        blind_name = f"artifact_{art_idx:02d}{ext}"
        (blind_dir / blind_name).write_bytes(blind_bytes)
        b_sha = _sha256_bytes(blind_bytes)
        artifact_hash_map[b_sha] = {
            "canonical_sha256": str(art["sha256"]),
            "canonical_relative_path": rel,
            "role": role,
        }
        blind_artifacts.append(
            PacketArtifactRef(
                relative_path=blind_name,
                sha256=b_sha,
                media_type=mtype,
                role=role,
            )
        )

    # Always emit a structured cluster blinding protocol card (ensures >= 2 artifacts & explicit shared-scalar legend)
    card = {
        "protocol": "BLIND_CLUSTER_100",
        "shared_cluster_scalar_rule": (
            "EVERY entity, schedule, federal award, Part VII-B payment, Schedule L/R transaction, "
            "FSRS same-roof sub-award, and DOL Form 5500 metric in this cluster is divided by ONE "
            "identical cluster-wide anchor (Index = 100.00) so cross-entity flows reconcile across tabs <= 0.01."
        ),
        "index_anchor_label": anchor_label,
        "cluster_entity_tokens": cluster_role_legend,
        "statistical_prior": statistical_prior.model_dump(),
    }
    c_bytes = (json.dumps(card, indent=2) + "\n").encode("utf-8")
    c_name = "blinding_protocol_card.json"
    (blind_dir / c_name).write_bytes(c_bytes)
    c_sha = _sha256_bytes(c_bytes)
    artifact_hash_map[c_sha] = {
        "canonical_sha256": c_sha,
        "canonical_relative_path": c_name,
        "role": "blinding_protocol_card",
    }
    blind_artifacts.append(
        PacketArtifactRef(
            relative_path=c_name,
            sha256=c_sha,
            media_type="application/json",
            role="blinding_protocol_card",
        )
    )

    blinded_slice = _transform_obj(raw_manifest.get("ledger_slice") or {}, reg, cluster_anchor_usd)
    blind_manifest = SuspectPacketManifest(
        packet_id=blind_packet_id,
        detector_id=str(raw_manifest["detector_id"]),
        canonical_entity_id=None,
        award_identifier=f"BLIND_CLUSTER_{blind_packet_id[:8].upper()}",
        constant_dollars=Decimal("100.00"),
        ledger_slice=blinded_slice,
        artifacts=blind_artifacts[:8],
        packet_mode="BLIND_CLUSTER_100",
        index_anchor_label=anchor_label,
        statistical_prior=statistical_prior,
    )
    blind_manifest_path = blind_dir / "blind_manifest.json"
    blind_manifest_path.write_text(blind_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # Hard zero-leakage gate BEFORE returning!
    all_forbidden = list(dict.fromkeys(extra_forbidden + list(reg.reverse.values())))
    assert_zero_leakage(blind_dir, all_forbidden)

    token_map = {
        "canonical_packet_id": canonical_packet_id,
        "blind_packet_id": blind_packet_id,
        "packet_mode": "BLIND_CLUSTER_100",
        "anchor_usd_D0": str(cluster_anchor_usd),
        "index_anchor_label": anchor_label,
        "cluster_entity_tokens": cluster_role_legend,
        "reverse_tokens": reg.reverse,
        "artifact_hash_map": artifact_hash_map,
    }
    token_map_path = private_maps_root / f"{canonical_packet_id}.token_map.json"
    token_map_path.write_text(json.dumps(token_map, indent=2) + "\n", encoding="utf-8")
    return blind_manifest_path, token_map_path


def _unmask_text(text: str, reverse_tokens: dict[str, str]) -> str:
    out = text
    for tok in sorted(reverse_tokens.keys(), key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(tok)}\b", reverse_tokens[tok], out)
    return out


def rehydrate_locked_verdicts(
    blind_verdicts: list[VerdictJSON],
    token_map_path: Path,
) -> list[dict[str, Any]]:
    """Unmask locked blind `INDEX_100` verdicts back to exact USD and canonical SHA-256 provenance."""
    tmap = json.loads(token_map_path.read_text(encoding="utf-8"))
    anchor = Decimal(str(tmap["anchor_usd_D0"]))
    rev: dict[str, str] = tmap["reverse_tokens"]
    hmap: dict[str, dict[str, str]] = tmap["artifact_hash_map"]
    canon_pid = str(tmap["canonical_packet_id"])

    rehydrated: list[dict[str, Any]] = []
    for v in blind_verdicts:
        inflow_usd = (v.recomputed_inflow_usd * anchor / Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        outflow_usd = (v.recomputed_outflow_usd * anchor / Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        delta_usd = inflow_usd - outflow_usd

        unmasked_cites: list[dict[str, Any]] = []
        for c in v.citations:
            h_entry = hmap.get(c.artifact_sha256, {})
            canon_sha = h_entry.get("canonical_sha256", c.artifact_sha256)
            unmasked_cites.append(
                {
                    **DocumentCitation(
                        source_type=c.source_type,
                        locator=_unmask_text(c.locator, rev),
                        artifact_sha256=canon_sha,
                        excerpt=_unmask_text(c.excerpt, rev),
                    ).model_dump(),
                    "blind_artifact_sha256": c.artifact_sha256,
                }
            )

        rehydrated.append(
            {
                "canonical_packet_id": canon_pid,
                "blind_packet_id": v.packet_id,
                "lab_channel": v.lab_channel,
                "round_number": v.round_number,
                "verdict_label": v.verdict_label,
                "blind_index_100_math": {
                    "inflow_idx": str(v.recomputed_inflow_usd),
                    "outflow_idx": str(v.recomputed_outflow_usd),
                    "delta_idx": str(v.recomputed_delta_usd),
                    "arithmetic_consistent": v.arithmetic_is_consistent(),
                },
                "rehydrated_usd_math": {
                    "anchor_usd_D0": str(anchor),
                    "inflow_usd": str(inflow_usd),
                    "outflow_usd": str(outflow_usd),
                    "delta_usd": str(delta_usd),
                },
                "entity_identity_confidence": v.entity_identity_confidence,
                "citations": unmasked_cites,
                "summary_note_unmasked": _unmask_text(v.summary_note, rev),
            }
        )
    return rehydrated
