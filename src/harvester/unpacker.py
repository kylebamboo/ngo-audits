"""Zero-token content-addressed artifact store and .pptx / .xlsx ZIP/XML unpacker."""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lxml import etree

from common.config import ARTIFACTS_DIR


@dataclass(frozen=True)
class StoredArtifact:
    """Content-addressed artifact stored under data/artifacts/<sha256[:2]>/<sha256><ext>."""

    sha256: str
    local_path: Path
    byte_size: int


def store_artifact_bytes(
    payload: bytes,
    *,
    extension: str = ".bin",
    artifacts_root: Path | None = None,
) -> StoredArtifact:
    """Atomically store bytes content-addressed by SHA-256."""
    root = artifacts_root or ARTIFACTS_DIR
    digest = hashlib.sha256(payload).hexdigest()
    ext = extension if extension.startswith(".") else f".{extension}"
    dest = root / digest[:2] / f"{digest}{ext}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(dest)
    return StoredArtifact(sha256=digest, local_path=dest, byte_size=len(payload))


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _extract_xml_texts(xml_bytes: bytes, text_tags: tuple[str, ...] = ("t",)) -> list[str]:
    root = etree.fromstring(xml_bytes)
    out: list[str] = []
    for el in root.iter():
        if _local(el.tag) in text_tags and el.text:
            val = el.text.strip()
            if val:
                out.append(val)
    return out


def unpack_xlsx_bytes(xlsx_bytes: bytes) -> dict[str, list[list[str]]]:
    """Zero-token stdlib+lxml .xlsx workbook extractor returning {sheet_name: rows}."""
    sheets: dict[str, list[list[str]]] = {}
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as zf:
        names = set(zf.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = etree.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root:
                if _local(si.tag) == "si":
                    parts = [el.text for el in si.iter() if _local(el.tag) == "t" and el.text]
                    shared_strings.append("".join(parts))

        sheet_files = sorted(
            n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        for sf in sheet_files:
            s_root = etree.fromstring(zf.read(sf))
            rows: list[list[str]] = []
            for row_el in s_root.iter():
                if _local(row_el.tag) != "row":
                    continue
                row_vals: list[str] = []
                for cell in row_el:
                    if _local(cell.tag) != "c":
                        continue
                    ctype = cell.attrib.get("t", "")
                    val_str = ""
                    if ctype == "inlineStr":
                        val_str = "".join(
                            el.text for el in cell.iter() if _local(el.tag) == "t" and el.text
                        )
                    else:
                        v_el = next((ch for ch in cell if _local(ch.tag) == "v"), None)
                        if v_el is not None and v_el.text is not None:
                            if ctype == "s":
                                idx = int(v_el.text)
                                val_str = shared_strings[idx] if 0 <= idx < len(shared_strings) else ""
                            else:
                                val_str = v_el.text
                    row_vals.append(val_str)
                if any(v != "" for v in row_vals):
                    rows.append(row_vals)
            sheets[Path(sf).stem] = rows
    return sheets


def unpack_pptx_bytes(pptx_bytes: bytes) -> dict[str, Any]:
    """Zero-token .pptx unpacker: slide text, ppt/notesSlides/ speaker notes, and ppt/embeddings/*.xlsx."""
    slides: dict[str, list[str]] = {}
    notes_slides: dict[str, list[str]] = {}
    embedded_workbooks: dict[str, dict[str, list[list[str]]]] = {}

    with zipfile.ZipFile(io.BytesIO(pptx_bytes)) as zf:
        for name in sorted(zf.namelist()):
            if name.startswith("ppt/slides/slide") and name.endswith(".xml"):
                slides[Path(name).stem] = _extract_xml_texts(zf.read(name), ("t",))
            elif name.startswith("ppt/notesSlides/notesSlide") and name.endswith(".xml"):
                notes_slides[Path(name).stem] = _extract_xml_texts(zf.read(name), ("t",))
            elif name.startswith("ppt/embeddings/") and name.lower().endswith(".xlsx"):
                embedded_workbooks[Path(name).name] = unpack_xlsx_bytes(zf.read(name))

    return {
        "slides": slides,
        "notes_slides": notes_slides,
        "embedded_workbooks": embedded_workbooks,
    }


def unpack_artifact_file(path: Path) -> dict[str, Any]:
    """Dispatch zero-token unpacking based on file extension (.pptx or .xlsx)."""
    ext = path.suffix.lower()
    raw = path.read_bytes()
    if ext == ".pptx":
        return unpack_pptx_bytes(raw)
    if ext == ".xlsx":
        return {"workbooks": unpack_xlsx_bytes(raw)}
    raise ValueError(f"Unsupported unpacker extension: {ext}")
