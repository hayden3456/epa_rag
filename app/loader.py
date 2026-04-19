"""Stream hjconstas/title40 and reassemble individual text lines into complete
CFR sections.  The dataset has a single `text` column with ~4.3 M short rows
(each 0-297 chars) that represent the raw line-by-line text of Title 40 CFR.
We detect PART / Subpart / § header lines and accumulate everything in between
into one document per section.
"""
from __future__ import annotations

import os
import re
import logging
from typing import Any, Iterator

logger = logging.getLogger(__name__)

MAX_SECTIONS: int = int(os.environ.get("MAX_SECTIONS", "300"))
PARTS_FILTER_RAW: str = os.environ.get("PARTS_FILTER", "")

# CFR header patterns
_PART_RE    = re.compile(r'^\s*PART\s+(\d+)\s*[\u2014\-]\s*(.*)',    re.IGNORECASE)
_SUBPART_RE = re.compile(r'^\s*Subpart\s+([A-Z]+)\s*[\u2014\-]\s*(.*)', re.IGNORECASE)
_SECTION_RE = re.compile(r'^\s*\u00a7\s*([\d]+\.[\w\-\.]+)\s+(.*)')


def load_title40() -> list[dict[str, Any]]:
    """Return parsed CFR section dicts ready for enrichment."""
    try:
        from datasets import load_dataset  # type: ignore[import]
    except ImportError:
        logger.error("datasets library not installed \u2014 run: pip install datasets")
        return []

    parts_filter: set[str] = {
        p.strip() for p in PARTS_FILTER_RAW.split(",") if p.strip()
    }
    logger.info(
        "Streaming hjconstas/title40 — MAX_SECTIONS=%d%s",
        MAX_SECTIONS,
        f", PARTS_FILTER={PARTS_FILTER_RAW}" if parts_filter else "",
    )

    try:
        ds = load_dataset("hjconstas/title40", split="train", streaming=True)
    except Exception as exc:
        logger.error("Failed to load dataset: %s", exc)
        return []

    docs = list(_parse_sections(ds, max_sections=MAX_SECTIONS, parts_filter=parts_filter))
    logger.info("Parsed %d CFR sections from Title 40 dataset", len(docs))
    return docs


def _emit(
    cur_part: str,
    cur_sub: str,
    cur_sec: str,
    cur_head: str,
    lines: list[str],
    parts_filter: set[str],
) -> dict[str, Any] | None:
    """Assemble accumulated lines into a document dict, or None if too short."""
    if not cur_sec:
        return None
    if parts_filter and cur_part not in parts_filter:
        return None

    # Join lines, collapse whitespace
    raw = " ".join(lines).strip()
    raw = re.sub(r"\s{2,}", " ", raw)
    if len(raw) < 40:
        return None

    meta: dict[str, Any] = {}
    if cur_part: meta["part"]    = cur_part
    if cur_sub:  meta["subpart"] = cur_sub
    if cur_sec:  meta["section"] = cur_sec
    if cur_head: meta["heading"] = cur_head[:120]

    label_parts: list[str] = []
    if cur_sec:   label_parts.append(f"\u00a7{cur_sec}")
    elif cur_part: label_parts.append(f"Part {cur_part}")
    if cur_head:  label_parts.append(cur_head[:60])
    file_name = " \u2014 ".join(label_parts) if label_parts else raw[:60]

    safe_key = re.sub(r"[^\w\.\-]", "_", f"cfr_{cur_sec}_{cur_head[:20]}")
    return {
        "file_name": file_name,
        "text": raw,
        "metadata": meta,
        "cache_key": safe_key,
    }


def _parse_sections(
    stream: Any,
    max_sections: int,
    parts_filter: set[str],
) -> Iterator[dict[str, Any]]:
    cur_part = cur_sub = cur_sec = cur_head = ""
    lines: list[str] = []
    count = 0

    for row in stream:
        line = (row.get("text") or "").strip()
        if not line:
            continue

        m_part = _PART_RE.match(line)
        m_sub  = _SUBPART_RE.match(line)
        m_sec  = _SECTION_RE.match(line)

        if m_part:
            # Flush any pending section before resetting part context
            if cur_sec and lines:
                doc = _emit(cur_part, cur_sub, cur_sec, cur_head, lines, parts_filter)
                if doc:
                    yield doc
                    count += 1
                    if count >= max_sections:
                        return
            cur_part = m_part.group(1).strip()
            cur_sub = cur_sec = ""
            cur_head = m_part.group(2).strip()
            lines = []

        elif m_sub:
            cur_sub = m_sub.group(1).strip()

        elif m_sec:
            # Flush previous section
            if cur_sec and lines:
                doc = _emit(cur_part, cur_sub, cur_sec, cur_head, lines, parts_filter)
                if doc:
                    yield doc
                    count += 1
                    if count >= max_sections:
                        return
            cur_sec  = m_sec.group(1).strip()
            cur_head = m_sec.group(2).strip().rstrip(".")
            lines    = [line]

        else:
            lines.append(line)

    # Emit the final section
    if cur_sec and lines and count < max_sections:
        doc = _emit(cur_part, cur_sub, cur_sec, cur_head, lines, parts_filter)
        if doc:
            yield doc
