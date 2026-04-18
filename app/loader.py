from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_TEXT_COLS = ["text", "content", "body", "provision_text", "section_text", "full_text"]
_PART_COLS = ["part", "part_number", "cfr_part", "part_num"]
_SUBPART_COLS = ["subpart", "subpart_letter", "subpart_name"]
_SECTION_COLS = [
    "section",
    "section_number",
    "cfr_section",
    "identifier",
    "citation",
    "section_id",
]
_HEADING_COLS = [
    "heading",
    "title",
    "subject",
    "section_title",
    "name",
    "section_heading",
    "header",
]


def load_title40() -> list[dict[str, Any]]:
    """Load the hjconstas/title40 HuggingFace dataset and return parsed document dicts."""
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library not installed — run: pip install datasets")
        return []

    logger.info("Loading hjconstas/title40 from HuggingFace…")
    try:
        ds = load_dataset("hjconstas/title40")
    except Exception as exc:
        logger.error("Failed to load dataset: %s", exc)
        return []

    # Flatten all splits into a single list of row dicts
    rows: list[dict] = []
    if isinstance(ds, dict):
        for split_name, split in ds.items():
            logger.info("  Split '%s': %d rows, columns: %s", split_name, len(split), split.column_names)
            rows.extend(dict(row) for row in split)
    else:
        logger.info("  %d rows, columns: %s", len(ds), ds.column_names)
        rows.extend(dict(row) for row in ds)

    if not rows:
        logger.warning("Dataset is empty")
        return []

    columns = list(rows[0].keys())
    logger.info("Parsing %d rows with columns: %s", len(rows), columns)

    docs = [d for row in rows if (d := _parse_row(row, columns)) is not None]
    logger.info("Parsed %d valid documents from Title 40 dataset", len(docs))
    return docs


def _find_col(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in columns}
    for candidate in candidates:
        if candidate in lower_map:
            return lower_map[candidate]
    return None


def _parse_row(row: dict, columns: list[str]) -> dict[str, Any] | None:
    # ── Text ──────────────────────────────────────────────────────────────────
    text_col = _find_col(columns, _TEXT_COLS)
    text = str(row.get(text_col) or "").strip() if text_col else ""

    if not text:
        # Fallback: join all non-metadata string values
        meta_cols = {
            _find_col(columns, _PART_COLS),
            _find_col(columns, _SUBPART_COLS),
            _find_col(columns, _SECTION_COLS),
            _find_col(columns, _HEADING_COLS),
        } - {None}
        text = " ".join(
            str(row[c])
            for c in columns
            if isinstance(row.get(c), str) and c not in meta_cols
        ).strip()

    if not text or len(text) < 20:
        return None

    # ── Metadata ──────────────────────────────────────────────────────────────
    metadata: dict[str, Any] = {}
    used_cols: set[str | None] = {text_col}

    for meta_key, candidates in [
        ("part", _PART_COLS),
        ("subpart", _SUBPART_COLS),
        ("section", _SECTION_COLS),
        ("heading", _HEADING_COLS),
    ]:
        col = _find_col(columns, candidates)
        used_cols.add(col)
        if col:
            val = str(row.get(col) or "").strip()
            if val:
                metadata[meta_key] = val

    # Additional scalar columns as extra metadata
    for col in columns:
        if col not in used_cols:
            val = row.get(col)
            if val is not None and isinstance(val, (str, int, float, bool)):
                metadata[col] = str(val)

    # ── Display name ──────────────────────────────────────────────────────────
    parts: list[str] = []
    if metadata.get("section"):
        parts.append(f"§{metadata['section']}")
    elif metadata.get("part"):
        parts.append(f"Part {metadata['part']}")
    if metadata.get("heading"):
        parts.append(metadata["heading"][:60])
    file_name = " — ".join(parts) if parts else text[:60]

    cache_key = metadata.get("section") or metadata.get("part") or file_name

    return {
        "file_name": file_name,
        "text": text,
        "metadata": metadata,
        "cache_key": cache_key,
    }
