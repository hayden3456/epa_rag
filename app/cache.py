from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CACHE_DIR = Path(os.environ.get("CACHE_DIR", "./cache"))


def _safe_key(key: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in key)


def _cache_path(cache_key: str) -> Path:
    return CACHE_DIR / f"{_safe_key(cache_key)}.json"


def load_cached(cache_key: str) -> Any | None:
    """Return a cached ILGS Document, or None if not cached."""
    path = _cache_path(cache_key)
    if not path.exists():
        return None
    try:
        from isaacus.types.ilgs.v1.document import Document

        with path.open() as f:
            data = json.load(f)
        return Document.model_validate(data)
    except Exception as exc:
        logger.warning("Cache load failed for %s: %s", cache_key, exc)
        return None


def save_cached(cache_key: str, document: Any) -> None:
    """Persist an ILGS Document to the disk cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_key)
    try:
        with path.open("w") as f:
            json.dump(document.model_dump(mode="json"), f)
    except Exception as exc:
        logger.warning("Cache save failed for %s: %s", cache_key, exc)
