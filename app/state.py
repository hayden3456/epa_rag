from __future__ import annotations

import threading
import uuid
from typing import Any


class AppState:
    """Thread-safe in-memory document store."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._docs: dict[str, dict[str, Any]] = {}
        self._doc_order: list[str] = []
        self._ingestion: dict[str, Any] = {
            "total": 0,
            "enriched": 0,
            "indexed": 0,
            "status": "idle",
        }

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def create_record(
        self,
        file_name: str,
        text: str,
        metadata: dict[str, Any],
        ilgs_document: Any = None,
    ) -> dict[str, Any]:
        file_id = str(uuid.uuid4())
        record: dict[str, Any] = {
            "file_id": file_id,
            "file_name": file_name,
            "text": text,
            "metadata": metadata,
            "ilgs_document": ilgs_document,
            "columns": {},
            "enrich_status": "ready" if ilgs_document is not None else "pending",
            "index_status": "pending",
        }
        with self._lock:
            self._docs[file_id] = record
            self._doc_order.append(file_id)
        return record

    def get_record(self, file_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._docs.get(file_id)

    def list_records(
        self,
        offset: int = 0,
        limit: int = 100,
        search: str = "",
        part: str = "",
    ) -> tuple[list[dict[str, Any]], int]:
        with self._lock:
            ordered_ids = list(self._doc_order)

        records: list[dict[str, Any]] = []
        for fid in ordered_ids:
            with self._lock:
                record = self._docs.get(fid)
            if record is None:
                continue
            if search:
                haystack = (
                    record["file_name"].lower()
                    + " "
                    + " ".join(str(v) for v in record["metadata"].values()).lower()
                )
                if search.lower() not in haystack:
                    continue
            if part and record["metadata"].get("part", "") != part:
                continue
            records.append(record)

        total = len(records)
        return records[offset : offset + limit], total

    def delete_record(self, file_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._docs.pop(file_id, None)
            try:
                self._doc_order.remove(file_id)
            except ValueError:
                pass
        return record

    def update_ingestion(
        self, total: int, enriched: int, indexed: int, status: str
    ) -> None:
        with self._lock:
            self._ingestion = {
                "total": total,
                "enriched": enriched,
                "indexed": indexed,
                "status": status,
            }

    def get_ingestion_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._ingestion)


state = AppState()
