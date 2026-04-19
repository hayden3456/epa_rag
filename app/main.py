from __future__ import annotations

import logging
import os
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from .cache import load_cached, save_cached
from .enrichment import enrich
from .loader import load_title40
from .search import build_index, classify_document, delete_index
from .state import state

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

_VIEWER = Path(__file__).parent.parent / "viewer.html"


# ── Background ingestion ────────────────────────────────────────────────────────────────────────────

def _ingest(raw_docs: list[dict[str, Any]]) -> None:
    total = len(raw_docs)
    state.update_ingestion(total=total, enriched=0, indexed=0, status="enriching")
    enriched_count = 0
    indexed_count = 0

    for i in range(0, total, 8):
        batch = raw_docs[i : i + 8]

        cached_pairs: list[tuple[dict, Any]] = []
        to_enrich: list[tuple[dict, str]] = []

        for doc_data in batch:
            key = doc_data.get("cache_key") or doc_data["file_name"]
            cached = load_cached(key)
            if cached is not None:
                cached_pairs.append((doc_data, cached))
            else:
                to_enrich.append((doc_data, key))

        if to_enrich:
            texts = [d["text"] for d, _ in to_enrich]
            try:
                ilgs_list = enrich(texts)
                for (doc_data, key), ilgs_doc in zip(to_enrich, ilgs_list):
                    save_cached(key, ilgs_doc)
                    cached_pairs.append((doc_data, ilgs_doc))
            except Exception as exc:
                logger.error("Enrichment error at batch %d: %s", i // 8, exc)
                for doc_data, _ in to_enrich:
                    state.create_record(
                        file_name=doc_data["file_name"],
                        text=doc_data["text"],
                        metadata=doc_data["metadata"],
                    )
                    enriched_count += 1
                state.update_ingestion(
                    total=total, enriched=enriched_count, indexed=indexed_count, status="enriching"
                )
                continue

        for doc_data, ilgs_doc in cached_pairs:
            record = state.create_record(
                file_name=doc_data["file_name"],
                text=doc_data["text"],
                metadata=doc_data["metadata"],
                ilgs_document=ilgs_doc,
            )
            enriched_count += 1
            try:
                build_index(record["file_id"])
                indexed_count += 1
            except Exception as exc:
                logger.error("Indexing error for %s: %s", record["file_id"], exc)

        state.update_ingestion(
            total=total, enriched=enriched_count, indexed=indexed_count, status="enriching"
        )

    state.update_ingestion(
        total=total, enriched=enriched_count, indexed=indexed_count, status="ready"
    )
    logger.info(
        "Ingestion done — %d/%d enriched, %d indexed", enriched_count, total, indexed_count
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    raw_docs = load_title40()
    if raw_docs:
        logger.info("Starting background ingestion of %d docs…", len(raw_docs))
        state.update_ingestion(total=len(raw_docs), enriched=0, indexed=0, status="loading")
        threading.Thread(target=_ingest, args=(raw_docs,), daemon=True).start()
    else:
        logger.warning("No Title 40 documents found — check dataset config")
        state.update_ingestion(total=0, enriched=0, indexed=0, status="empty")
    yield


# ── App ─────────────────────────────────────────────────────────────────────────────────

app = FastAPI(title="Title 40 — Clean Air Act Tabular Review", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if _VIEWER.exists():
        return HTMLResponse(content=_VIEWER.read_text())
    return HTMLResponse(content="<h1>viewer.html not found</h1>", status_code=500)


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    return state.get_ingestion_status()


@app.get("/api/docs")
def list_docs(
    offset: int = 0,
    limit: int = 100,
    search: str = "",
    part: str = "",
) -> dict[str, Any]:
    records, total = state.list_records(offset=offset, limit=limit, search=search, part=part)
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "docs": [_summary(r) for r in records],
    }


@app.get("/api/docs/{doc_id}")
def get_doc(doc_id: str) -> dict[str, Any]:
    record = state.get_record(doc_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
    return _full(record)


@app.post("/api/column-query")
def column_query(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
    doc_ids: list[str] = list(body.get("doc_ids", []))
    query: str = str(body.get("query", "")).strip()
    col_type: str = str(body.get("col_type", "span")).strip()
    # Allow caller to pin a specific column_id (used for pagination backfill)
    column_id: str = str(body.get("column_id") or uuid.uuid4())

    if not query:
        raise HTTPException(status_code=400, detail="query is required")
    if not doc_ids:
        raise HTTPException(status_code=400, detail="doc_ids is required")

    results: list[dict[str, Any]] = []
    for file_id in doc_ids:
        record = state.get_record(file_id)
        if record is None or record.get("ilgs_document") is None:
            results.append({"doc_id": file_id, "col_data": []})
            continue
        try:
            col_data = classify_document(file_id, query, col_type)["col_data"]
        except Exception as exc:
            logger.error("Column query failed for %s: %s", file_id, exc)
            col_data = []

        record["columns"][column_id] = {
            "column_id": column_id,
            "query": query,
            "col_type": col_type,
            "col_data": col_data,
        }
        results.append({"doc_id": file_id, "col_data": col_data})

    return {"column_id": column_id, "query": query, "col_type": col_type, "results": results}


@app.delete("/api/docs/{doc_id}")
def delete_doc(doc_id: str) -> dict[str, Any]:
    record = state.delete_record(doc_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
    delete_index(doc_id)
    return {"deleted": True, "doc_id": doc_id, "file_name": record["file_name"]}


# ── Serialisation helpers ────────────────────────────────────────────────────────────────

def _summary(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "doc_id": record["file_id"],
        "file_name": record["file_name"],
        "metadata": record["metadata"],
        "enrich_status": record["enrich_status"],
        "index_status": record["index_status"],
        "columns": {
            col_id: {
                "column_id": col_id,
                "query": col["query"],
                "col_type": col["col_type"],
                "col_data": col["col_data"],
            }
            for col_id, col in record["columns"].items()
        },
    }


def _full(record: dict[str, Any]) -> dict[str, Any]:
    base = _summary(record)
    ilgs = record.get("ilgs_document")
    base["document"] = ilgs.model_dump(mode="json") if ilgs is not None else None
    return base
