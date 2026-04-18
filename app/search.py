from __future__ import annotations

import logging
from typing import Any

from isaacus.types.ilgs.v1.document import Document
from qdrant_client import QdrantClient, models

from .enrichment import embed, extract_qa
from .state import state

logger = logging.getLogger(__name__)

_vector_db = QdrantClient(":memory:", force_disable_check_same_thread=True)
SIMILARITY_THRESHOLD = 0.4


def _col_name(file_id: str) -> str:
    return f"doc_{file_id.replace('-', '_')}"


def _spans_overlap(a: Any, b: Any) -> bool:
    return bool(a and b and a.start < b.end and a.end > b.start)


def _collect_segments(doc: Document) -> list[tuple[str, str]]:
    return [
        (seg.id, text)
        for seg in doc.segments
        if (text := seg.span.decode(doc.text).strip())
    ]


def build_index(file_id: str) -> None:
    """Embed all ILGS segments of a document and store them in Qdrant."""
    record = state.get_record(file_id)
    if not record or record.get("ilgs_document") is None:
        return

    doc: Document = record["ilgs_document"]
    segments = _collect_segments(doc)

    if not segments:
        record["index_status"] = "ready"
        return

    texts = [t for _, t in segments]
    vectors = embed(texts, task="retrieval/document")
    col = _col_name(file_id)

    with state.lock:
        if _vector_db.collection_exists(col):
            _vector_db.delete_collection(col)
        _vector_db.create_collection(
            collection_name=col,
            vectors_config=models.VectorParams(
                size=len(vectors[0]),
                distance=models.Distance.COSINE,
            ),
        )
        _vector_db.upsert(
            collection_name=col,
            points=[
                models.PointStruct(
                    id=i,
                    vector=v,
                    payload={"segment_id": sid, "text": txt},
                )
                for i, ((sid, txt), v) in enumerate(zip(segments, vectors))
            ],
        )
        record["index_status"] = "ready"


def ensure_index(file_id: str) -> dict[str, Any]:
    record = state.get_record(file_id)
    if record is None:
        raise KeyError(f"Document not found: {file_id}")
    if record.get("index_status") != "ready":
        build_index(file_id)
    return record


def search_spans(
    file_id: str,
    query: str,
    threshold: float = SIMILARITY_THRESHOLD,
) -> list[dict[str, Any]]:
    """Semantic span search: embed query, score segments, deduplicate overlaps."""
    record = ensure_index(file_id)
    col = _col_name(file_id)

    if not _vector_db.collection_exists(col):
        return []

    query_vec = embed([query], "retrieval/query")[0]

    with state.lock:
        response = _vector_db.query_points(
            collection_name=col,
            query=query_vec,
            score_threshold=threshold,
        )

    doc: Document = record["ilgs_document"]
    seg_map = {s.id: s for s in doc.segments}

    hits: list[tuple[Any, float, str | None]] = []
    for point in response.points:
        payload = point.payload or {}
        sid = payload.get("segment_id")
        if not sid or sid not in seg_map:
            continue
        hits.append((seg_map[sid], float(point.score), payload.get("text")))

    # Prefer wider parent spans so children don't duplicate context
    hits.sort(key=lambda x: (-(x[0].span.end - x[0].span.start), -x[1]))
    deduped: list[tuple[Any, float, str | None]] = []
    for seg, score, text in hits:
        if any(_spans_overlap(seg.span, d[0].span) for d in deduped):
            continue
        deduped.append((seg, score, text))

    deduped.sort(key=lambda x: x[1], reverse=True)

    return [
        {
            "score": round(score, 4),
            "text": text or seg.span.decode(doc.text).strip(),
            "metadata": {
                "segment_id": seg.id,
                "start": seg.span.start,
                "end": seg.span.end,
            },
        }
        for seg, score, text in deduped
    ]


def _link_entities(
    entities: list[Any], answer: Any, entity_ids: list[str], seen: set[str]
) -> None:
    for entity in entities:
        if entity.id in seen:
            continue
        if any(_spans_overlap(m, answer) for m in entity.mentions):
            seen.add(entity.id)
            entity_ids.append(entity.id)


def extract_entities(file_id: str, query: str) -> list[str]:
    """Run QA extraction and link overlapping ILGS entities to answer spans."""
    record = state.get_record(file_id)
    if not record or record.get("ilgs_document") is None:
        return []

    doc: Document = record["ilgs_document"]
    answers = extract_qa(doc.text, query)

    entity_ids: list[str] = []
    seen: set[str] = set()
    for answer in answers:
        _link_entities(doc.persons, answer, entity_ids, seen)
        _link_entities(doc.locations, answer, entity_ids, seen)
        _link_entities(doc.terms, answer, entity_ids, seen)

    return entity_ids


def classify_document(file_id: str, query: str, col_type: str) -> dict[str, Any]:
    if col_type == "span":
        return {"col_data": search_spans(file_id, query)}
    if col_type == "entity":
        return {"col_data": extract_entities(file_id, query)}
    raise ValueError(f"Unsupported column type: {col_type!r}")


def delete_index(file_id: str) -> None:
    col = _col_name(file_id)
    with state.lock:
        if _vector_db.collection_exists(col):
            _vector_db.delete_collection(col)
