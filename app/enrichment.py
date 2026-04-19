from __future__ import annotations

import os
from typing import Any

from isaacus import Isaacus
from isaacus.types.ilgs.v1.document import Document

_client: Isaacus | None = None


def get_client() -> Isaacus:
    global _client
    if _client is None:
        api_key = os.environ.get("ISAACUS_API_KEY")
        if not api_key:
            raise RuntimeError("ISAACUS_API_KEY environment variable is not set")
        _client = Isaacus(api_key=api_key)
    return _client


def _batched(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def enrich(texts: list[str]) -> list[Document]:
    """Enrich texts via kanon-2-enricher; returns one ILGS Document per input."""
    client = get_client()
    results: list[Document] = []
    for batch in _batched(texts, 8):
        response = client.enrichments.create(
            model="kanon-2-enricher",
            texts=batch,
            overflow_strategy="auto",
        )
        results.extend([r.document for r in response.results])
    return results


def embed(texts: list[str], task: str) -> list[list[float]]:
    """Embed texts via kanon-2-embedder for retrieval/document or retrieval/query."""
    client = get_client()
    vectors: list[list[float]] = []
    for batch in _batched(texts, 128):
        response = client.embeddings.create(
            model="kanon-2-embedder",
            texts=batch,
            task=task,
        )
        vectors.extend([list(e.embedding) for e in response.embeddings])
    return vectors


def extract_qa(text: str, query: str) -> list[Any]:
    """Run extractive QA via kanon-answer-extractor and return answer spans."""
    client = get_client()
    response = client.extractions.qa.create(
        model="kanon-answer-extractor",
        query=query,
        texts=[text],
        ignore_inextractability=False,
    )
    return response.extractions[0].answers
