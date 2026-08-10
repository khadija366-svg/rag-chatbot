"""Dense vector retrieval using FAISS."""

from __future__ import annotations

import logging
from typing import Any

import faiss
import numpy as np

import config
from services.embeddings import embedding_model

logger = logging.getLogger(__name__)


class DenseRetriever:
    def retrieve(
        self,
        query: str,
        index: faiss.Index,
        chunks: list[dict[str, Any]],
        top_k: int = config.DENSE_TOP_K,
    ) -> list[dict[str, Any]]:
        cleaned_query = _validate_query(query)
        if index.ntotal == 0:
            return []

        safe_top_k = _normalize_top_k(top_k, index.ntotal)
        query_embedding = embedding_model.encode(
            [cleaned_query],
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize=True,
        ).astype("float32")

        if query_embedding.shape[1] != index.d:
            raise ValueError(
                f"Embedding dimension mismatch: query={query_embedding.shape[1]}, index={index.d}"
            )

        scores, indices = index.search(query_embedding, safe_top_k)
        results: list[dict[str, Any]] = []
        seen_indices: set[int] = set()

        for score, idx in zip(scores[0], indices[0]):
            idx = int(idx)
            if idx == -1 or idx >= len(chunks) or idx in seen_indices:
                continue
            seen_indices.add(idx)
            chunk = chunks[idx].copy()
            chunk["dense_score"] = float(score)
            chunk["chunk_index"] = idx
            results.append(chunk)

        logger.info("Dense retrieval returned %s results", len(results))
        return results


def _validate_query(query: str) -> str:
    if query is None:
        raise ValueError("Query must not be empty.")
    cleaned = " ".join(str(query).split())
    if not cleaned:
        raise ValueError("Query must not be empty.")
    if len(cleaned) > config.MAX_QUERY_LENGTH:
        raise ValueError(
            f"Query exceeds the maximum length of {config.MAX_QUERY_LENGTH} characters."
        )
    return cleaned


def _normalize_top_k(top_k: int, available: int) -> int:
    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    return min(top_k, available)


def dense_retrieve(
    query: str,
    index: faiss.Index,
    chunks: list[dict[str, Any]],
    top_k: int = config.DENSE_TOP_K,
) -> list[dict[str, Any]]:
    return DenseRetriever().retrieve(query, index, chunks, top_k=top_k)
