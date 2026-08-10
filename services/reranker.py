"""Cross-encoder reranking for retrieved candidates."""

from __future__ import annotations

import logging
from typing import Any

from sentence_transformers import CrossEncoder

import config
from services.embeddings import _configure_hf_hub

logger = logging.getLogger(__name__)

_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _configure_hf_hub()
        logger.info("Loading reranker model: %s", config.RERANKER_MODEL)
        _reranker = CrossEncoder(config.RERANKER_MODEL)
    return _reranker


def rerank(
    query: str,
    documents: list[dict[str, Any]],
    top_k: int = config.RERANK_TOP_K,
) -> list[dict[str, Any]]:
    if not documents:
        return []

    safe_top_k = max(1, min(top_k, len(documents)))
    model = get_reranker()
    pairs = [(query, str(doc.get("text", ""))) for doc in documents]

    try:
        scores = model.predict(pairs)
    except Exception:
        logger.exception("Reranker inference failed")
        raise

    ranked: list[dict[str, Any]] = []
    for doc, score in zip(documents, scores):
        enriched = doc.copy()
        enriched["rerank_score"] = float(score)
        ranked.append(enriched)

    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked[:safe_top_k]
