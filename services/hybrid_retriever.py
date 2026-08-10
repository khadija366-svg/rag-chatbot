"""Hybrid retrieval with reciprocal rank fusion."""

from __future__ import annotations

import logging
from typing import Any

import faiss

import config
from services.bm25_retriever import BM25Retriever
from services.retriever import DenseRetriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    def __init__(self) -> None:
        self.dense = DenseRetriever()

    def retrieve(
        self,
        query: str,
        index: faiss.Index,
        chunks: list[dict[str, Any]],
        bm25: BM25Retriever,
        dense_top_k: int = config.DENSE_TOP_K,
        bm25_top_k: int = config.BM25_TOP_K,
        final_candidate_k: int = config.FINAL_CANDIDATE_K,
        rrf_k: int = config.RRF_K,
    ) -> list[dict[str, Any]]:
        dense_results = self.dense.retrieve(query, index, chunks, top_k=dense_top_k)
        bm25_results = bm25.retrieve(query, top_k=bm25_top_k)
        fused = reciprocal_rank_fusion(
            dense_results,
            bm25_results,
            final_k=final_candidate_k,
            rrf_k=rrf_k,
        )
        logger.info(
            "Hybrid retrieval fused %s dense and %s BM25 hits into %s candidates",
            len(dense_results),
            len(bm25_results),
            len(fused),
        )
        return fused


def reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    final_k: int,
    rrf_k: int = config.RRF_K,
) -> list[dict[str, Any]]:
    fused_scores: dict[int, float] = {}
    fused_docs: dict[int, dict[str, Any]] = {}

    for rank, doc in enumerate(dense_results, start=1):
        idx = int(doc["chunk_index"])
        fused_scores[idx] = fused_scores.get(idx, 0.0) + (1.0 / (rrf_k + rank))
        merged = fused_docs.get(idx, {}).copy()
        merged.update(doc)
        merged["dense_rank"] = rank
        fused_docs[idx] = merged

    for rank, doc in enumerate(bm25_results, start=1):
        idx = int(doc["chunk_index"])
        fused_scores[idx] = fused_scores.get(idx, 0.0) + (1.0 / (rrf_k + rank))
        merged = fused_docs.get(idx, {}).copy()
        merged.update(doc)
        merged["bm25_rank"] = rank
        fused_docs[idx] = merged

    ranked_indices = sorted(
        fused_scores,
        key=lambda idx: fused_scores[idx],
        reverse=True,
    )[:final_k]

    results: list[dict[str, Any]] = []
    for idx in ranked_indices:
        doc = fused_docs[idx].copy()
        doc["fusion_score"] = fused_scores[idx]
        results.append(doc)
    return results
