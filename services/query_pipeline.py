"""End-to-end query pipeline orchestration."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import faiss

import config
from services.bm25_retriever import get_bm25_retriever
from services.context_compressor import compress_context
from services.evidence_guard import has_sufficient_evidence
from services.generator import generate_answer
from services.hybrid_retriever import HybridRetriever
from services.reranker import rerank

logger = logging.getLogger(__name__)

_pipeline: "QueryPipeline | None" = None


@dataclass
class QueryResult:
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    candidate_count: int = 0
    source_count: int = 0
    used_llm: bool = False
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def retrieved_count(self) -> int:
        """Backward-compatible alias for the number of sources shown."""
        return self.source_count


class QueryPipeline:
    def __init__(self) -> None:
        self.hybrid = HybridRetriever()

    def run(
        self,
        question: str,
        index: faiss.Index,
        chunks: list[dict[str, Any]],
    ) -> QueryResult:
        start = time.perf_counter()
        bm25 = get_bm25_retriever(chunks)

        candidates = self.hybrid.retrieve(
            question,
            index,
            chunks,
            bm25=bm25,
        )
        retrieval_ms = (time.perf_counter() - start) * 1000

        rerank_start = time.perf_counter()
        reranked = rerank(question, candidates, top_k=config.RERANK_TOP_K)
        rerank_ms = (time.perf_counter() - rerank_start) * 1000

        if not has_sufficient_evidence(reranked):
            return QueryResult(
                answer=config.NOT_FOUND_MESSAGE,
                sources=reranked,
                candidate_count=len(candidates),
                source_count=len(reranked),
                used_llm=False,
                timings_ms={
                    "retrieval_ms": retrieval_ms,
                    "rerank_ms": rerank_ms,
                },
            )

        compress_start = time.perf_counter()
        compressed = compress_context(reranked, question)
        compress_ms = (time.perf_counter() - compress_start) * 1000

        generation_start = time.perf_counter()
        answer = generate_answer(question, compressed)
        generation_ms = (time.perf_counter() - generation_start) * 1000

        logger.info(
            "Query completed: candidates=%s reranked=%s compressed=%s",
            len(candidates),
            len(reranked),
            len(compressed),
        )

        return QueryResult(
            answer=answer,
            sources=compressed,
            candidate_count=len(candidates),
            source_count=len(compressed),
            used_llm=True,
            timings_ms={
                "retrieval_ms": retrieval_ms,
                "rerank_ms": rerank_ms,
                "compression_ms": compress_ms,
                "generation_ms": generation_ms,
            },
        )


def get_query_pipeline() -> QueryPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = QueryPipeline()
    return _pipeline


def run_query(
    question: str,
    index: faiss.Index,
    chunks: list[dict[str, Any]],
) -> QueryResult:
    return get_query_pipeline().run(question, index, chunks)
