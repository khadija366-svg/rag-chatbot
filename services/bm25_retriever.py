"""Lexical BM25 retrieval over stored chunks."""

from __future__ import annotations

import logging
import re
from typing import Any

from rank_bm25 import BM25Okapi

from utils.storage import chunks_fingerprint, load_bm25_state, save_bm25_state

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

_cached_retriever: "BM25Retriever | None" = None
_cached_fingerprint: str | None = None


class BM25Retriever:
    def __init__(self, chunks: list[dict[str, Any]] | None = None) -> None:
        self._chunks: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        if chunks:
            self.build(chunks)

    def build(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = list(chunks)
        tokenized_corpus = [_tokenize(str(chunk.get("text", ""))) for chunk in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
        logger.info("Built BM25 index for %s chunks", len(self._chunks))

    @classmethod
    def from_state(cls, chunks: list[dict[str, Any]], bm25: BM25Okapi) -> "BM25Retriever":
        retriever = cls()
        retriever._chunks = list(chunks)
        retriever._bm25 = bm25
        return retriever

    def to_state(self, fingerprint: str) -> dict[str, Any]:
        if self._bm25 is None:
            raise ValueError("Cannot serialize an empty BM25 index.")
        return {
            "fingerprint": fingerprint,
            "chunks": self._chunks,
            "bm25": self._bm25,
        }

    def retrieve(self, query: str, top_k: int) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("Query must not be empty.")
        if self._bm25 is None or not self._chunks:
            return []

        safe_top_k = max(1, min(top_k, len(self._chunks)))
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )[:safe_top_k]

        results: list[dict[str, Any]] = []
        for idx in ranked_indices:
            if scores[idx] <= 0:
                continue
            chunk = self._chunks[idx].copy()
            chunk["bm25_score"] = float(scores[idx])
            chunk["chunk_index"] = idx
            results.append(chunk)
        return results


def build_bm25_state(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    retriever = BM25Retriever(chunks)
    return retriever.to_state(chunks_fingerprint(chunks))


def get_bm25_retriever(chunks: list[dict[str, Any]]) -> BM25Retriever:
    """Return a cached BM25 retriever, rebuilding only when chunks change."""
    global _cached_retriever, _cached_fingerprint

    fingerprint = chunks_fingerprint(chunks)
    if _cached_retriever is not None and _cached_fingerprint == fingerprint:
        return _cached_retriever

    persisted = load_bm25_state(expected_fingerprint=fingerprint)
    if persisted is not None:
        _cached_retriever = BM25Retriever.from_state(
            persisted["chunks"],
            persisted["bm25"],
        )
        _cached_fingerprint = fingerprint
        logger.info("Loaded persisted BM25 index for %s chunks", len(chunks))
        return _cached_retriever

    _cached_retriever = BM25Retriever(chunks)
    _cached_fingerprint = fingerprint
    if chunks:
        save_bm25_state(_cached_retriever.to_state(fingerprint))
    return _cached_retriever


def clear_bm25_cache() -> None:
    global _cached_retriever, _cached_fingerprint
    _cached_retriever = None
    _cached_fingerprint = None


def _tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())
