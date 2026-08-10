"""Context compression and deduplication before generation."""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np

import config
from services.embeddings import embedding_model

logger = logging.getLogger(__name__)

SENTENCE_SPLIT_REGEX = re.compile(r"(?<=[.!?])\s+")


def compress_context(
    documents: list[dict[str, Any]],
    query: str,
    max_context_chars: int = config.MAX_CONTEXT_CHARS,
) -> list[dict[str, Any]]:
    if not documents:
        return []

    deduped = _deduplicate_documents(documents)
    compressed_docs: list[dict[str, Any]] = []
    total_chars = 0

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype("float32")[0]

    for doc in deduped:
        selected_sentences = _select_relevant_sentences(
            str(doc.get("text", "")),
            query_embedding,
        )
        compressed_text = " ".join(selected_sentences).strip()
        if not compressed_text:
            continue

        candidate = doc.copy()
        candidate["text"] = compressed_text
        candidate["compressed"] = True

        if total_chars + len(compressed_text) > max_context_chars:
            remaining = max_context_chars - total_chars
            if remaining <= 0:
                break
            candidate["text"] = compressed_text[:remaining].rsplit(" ", 1)[0].strip()
            if candidate["text"]:
                compressed_docs.append(candidate)
            break

        compressed_docs.append(candidate)
        total_chars += len(candidate["text"])

    logger.info(
        "Compressed context from %s to %s documents (%s chars)",
        len(documents),
        len(compressed_docs),
        total_chars,
    )
    return compressed_docs


def _deduplicate_documents(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_text: set[str] = set()
    seen_keys: set[tuple[Any, ...]] = set()
    unique: list[dict[str, Any]] = []

    for doc in documents:
        text_key = str(doc.get("text", "")).strip().lower()
        meta_key = (
            doc.get("source"),
            doc.get("page"),
            doc.get("chunk_id"),
        )
        if text_key in seen_text or meta_key in seen_keys:
            continue
        seen_text.add(text_key)
        seen_keys.add(meta_key)
        unique.append(doc)
    return unique


def _select_relevant_sentences(text: str, query_embedding: np.ndarray) -> list[str]:
    sentences = [part.strip() for part in SENTENCE_SPLIT_REGEX.split(text) if part.strip()]
    if not sentences:
        return []

    if len(sentences) == 1:
        return sentences

    sentence_embeddings = embedding_model.encode(
        sentences,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype("float32")

    selected: list[str] = []
    for sentence, embedding in zip(sentences, sentence_embeddings):
        similarity = _cosine_similarity(query_embedding, embedding)
        if similarity >= config.MIN_SENTENCE_RELEVANCE:
            selected.append(sentence)

    if not selected:
        return sentences[:2]

    return selected


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)
