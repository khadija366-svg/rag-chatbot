"""Semantic chunking with post-processing for size control."""

from __future__ import annotations

import logging
import re
from typing import Iterable

from langchain_experimental.text_splitter import SemanticChunker

import config
from services.embeddings import embedding_model

logger = logging.getLogger(__name__)

SENTENCE_SPLIT_REGEX = re.compile(r"(?<=[.!?])\s+")
WHITESPACE_PATTERN = re.compile(r"\s+")

semantic_splitter = SemanticChunker(
    embedding_model,
    breakpoint_threshold_type=config.SEMANTIC_BREAKPOINT_THRESHOLD_TYPE,
    breakpoint_threshold_amount=config.SEMANTIC_BREAKPOINT_THRESHOLD_AMOUNT,
)


def semantic_chunk(text: str) -> list[str]:
    """Split text into semantically coherent chunks."""
    normalized = WHITESPACE_PATTERN.sub(" ", (text or "").strip())
    if not normalized:
        return []

    try:
        raw_chunks = semantic_splitter.split_text(normalized)
    except Exception:
        logger.exception("SemanticChunker failed; falling back to sentence chunking")
        raw_chunks = _split_sentences(normalized)

    processed = _post_process_chunks(raw_chunks)
    return _deduplicate_chunks(processed)


def _post_process_chunks(chunks: Iterable[str]) -> list[str]:
    expanded: list[str] = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        if len(chunk) > config.MAX_CHUNK_CHARS:
            expanded.extend(_split_large_chunk(chunk))
        else:
            expanded.append(chunk)

    merged: list[str] = []
    buffer = ""
    for chunk in expanded:
        if len(chunk) < config.MIN_CHUNK_CHARS:
            if buffer:
                buffer = f"{buffer} {chunk}".strip()
            else:
                buffer = chunk
            if len(buffer) >= config.MIN_CHUNK_CHARS:
                merged.append(buffer)
                buffer = ""
            continue

        if buffer:
            if len(buffer) < config.MIN_CHUNK_CHARS:
                chunk = f"{buffer} {chunk}".strip()
            else:
                merged.append(buffer)
            buffer = ""

        merged.append(chunk)

    if buffer:
        if merged:
            merged[-1] = f"{merged[-1]} {buffer}".strip()
        else:
            merged.append(buffer)

    return [chunk for chunk in merged if chunk.strip()]


def _split_large_chunk(chunk: str) -> list[str]:
    sentences = _split_sentences(chunk)
    if len(sentences) <= 1:
        return _hard_split(chunk)

    parts: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= config.MAX_CHUNK_CHARS:
            current = candidate
            continue
        if current:
            parts.append(current)
        if len(sentence) > config.MAX_CHUNK_CHARS:
            parts.extend(_hard_split(sentence))
            current = ""
        else:
            current = sentence
    if current:
        parts.append(current)
    return parts


def _hard_split(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + config.MAX_CHUNK_CHARS, len(text))
        if end < len(text):
            split_at = text.rfind(" ", start, end)
            if split_at <= start:
                split_at = end
        else:
            split_at = end
        part = text[start:split_at].strip()
        if part:
            parts.append(part)
        start = split_at
    return parts


def _split_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in SENTENCE_SPLIT_REGEX.split(text) if part.strip()]
    return parts or [text.strip()]


def _deduplicate_chunks(chunks: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for chunk in chunks:
        key = chunk.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(chunk)
    return unique
