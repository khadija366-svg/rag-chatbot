"""Persistence layer for FAISS index and metadata."""

from __future__ import annotations

import hashlib
import logging
import os
import pickle
import shutil
import tempfile
from contextlib import contextmanager
from typing import Any, Callable, Iterator, TypeVar

import faiss
import numpy as np
from filelock import FileLock

import config
from services.embeddings import normalize_embeddings

logger = logging.getLogger(__name__)

T = TypeVar("T")


class StorageError(Exception):
    """Raised when storage operations fail."""


class StorageConsistencyError(StorageError):
    """Raised when index and metadata are inconsistent."""


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _atomic_pickle_dump(data: Any, path: str) -> None:
    _ensure_parent_dir(path)
    directory = os.path.dirname(path) or "."
    fd, temp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            pickle.dump(data, handle)
        shutil.move(temp_path, path)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


def _atomic_faiss_write(index: faiss.Index, path: str) -> None:
    _ensure_parent_dir(path)
    directory = os.path.dirname(path) or "."
    fd, temp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    os.close(fd)
    try:
        faiss.write_index(index, temp_path)
        shutil.move(temp_path, path)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


@contextmanager
def storage_lock() -> Iterator[None]:
    """Serialize read-modify-write operations across concurrent uploads."""
    _ensure_parent_dir(config.STORAGE_LOCK_PATH)
    lock = FileLock(config.STORAGE_LOCK_PATH, timeout=300)
    with lock:
        yield


def chunks_fingerprint(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "empty"
    chunk_ids = "|".join(str(chunk.get("chunk_id", "")) for chunk in chunks)
    return hashlib.sha256(chunk_ids.encode("utf-8")).hexdigest()


def validate_index_chunks(index: faiss.Index | None, chunks: list[dict[str, Any]]) -> None:
    if index is None and not chunks:
        return
    if index is None and chunks:
        raise StorageConsistencyError(
            "Chunk metadata exists but the FAISS index is missing. Rebuild the index."
        )
    if index is not None and not chunks and index.ntotal != 0:
        raise StorageConsistencyError(
            "FAISS index exists but chunk metadata is empty. Rebuild the index."
        )
    if index is not None and index.ntotal != len(chunks):
        raise StorageConsistencyError(
            f"Index/metadata mismatch: FAISS has {index.ntotal} vectors "
            f"but metadata has {len(chunks)} chunks."
        )
    if index.d != config.EMBEDDING_DIMENSION:
        raise StorageConsistencyError(
            f"Incompatible embedding dimension: index={index.d}, "
            f"expected={config.EMBEDDING_DIMENSION}."
        )


def load_index() -> faiss.Index | None:
    if not os.path.exists(config.FAISS_PATH):
        return None
    try:
        index = faiss.read_index(config.FAISS_PATH)
    except Exception as exc:
        logger.exception("Failed to load FAISS index")
        raise StorageError("The vector index is corrupted or unreadable.") from exc
    return index


def save_index(index: faiss.Index) -> None:
    try:
        _atomic_faiss_write(index, config.FAISS_PATH)
    except Exception as exc:
        logger.exception("Failed to save FAISS index")
        raise StorageError("Failed to save the vector index.") from exc


def load_chunks() -> list[dict[str, Any]]:
    if not os.path.exists(config.CHUNKS_PATH):
        return []
    try:
        with open(config.CHUNKS_PATH, "rb") as handle:
            chunks = pickle.load(handle)
    except Exception as exc:
        logger.exception("Failed to load chunk metadata")
        raise StorageError("Chunk metadata is corrupted or unreadable.") from exc
    if not isinstance(chunks, list):
        raise StorageError("Chunk metadata has an invalid format.")
    return chunks


def save_chunks(chunks: list[dict[str, Any]]) -> None:
    try:
        _atomic_pickle_dump(chunks, config.CHUNKS_PATH)
    except Exception as exc:
        logger.exception("Failed to save chunk metadata")
        raise StorageError("Failed to save chunk metadata.") from exc


def load_documents() -> dict[str, str]:
    if not os.path.exists(config.DOCUMENTS_PATH):
        return {}
    try:
        with open(config.DOCUMENTS_PATH, "rb") as handle:
            documents = pickle.load(handle)
    except Exception as exc:
        logger.exception("Failed to load document registry")
        raise StorageError("Document registry is corrupted or unreadable.") from exc
    if not isinstance(documents, dict):
        raise StorageError("Document registry has an invalid format.")
    return documents


def save_documents(documents: dict[str, str]) -> None:
    try:
        _atomic_pickle_dump(documents, config.DOCUMENTS_PATH)
    except Exception as exc:
        logger.exception("Failed to save document registry")
        raise StorageError("Failed to save document registry.") from exc


def save_bm25_state(bm25_state: dict[str, Any]) -> None:
    try:
        _atomic_pickle_dump(bm25_state, config.BM25_PATH)
    except Exception as exc:
        logger.exception("Failed to save BM25 index")
        raise StorageError("Failed to save the BM25 index.") from exc


def load_bm25_state(expected_fingerprint: str | None = None) -> dict[str, Any] | None:
    if not os.path.exists(config.BM25_PATH):
        return None
    try:
        with open(config.BM25_PATH, "rb") as handle:
            bm25_state = pickle.load(handle)
    except Exception as exc:
        logger.exception("Failed to load BM25 index")
        raise StorageError("The BM25 index is corrupted or unreadable.") from exc
    if not isinstance(bm25_state, dict):
        raise StorageError("The BM25 index has an invalid format.")
    if expected_fingerprint and bm25_state.get("fingerprint") != expected_fingerprint:
        return None
    return bm25_state


def load_index_and_chunks() -> tuple[faiss.Index | None, list[dict[str, Any]]]:
    index = load_index()
    chunks = load_chunks()
    if index is not None or chunks:
        validate_index_chunks(index, chunks)
    return index, chunks


def save_ingestion_state(
    index: faiss.Index,
    chunks: list[dict[str, Any]],
    documents: dict[str, str],
    bm25_state: dict[str, Any] | None = None,
) -> None:
    validate_index_chunks(index, chunks)
    temp_index_path = config.FAISS_PATH + ".pending"
    temp_chunks_path = config.CHUNKS_PATH + ".pending"
    temp_documents_path = config.DOCUMENTS_PATH + ".pending"
    temp_bm25_path = config.BM25_PATH + ".pending"
    try:
        _atomic_faiss_write(index, temp_index_path)
        _atomic_pickle_dump(chunks, temp_chunks_path)
        _atomic_pickle_dump(documents, temp_documents_path)
        if bm25_state is not None:
            _atomic_pickle_dump(bm25_state, temp_bm25_path)
        shutil.move(temp_index_path, config.FAISS_PATH)
        shutil.move(temp_chunks_path, config.CHUNKS_PATH)
        shutil.move(temp_documents_path, config.DOCUMENTS_PATH)
        if bm25_state is not None and os.path.exists(temp_bm25_path):
            shutil.move(temp_bm25_path, config.BM25_PATH)
    except Exception:
        for path in (
            temp_index_path,
            temp_chunks_path,
            temp_documents_path,
            temp_bm25_path,
        ):
            if os.path.exists(path):
                os.remove(path)
        raise


def rebuild_index_from_chunks(
    chunks: list[dict[str, Any]],
    embed_fn: Callable[[list[str]], np.ndarray | list[list[float]]],
) -> faiss.Index:
    if not chunks:
        raise StorageError("Cannot rebuild an empty index.")

    texts = [str(chunk["text"]) for chunk in chunks]
    embeddings = embed_fn(texts)
    if isinstance(embeddings, list):
        embeddings = np.asarray(embeddings, dtype="float32")
    else:
        embeddings = embeddings.astype("float32")
    embeddings = normalize_embeddings(embeddings)

    if embeddings.shape[1] != config.EMBEDDING_DIMENSION:
        raise StorageConsistencyError(
            f"Embedding dimension mismatch during rebuild: {embeddings.shape[1]}"
        )

    index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
    index.add(embeddings)
    validate_index_chunks(index, chunks)
    return index


def clear_storage() -> None:
    for path in (
        config.FAISS_PATH,
        config.CHUNKS_PATH,
        config.DOCUMENTS_PATH,
        config.BM25_PATH,
    ):
        if os.path.exists(path):
            os.remove(path)


def run_with_storage_lock(fn: Callable[[], T]) -> T:
    with storage_lock():
        return fn()
