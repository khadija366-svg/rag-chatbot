"""PDF ingestion orchestration."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import faiss
import numpy as np

import config
from services.bm25_retriever import build_bm25_state, clear_bm25_cache
from services.embeddings import embedding_model, normalize_embeddings
from services.pdf_extraction import (
    EncryptedPdfError,
    OcrRequiredError,
    PdfExtractionError,
    extract_pdf_pages,
)
from services.semantic_chunker import semantic_chunk
from utils.storage import (
    StorageConsistencyError,
    StorageError,
    load_chunks,
    load_documents,
    load_index,
    save_ingestion_state,
    storage_lock,
    validate_index_chunks,
)

logger = logging.getLogger(__name__)


def ingest_pdf(uploaded_file: Any, file_hash: str) -> tuple[bool, str]:
    with storage_lock():
        documents = load_documents()
        if file_hash in documents:
            return True, "PDF already processed. You can ask questions."

        chunks = load_chunks()
        index = load_index()
        if index is not None:
            validate_index_chunks(index, chunks)

        try:
            page_texts = extract_pdf_pages(uploaded_file)
            chunks_with_metadata = _build_chunk_metadata(
                page_texts=page_texts,
                source_name=uploaded_file.name,
                file_hash=file_hash,
                starting_index=len(chunks),
            )

            if not chunks_with_metadata:
                return False, config.USER_FRIENDLY_ERRORS["ingestion"]

            embeddings = _embed_chunks(chunks_with_metadata)
            if index is None:
                index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
            index.add(embeddings)

            updated_chunks = chunks + chunks_with_metadata
            updated_documents = dict(documents)
            updated_documents[file_hash] = uploaded_file.name
            bm25_state = build_bm25_state(updated_chunks)

            save_ingestion_state(
                index,
                updated_chunks,
                updated_documents,
                bm25_state=bm25_state,
            )
            clear_bm25_cache()
            logger.info(
                "Ingested %s pages into %s chunks for hash=%s",
                len(page_texts),
                len(chunks_with_metadata),
                file_hash[:12],
            )
            return True, (
                f"Added {len(chunks_with_metadata)} chunks from "
                f"{len(page_texts)} pages."
            )

        except OcrRequiredError as exc:
            logger.warning("OCR required for %s: %s", uploaded_file.name, exc)
            return False, str(exc)
        except EncryptedPdfError as exc:
            logger.warning("Encrypted PDF rejected during ingestion: %s", uploaded_file.name)
            return False, str(exc)
        except PdfExtractionError as exc:
            logger.warning("PDF extraction failed for %s: %s", uploaded_file.name, exc)
            return False, config.USER_FRIENDLY_ERRORS["ingestion"]
        except (StorageError, StorageConsistencyError) as exc:
            logger.exception("Storage failure during ingestion for %s", uploaded_file.name)
            return False, config.USER_FRIENDLY_ERRORS["storage"]
        except Exception:
            logger.exception("Unexpected ingestion error for %s", uploaded_file.name)
            return False, config.USER_FRIENDLY_ERRORS["ingestion"]


def _build_chunk_metadata(
    page_texts: list[dict[str, int | str]],
    source_name: str,
    file_hash: str,
    starting_index: int,
) -> list[dict[str, Any]]:
    chunks_with_metadata: list[dict[str, Any]] = []
    chunk_counter = 0

    for item in page_texts:
        page_chunks = semantic_chunk(str(item["text"]))
        for chunk in page_chunks:
            chunk_id = _make_chunk_id(
                file_hash=file_hash,
                page=int(item["page"]),
                chunk_index=chunk_counter,
                text=chunk,
            )
            chunks_with_metadata.append(
                {
                    "text": chunk,
                    "page": int(item["page"]),
                    "source": source_name,
                    "file_hash": file_hash,
                    "chunk_id": chunk_id,
                    "chunk_index": starting_index + chunk_counter,
                }
            )
            chunk_counter += 1

    return chunks_with_metadata


def _make_chunk_id(
    file_hash: str,
    page: int,
    chunk_index: int,
    text: str,
) -> str:
    payload = f"{file_hash}:{page}:{chunk_index}:{text[:120]}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _embed_chunks(chunks_with_metadata: list[dict[str, Any]]) -> np.ndarray:
    chunk_texts = [str(item["text"]) for item in chunks_with_metadata]
    embeddings = embedding_model.encode(
        chunk_texts,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    if embeddings.ndim != 2 or embeddings.shape[1] != config.EMBEDDING_DIMENSION:
        raise StorageConsistencyError(
            "Embedding generation returned an unexpected shape."
        )
    if not np.isfinite(embeddings).all():
        raise StorageConsistencyError("Embedding generation returned invalid values.")
    return embeddings
