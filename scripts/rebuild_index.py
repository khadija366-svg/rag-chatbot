"""Rebuild FAISS index from existing chunk metadata."""

from __future__ import annotations

import argparse
import logging

from services.bm25_retriever import build_bm25_state, clear_bm25_cache
from services.embeddings import embedding_model
from utils.storage import (
    load_chunks,
    load_documents,
    rebuild_index_from_chunks,
    save_ingestion_state,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild the FAISS index from existing chunk metadata."
    )
    parser.parse_args()

    chunks = load_chunks()
    documents = load_documents()
    if not chunks:
        raise SystemExit("No chunk metadata found. Upload PDFs before rebuilding.")

    logger.info("Rebuilding index from %s chunks", len(chunks))
    index = rebuild_index_from_chunks(
        chunks,
        lambda texts: embedding_model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize=True,
        ),
    )
    bm25_state = build_bm25_state(chunks)
    save_ingestion_state(index, chunks, documents, bm25_state=bm25_state)
    clear_bm25_cache()
    logger.info("Rebuild complete. Index now contains %s vectors.", index.ntotal)


if __name__ == "__main__":
    main()
