"""Tests for storage layer."""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

import faiss
import numpy as np

import config
from services.bm25_retriever import build_bm25_state, clear_bm25_cache
from utils.storage import (
    StorageConsistencyError,
    clear_storage,
    load_index_and_chunks,
    rebuild_index_from_chunks,
    save_ingestion_state,
    validate_index_chunks,
)


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self._original_paths = (
            config.FAISS_PATH,
            config.CHUNKS_PATH,
            config.DOCUMENTS_PATH,
            config.BM25_PATH,
            config.STORAGE_LOCK_PATH,
        )
        config.FAISS_PATH = os.path.join(self._temp_dir.name, "faiss_index.bin")
        config.CHUNKS_PATH = os.path.join(self._temp_dir.name, "chunks.pkl")
        config.DOCUMENTS_PATH = os.path.join(self._temp_dir.name, "documents.pkl")
        config.BM25_PATH = os.path.join(self._temp_dir.name, "bm25.pkl")
        config.STORAGE_LOCK_PATH = os.path.join(self._temp_dir.name, ".storage.lock")
        clear_bm25_cache()

    def tearDown(self) -> None:
        (
            config.FAISS_PATH,
            config.CHUNKS_PATH,
            config.DOCUMENTS_PATH,
            config.BM25_PATH,
            config.STORAGE_LOCK_PATH,
        ) = self._original_paths
        clear_bm25_cache()
        self._temp_dir.cleanup()

    def test_validate_index_chunks_detects_mismatch(self) -> None:
        index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
        index.add(np.random.rand(2, config.EMBEDDING_DIMENSION).astype("float32"))
        with self.assertRaises(StorageConsistencyError):
            validate_index_chunks(index, [{}])

    def test_save_and_load_round_trip(self) -> None:
        index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
        vectors = np.random.rand(1, config.EMBEDDING_DIMENSION).astype("float32")
        index.add(vectors)
        chunks = [
            {
                "text": "Sample chunk",
                "page": 1,
                "source": "sample.pdf",
                "file_hash": "abc",
                "chunk_id": "123",
            }
        ]
        documents = {"abc": "sample.pdf"}
        bm25_state = build_bm25_state(chunks)
        save_ingestion_state(index, chunks, documents, bm25_state=bm25_state)
        loaded_index, loaded_chunks = load_index_and_chunks()
        self.assertIsNotNone(loaded_index)
        self.assertEqual(len(loaded_chunks), 1)
        self.assertEqual(loaded_index.ntotal, 1)

    def test_rebuild_index_from_chunks(self) -> None:
        chunks = [
            {"text": "First chunk about AI.", "chunk_id": "1"},
            {"text": "Second chunk about healthcare.", "chunk_id": "2"},
        ]

        def embed_fn(texts):
            vectors = np.random.rand(len(texts), config.EMBEDDING_DIMENSION).astype("float32")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            return vectors / np.maximum(norms, 1e-12)

        index = rebuild_index_from_chunks(chunks, embed_fn)
        self.assertEqual(index.ntotal, 2)
        self.assertIsInstance(index, faiss.IndexFlatIP)

    def test_clear_storage(self) -> None:
        index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
        save_ingestion_state(index, [], {}, bm25_state=None)
        clear_storage()
        self.assertFalse(os.path.exists(config.FAISS_PATH))
        self.assertFalse(os.path.exists(config.BM25_PATH))

    @patch("services.ingestion.extract_pdf_pages")
    @patch("services.ingestion.semantic_chunk")
    @patch("services.ingestion.embedding_model.encode")
    def test_concurrent_ingest_does_not_corrupt_state(
        self,
        mock_encode: MagicMock,
        mock_semantic_chunk: MagicMock,
        mock_extract: MagicMock,
    ) -> None:
        from tests.helpers import FakeUpload, build_text_pdf
        from services.ingestion import ingest_pdf

        mock_extract.side_effect = lambda uploaded: [
            {"page": 1, "text": f"Content for {uploaded.name}"}
        ]
        mock_semantic_chunk.side_effect = lambda text: [text]
        mock_encode.side_effect = lambda texts, **kwargs: np.array(
            [
                [1.0, 0.0] + [0.0] * (config.EMBEDDING_DIMENSION - 2)
                for _ in texts
            ],
            dtype="float32",
        )

        errors: list[Exception] = []

        def ingest_once(name: str, content: bytes) -> None:
            try:
                upload = FakeUpload(name=name, data=content)
                file_hash = hashlib.sha256(content).hexdigest()
                ingest_pdf(upload, file_hash)
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(
                target=ingest_once,
                args=(f"doc-{idx}.pdf", build_text_pdf(f"Paper {idx}")),
            )
            for idx in range(3)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        self.assertEqual(errors, [])
        loaded_index, loaded_chunks = load_index_and_chunks()
        self.assertIsNotNone(loaded_index)
        self.assertEqual(loaded_index.ntotal, len(loaded_chunks))
        self.assertEqual(len(loaded_chunks), 3)


class StartupTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_validate_groq_api_key_fails_without_key(self) -> None:
        from services.startup import validate_groq_api_key

        with self.assertRaises(RuntimeError) as ctx:
            validate_groq_api_key()
        self.assertIn("GROQ_API_KEY", str(ctx.exception))

    @patch.dict(os.environ, {"GROQ_API_KEY": "your_groq_api_key_here"}, clear=True)
    def test_validate_groq_api_key_rejects_placeholder(self) -> None:
        from services.startup import validate_groq_api_key

        with self.assertRaises(RuntimeError):
            validate_groq_api_key()


if __name__ == "__main__":
    unittest.main()
