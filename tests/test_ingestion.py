"""Tests for ingestion behavior."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

import config
from services.ingestion import ingest_pdf
from tests.helpers import FakeUpload, build_text_pdf
from utils.storage import load_documents, load_index_and_chunks

LONG_TEXT = (
    "Artificial intelligence is transforming healthcare research and clinical workflows. "
    "Machine learning models can analyze medical literature, support diagnosis, and improve "
    "patient outcomes when used responsibly with human oversight."
)


class IngestionTests(unittest.TestCase):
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

    def tearDown(self) -> None:
        (
            config.FAISS_PATH,
            config.CHUNKS_PATH,
            config.DOCUMENTS_PATH,
            config.BM25_PATH,
            config.STORAGE_LOCK_PATH,
        ) = self._original_paths
        self._temp_dir.cleanup()

    @patch("services.ingestion.semantic_chunk")
    @patch("services.ingestion.embedding_model")
    def test_duplicate_document_is_not_reembedded(
        self,
        mock_embedder,
        mock_semantic_chunk,
    ) -> None:
        mock_semantic_chunk.return_value = ["Chunk one with enough length for testing."]
        mock_embedder.encode.return_value = __import__("numpy").random.rand(
            1, config.EMBEDDING_DIMENSION
        ).astype("float32")

        upload = FakeUpload("sample.pdf", build_text_pdf(LONG_TEXT))
        file_hash = "duplicate-hash"

        first_ok, _ = ingest_pdf(upload, file_hash)
        second_ok, message = ingest_pdf(upload, file_hash)

        self.assertTrue(first_ok)
        self.assertTrue(second_ok)
        self.assertIn("already processed", message.lower())
        self.assertEqual(mock_embedder.encode.call_count, 1)

    @patch("services.ingestion.semantic_chunk")
    @patch("services.ingestion.embedding_model")
    def test_successful_ingestion_persists_aligned_index(
        self,
        mock_embedder,
        mock_semantic_chunk,
    ) -> None:
        mock_semantic_chunk.return_value = ["Chunk one with enough length for testing."]
        mock_embedder.encode.return_value = __import__("numpy").random.rand(
            1, config.EMBEDDING_DIMENSION
        ).astype("float32")

        upload = FakeUpload("sample.pdf", build_text_pdf(LONG_TEXT))
        ok, _ = ingest_pdf(upload, "hash-1")
        self.assertTrue(ok)

        index, chunks = load_index_and_chunks()
        self.assertIsNotNone(index)
        self.assertEqual(index.ntotal, len(chunks))
        self.assertEqual(load_documents()["hash-1"], "sample.pdf")


if __name__ == "__main__":
    unittest.main()
