"""Tests for reranking and context compression."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from services.context_compressor import _select_relevant_sentences, compress_context
from services.evidence_guard import has_sufficient_evidence
from services.reranker import rerank


class RerankAndCompressionTests(unittest.TestCase):
    @patch("services.reranker.get_reranker")
    def test_rerank_orders_by_score(self, mock_get_reranker: MagicMock) -> None:
        model = MagicMock()
        model.predict.return_value = np.array([0.2, 0.9])
        mock_get_reranker.return_value = model
        docs = [
            {"text": "Lower relevance", "chunk_id": "1"},
            {"text": "Higher relevance", "chunk_id": "2"},
        ]
        ranked = rerank("healthcare AI", docs, top_k=2)
        self.assertEqual(ranked[0]["chunk_id"], "2")
        self.assertIn("rerank_score", ranked[0])

    @patch("services.context_compressor.embedding_model")
    def test_compress_context_deduplicates(self, mock_embedder: MagicMock) -> None:
        mock_embedder.encode.return_value = np.array(
            [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]],
            dtype="float32",
        )
        docs = [
            {"text": "AI helps healthcare. AI helps healthcare.", "chunk_id": "1", "page": 1},
            {"text": "AI helps healthcare. AI helps healthcare.", "chunk_id": "2", "page": 1},
        ]
        compressed = compress_context(docs, "healthcare", max_context_chars=1000)
        self.assertEqual(len(compressed), 1)

    def test_select_relevant_sentences_preserves_order(self) -> None:
        sentences = ["First sentence.", "Second sentence.", "Third sentence."]
        text = " ".join(sentences)
        query_embedding = np.array([1.0, 0.0], dtype="float32")
        sentence_embeddings = np.array(
            [
                [0.2, 0.98],  # below threshold
                [0.95, 0.31],  # above threshold
                [0.93, 0.36],  # above threshold
            ],
            dtype="float32",
        )

        with patch(
            "services.context_compressor.embedding_model.encode",
            return_value=sentence_embeddings,
        ):
            selected = _select_relevant_sentences(text, query_embedding)

        self.assertEqual(selected, ["Second sentence.", "Third sentence."])

    def test_evidence_guard_blocks_low_scores(self) -> None:
        self.assertFalse(has_sufficient_evidence([{"rerank_score": -5.0}]))
        self.assertTrue(has_sufficient_evidence([{"rerank_score": 1.0}]))


if __name__ == "__main__":
    unittest.main()
