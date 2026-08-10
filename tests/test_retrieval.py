"""Tests for retrieval services."""

from __future__ import annotations

import unittest

import faiss
import numpy as np

import config
from services.bm25_retriever import BM25Retriever
from services.hybrid_retriever import reciprocal_rank_fusion
from services.retriever import dense_retrieve


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = [
            {
                "text": "Artificial intelligence is used in healthcare diagnostics.",
                "page": 1,
                "source": "ai.pdf",
                "chunk_id": "a",
            },
            {
                "text": "Deep learning uses neural networks with many layers.",
                "page": 2,
                "source": "dl.pdf",
                "chunk_id": "b",
            },
            {
                "text": "Research methods include literature review and hypothesis testing.",
                "page": 3,
                "source": "research.pdf",
                "chunk_id": "c",
            },
        ]
        self.index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
        self.index.add(np.random.rand(len(self.chunks), config.EMBEDDING_DIMENSION).astype("float32"))

    def test_dense_rejects_empty_query(self) -> None:
        with self.assertRaises(ValueError):
            dense_retrieve("   ", self.index, self.chunks)

    def test_bm25_finds_keyword_match(self) -> None:
        retriever = BM25Retriever(self.chunks)
        results = retriever.retrieve("healthcare diagnostics", top_k=2)
        self.assertTrue(results)
        self.assertIn("healthcare", results[0]["text"].lower())

    def test_rrf_preserves_metadata(self) -> None:
        dense = [{"chunk_index": 0, "text": self.chunks[0]["text"], "dense_score": 0.1}]
        bm25 = [{"chunk_index": 1, "text": self.chunks[1]["text"], "bm25_score": 1.2}]
        fused = reciprocal_rank_fusion(dense, bm25, final_k=2)
        self.assertEqual(len(fused), 2)
        self.assertIn("fusion_score", fused[0])


if __name__ == "__main__":
    unittest.main()
