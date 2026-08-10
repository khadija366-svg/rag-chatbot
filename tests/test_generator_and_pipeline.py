"""Tests for generation and query pipeline."""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

import faiss
import numpy as np

import config
from services.generator import build_context_blocks, generate_answer
from services.query_pipeline import QueryPipeline, run_query


class GeneratorTests(unittest.TestCase):
    @patch("services.generator._get_client")
    @patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}, clear=False)
    def test_generate_answer_uses_groq(self, mock_get_client: MagicMock) -> None:
        client = MagicMock()
        response = MagicMock()
        response.choices = [MagicMock(message=MagicMock(content="Grounded answer [1]"))]
        client.chat.completions.create.return_value = response
        mock_get_client.return_value = client

        docs = [{"text": "AI in healthcare.", "source": "ai.pdf", "page": 2, "chunk_id": "abc"}]
        answer = generate_answer("How is AI used?", docs)
        self.assertIn("Grounded answer", answer)
        client.chat.completions.create.assert_called_once()
        call_kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["max_tokens"], config.GROQ_MAX_TOKENS)

    def test_build_context_blocks_includes_metadata(self) -> None:
        docs = [{"text": "Sample", "source": "ai.pdf", "page": 2, "chunk_id": "abc"}]
        context = build_context_blocks(docs)
        self.assertIn("Source: ai.pdf", context)
        self.assertIn("Page: 2", context)


class QueryPipelineTests(unittest.TestCase):
    @patch("services.query_pipeline.generate_answer")
    @patch("services.query_pipeline.rerank")
    @patch("services.query_pipeline.HybridRetriever")
    @patch("services.query_pipeline.get_bm25_retriever")
    def test_pipeline_skips_llm_without_evidence(
        self,
        mock_get_bm25: MagicMock,
        mock_hybrid_cls: MagicMock,
        mock_rerank: MagicMock,
        mock_generate: MagicMock,
    ) -> None:
        mock_get_bm25.return_value = MagicMock()
        mock_hybrid_cls.return_value.retrieve.return_value = [{"text": "doc", "chunk_index": 0}]
        mock_rerank.return_value = [{"text": "doc", "chunk_index": 0, "rerank_score": -10.0}]

        index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
        index.add(np.random.rand(1, config.EMBEDDING_DIMENSION).astype("float32"))
        chunks = [{"text": "doc", "page": 1, "source": "ai.pdf", "chunk_id": "1"}]

        result = QueryPipeline().run("unknown topic", index, chunks)
        self.assertEqual(result.answer, config.NOT_FOUND_MESSAGE)
        self.assertFalse(result.used_llm)
        self.assertEqual(result.candidate_count, 1)
        self.assertEqual(result.source_count, 1)
        mock_generate.assert_not_called()

    @patch("services.query_pipeline.generate_answer")
    @patch("services.query_pipeline.compress_context")
    @patch("services.query_pipeline.rerank")
    @patch("services.query_pipeline.HybridRetriever")
    @patch("services.bm25_retriever.save_bm25_state")
    @patch("services.bm25_retriever.load_bm25_state", return_value=None)
    @patch("services.bm25_retriever.BM25Okapi")
    def test_bm25_not_rebuilt_on_repeated_queries(
        self,
        mock_bm25_okapi: MagicMock,
        mock_load_bm25: MagicMock,
        mock_save_bm25: MagicMock,
        mock_hybrid_cls: MagicMock,
        mock_rerank: MagicMock,
        mock_compress: MagicMock,
        mock_generate: MagicMock,
    ) -> None:
        from services.bm25_retriever import clear_bm25_cache

        clear_bm25_cache()
        mock_bm25_okapi.return_value.get_scores.return_value = [1.0, 0.5]

        chunks = [
            {"text": "AI in healthcare.", "page": 1, "source": "ai.pdf", "chunk_id": "1"},
            {"text": "Deep learning basics.", "page": 2, "source": "ai.pdf", "chunk_id": "2"},
        ]
        index = faiss.IndexFlatIP(config.EMBEDDING_DIMENSION)
        index.add(np.random.rand(len(chunks), config.EMBEDDING_DIMENSION).astype("float32"))

        mock_hybrid_cls.return_value.retrieve.return_value = [{"text": "doc", "chunk_index": 0}]
        mock_rerank.return_value = [{"text": "doc", "chunk_index": 0, "rerank_score": 1.0}]
        mock_compress.return_value = [{"text": "doc", "chunk_index": 0, "rerank_score": 1.0}]
        mock_generate.return_value = "Answer"

        run_query("healthcare", index, chunks)
        run_query("learning", index, chunks)

        self.assertEqual(mock_bm25_okapi.call_count, 1)


if __name__ == "__main__":
    unittest.main()
