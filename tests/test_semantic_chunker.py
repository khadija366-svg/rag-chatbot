"""Tests for semantic chunking."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from services.semantic_chunker import semantic_chunk


class SemanticChunkerTests(unittest.TestCase):
    def test_empty_text_returns_empty_list(self) -> None:
        self.assertEqual(semantic_chunk(""), [])
        self.assertEqual(semantic_chunk("   "), [])

    @patch("services.semantic_chunker.semantic_splitter")
    def test_post_processes_large_chunk(self, mock_splitter: MagicMock) -> None:
        mock_splitter.split_text.return_value = ["word " * 400]
        chunks = semantic_chunk("sample " * 400)
        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 1500 for chunk in chunks))

    @patch("services.semantic_chunker.semantic_splitter")
    def test_merges_small_chunks(self, mock_splitter: MagicMock) -> None:
        mock_splitter.split_text.return_value = ["Short.", "Also short."]
        chunks = semantic_chunk("Short. Also short.")
        self.assertEqual(len(chunks), 1)

    @patch("services.semantic_chunker.semantic_splitter")
    def test_deduplicates_identical_chunks(self, mock_splitter: MagicMock) -> None:
        mock_splitter.split_text.return_value = ["Same chunk text here.", "Same chunk text here."]
        chunks = semantic_chunk("Same chunk text here.")
        self.assertEqual(len(chunks), 1)


if __name__ == "__main__":
    unittest.main()
