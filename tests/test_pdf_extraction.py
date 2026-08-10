"""Tests for services.pdf_extraction."""

from __future__ import annotations

import io
import unittest
from unittest.mock import MagicMock, patch

from pdfminer.pdfdocument import PDFPasswordIncorrect

from services.pdf_extraction import (
    EncryptedPdfError,
    OcrRequiredError,
    PdfExtractionError,
    PdfValidationError,
    clean_page_text,
    extract_pdf_pages,
)
from tests.helpers import FakeUpload, build_text_pdf, make_valid_pdf_bytes


LONG_TEXT = (
    "Artificial intelligence is transforming healthcare research and clinical workflows. "
    "Machine learning models can analyze medical literature, support diagnosis, and improve "
    "patient outcomes when used responsibly with human oversight."
)


class CleanPageTextTests(unittest.TestCase):
    def test_removes_cid_artifacts(self) -> None:
        text = "Intro (cid:123) text"
        self.assertEqual(clean_page_text(text), "Intro text")

    def test_joins_hyphenated_line_breaks(self) -> None:
        text = "machine learn-\ning systems"
        self.assertEqual(clean_page_text(text), "machine learning systems")

    def test_preserves_paragraph_breaks(self) -> None:
        text = "Heading\n\nParagraph one.\n\nParagraph two."
        self.assertIn("\n\n", clean_page_text(text))

    def test_collapses_excessive_blank_lines(self) -> None:
        text = "Line one\n\n\n\n\nLine two"
        cleaned = clean_page_text(text)
        self.assertNotIn("\n\n\n", cleaned)

    def test_empty_text_returns_empty_string(self) -> None:
        self.assertEqual(clean_page_text(""), "")
        self.assertEqual(clean_page_text("   \n  "), "")


class ValidationTests(unittest.TestCase):
    def test_rejects_missing_upload(self) -> None:
        with self.assertRaises(PdfValidationError):
            extract_pdf_pages(None)

    def test_rejects_empty_file(self) -> None:
        upload = FakeUpload("paper.pdf", b"")
        with self.assertRaises(PdfValidationError):
            extract_pdf_pages(upload)

    def test_rejects_fake_pdf_extension(self) -> None:
        upload = FakeUpload("paper.pdf", b"not-a-pdf")
        with self.assertRaises(PdfValidationError):
            extract_pdf_pages(upload)

    def test_rejects_non_pdf_extension(self) -> None:
        upload = FakeUpload("paper.txt", make_valid_pdf_bytes())
        with self.assertRaises(PdfValidationError):
            extract_pdf_pages(upload)

    def test_rejects_path_traversal_filename(self) -> None:
        upload = FakeUpload("../secrets/paper.pdf", make_valid_pdf_bytes())
        with self.assertRaises(PdfValidationError):
            extract_pdf_pages(upload)

    @patch("services.pdf_extraction.MAX_PDF_BYTES", 16)
    def test_rejects_oversized_file(self) -> None:
        upload = FakeUpload("paper.pdf", make_valid_pdf_bytes(b"x" * 32))
        with self.assertRaises(PdfValidationError):
            extract_pdf_pages(upload)


class ExtractPdfPagesTests(unittest.TestCase):
    def test_extracts_text_from_generated_pdf(self) -> None:
        upload = FakeUpload("sample.pdf", build_text_pdf(LONG_TEXT))
        pages = extract_pdf_pages(upload)

        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["page"], 1)
        self.assertIn("Artificial intelligence", str(pages[0]["text"]))

    def test_raises_ocr_required_for_image_only_pdf(self) -> None:
        upload = FakeUpload("blank.pdf", build_text_pdf(" "))
        with self.assertRaises(OcrRequiredError):
            extract_pdf_pages(upload)

    @patch("services.pdf_extraction.pdfplumber.open")
    def test_encrypted_pdf_returns_clear_error(self, mock_open: MagicMock) -> None:
        mock_open.side_effect = PDFPasswordIncorrect("")
        upload = FakeUpload("locked.pdf", make_valid_pdf_bytes())

        with self.assertRaises(EncryptedPdfError):
            extract_pdf_pages(upload)

    @patch("services.pdf_extraction.pdfplumber.open")
    def test_corrupted_pdf_returns_clear_error(self, mock_open: MagicMock) -> None:
        mock_open.side_effect = RuntimeError("invalid xref")
        upload = FakeUpload("broken.pdf", make_valid_pdf_bytes())

        with self.assertRaises(PdfExtractionError):
            extract_pdf_pages(upload)

    @patch("services.pdf_extraction.pdfplumber.open")
    def test_zero_page_pdf_rejected(self, mock_open: MagicMock) -> None:
        mock_pdf = MagicMock()
        mock_pdf.__enter__.return_value = mock_pdf
        mock_pdf.__exit__.return_value = False
        mock_pdf.pages = []
        mock_open.return_value = mock_pdf

        upload = FakeUpload("empty-pages.pdf", make_valid_pdf_bytes())
        with self.assertRaises(PdfValidationError):
            extract_pdf_pages(upload)

    @patch("services.pdf_extraction.pdfplumber.open")
    def test_single_bad_page_does_not_fail_document(self, mock_open: MagicMock) -> None:
        good_page = MagicMock()
        good_page.extract_text.return_value = LONG_TEXT

        bad_page = MagicMock()
        bad_page.extract_text.side_effect = RuntimeError("page parse failed")

        mock_pdf = MagicMock()
        mock_pdf.__enter__.return_value = mock_pdf
        mock_pdf.__exit__.return_value = False
        mock_pdf.pages = [bad_page, good_page]
        mock_open.return_value = mock_pdf

        upload = FakeUpload("partial.pdf", make_valid_pdf_bytes())
        pages = extract_pdf_pages(upload)

        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["page"], 2)

    @patch("services.pdf_extraction.pdfplumber.open")
    def test_conservative_header_footer_removal(self, mock_open: MagicMock) -> None:
        repeated_header = "Conference Header 2024"
        page_text = f"{repeated_header}\n{LONG_TEXT}\nFooter note"

        pages = []
        for _ in range(4):
            page = MagicMock()
            page.extract_text.return_value = page_text
            pages.append(page)

        mock_pdf = MagicMock()
        mock_pdf.__enter__.return_value = mock_pdf
        mock_pdf.__exit__.return_value = False
        mock_pdf.pages = pages
        mock_open.return_value = mock_pdf

        upload = FakeUpload("headers.pdf", make_valid_pdf_bytes())
        extracted = extract_pdf_pages(upload)

        self.assertEqual(len(extracted), 4)
        for page in extracted:
            self.assertNotIn(repeated_header, str(page["text"]))
            self.assertIn("Artificial intelligence", str(page["text"]))


class BytesIOUploadTests(unittest.TestCase):
    def test_accepts_bytes_io_with_name(self) -> None:
        pdf_bytes = build_text_pdf(LONG_TEXT)
        upload = io.BytesIO(pdf_bytes)
        upload.name = "memory.pdf"  # type: ignore[attr-defined]

        pages = extract_pdf_pages(upload)
        self.assertEqual(len(pages), 1)


if __name__ == "__main__":
    unittest.main()
