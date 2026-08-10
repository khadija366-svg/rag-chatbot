"""Raw PDF extraction, validation, and text cleaning."""

from __future__ import annotations

import io
import logging
import re
import unicodedata
from typing import Any

import pdfplumber
from pdfminer.pdfdocument import PDFEncryptionError, PDFPasswordIncorrect

logger = logging.getLogger(__name__)

MAX_PDF_BYTES = 50 * 1024 * 1024
MAX_PAGE_COUNT = 500
MIN_USABLE_TEXT_CHARS = 100
MIN_MEAN_CHARS_PER_PAGE = 20
MAX_FILENAME_LENGTH = 255
PDF_MAGIC = b"%PDF"
HEADER_FOOTER_MIN_PAGE_RATIO = 0.6
HEADER_FOOTER_MAX_LINE_CHARS = 120
HEADER_FOOTER_MIN_PAGES = 3

CID_PATTERN = re.compile(r"\(cid:\d+\)", re.IGNORECASE)
ZERO_WIDTH_PATTERN = re.compile(r"[\u200b-\u200d\ufeff\u2060\u180e]")
HYPHEN_LINE_BREAK_PATTERN = re.compile(r"(\w)-\n(\w)", re.MULTILINE)
PAGE_NUMBER_LINE_PATTERN = re.compile(r"^\s*\d{1,4}\s*$")
WHITESPACE_PATTERN = re.compile(r"[ \t]+")


class PdfExtractionError(Exception):
    """Raised when PDF extraction fails with a user-safe message."""


class PdfValidationError(PdfExtractionError):
    """Raised when an uploaded PDF fails validation."""


class OcrRequiredError(PdfExtractionError):
    """Raised when a PDF has no meaningful extractable text."""


class EncryptedPdfError(PdfExtractionError):
    """Raised when a PDF is password-protected or encrypted."""


def extract_pdf_pages(uploaded_file: Any) -> list[dict[str, int | str]]:
    """
    Validate, extract, and clean text from a PDF upload.

    Returns:
        [{"page": 1, "text": "..."}, ...]

    Raises:
        PdfValidationError: Invalid or unsupported upload.
        EncryptedPdfError: Password-protected PDF.
        OcrRequiredError: Scanned or image-only PDF.
        PdfExtractionError: Other extraction failures.
    """
    filename = _get_filename(uploaded_file)
    file_bytes = _validate_upload(uploaded_file, filename)

    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            page_count = len(pdf.pages)
            if page_count == 0:
                raise PdfValidationError("The PDF contains no pages.")

            if page_count > MAX_PAGE_COUNT:
                raise PdfValidationError(
                    f"The PDF exceeds the maximum supported page count ({MAX_PAGE_COUNT})."
                )

            raw_pages: list[dict[str, int | str]] = []
            for page_number, page in enumerate(pdf.pages, start=1):
                try:
                    page_text = page.extract_text() or ""
                except Exception as exc:
                    logger.warning(
                        "Failed to extract page %s from %s: %s",
                        page_number,
                        filename,
                        exc,
                    )
                    page_text = ""

                raw_pages.append(
                    {
                        "page": page_number,
                        "text": page_text,
                    }
                )
    except (PDFPasswordIncorrect, PDFEncryptionError) as exc:
        logger.warning("Encrypted PDF rejected: %s (%s)", filename, exc)
        raise EncryptedPdfError(
            "This PDF is password-protected or encrypted. "
            "Please upload an unlocked PDF."
        ) from exc
    except PdfExtractionError:
        raise
    except Exception as exc:
        logger.exception("Failed to open PDF: %s", filename)
        raise PdfExtractionError(
            "Unable to read the PDF. The file may be corrupted or invalid."
        ) from exc

    headers, footers = _detect_repeated_edge_lines(raw_pages)
    page_number_lines = _detect_repeated_page_numbers(raw_pages)
    footers = footers | page_number_lines
    page_texts: list[dict[str, int | str]] = []

    for item in raw_pages:
        stripped_text = _strip_edge_lines(str(item["text"]), headers, footers)
        cleaned_text = clean_page_text(stripped_text)
        if cleaned_text:
            page_texts.append(
                {
                    "page": int(item["page"]),
                    "text": cleaned_text,
                }
            )

    total_text = "\n".join(str(item["text"]) for item in page_texts)
    if len(total_text.strip()) < MIN_USABLE_TEXT_CHARS:
        raise OcrRequiredError(
            "This PDF does not contain enough readable text. "
            "It may be scanned or image-only; OCR is required."
        )

    if page_count >= HEADER_FOOTER_MIN_PAGES:
        mean_chars = sum(len(str(item["text"])) for item in page_texts) / page_count
        if mean_chars < MIN_MEAN_CHARS_PER_PAGE:
            raise OcrRequiredError(
                "This PDF appears to contain very little extractable text. "
                "It may be scanned or image-only; OCR is required."
            )

    logger.info(
        "Extracted %s usable pages from %s (total pages: %s)",
        len(page_texts),
        filename,
        page_count,
    )
    return page_texts


def clean_page_text(text: str) -> str:
    """Conservatively normalize extracted page text."""
    if not text:
        return ""

    cleaned = CID_PATTERN.sub(" ", text)
    cleaned = ZERO_WIDTH_PATTERN.sub("", cleaned)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = HYPHEN_LINE_BREAK_PATTERN.sub(_join_hyphenated_line_break, cleaned)

    lines: list[str] = []
    blank_run = 0
    for raw_line in cleaned.splitlines():
        line = WHITESPACE_PATTERN.sub(" ", raw_line).strip()
        if not line:
            blank_run += 1
            if blank_run <= 1:
                lines.append("")
            continue

        blank_run = 0
        lines.append(line)

    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()

    return "\n".join(lines)


def _join_hyphenated_line_break(match: re.Match[str]) -> str:
    left = match.group(1)
    right = match.group(2)
    if right and right[0].islower():
        return f"{left}{right}"
    return match.group(0)


def _get_filename(uploaded_file: Any) -> str:
    filename = getattr(uploaded_file, "name", None) or "document.pdf"
    return str(filename)


def _validate_upload(uploaded_file: Any, filename: str) -> bytes:
    if uploaded_file is None:
        raise PdfValidationError("No file was uploaded.")

    _validate_filename(filename)

    file_bytes = _read_file_bytes(uploaded_file)
    if not file_bytes:
        raise PdfValidationError("The uploaded file is empty.")

    if len(file_bytes) > MAX_PDF_BYTES:
        max_mb = MAX_PDF_BYTES // (1024 * 1024)
        raise PdfValidationError(
            f"The PDF is too large. Maximum supported size is {max_mb} MB."
        )

    if not file_bytes.lstrip().startswith(PDF_MAGIC):
        raise PdfValidationError(
            "The uploaded file is not a valid PDF."
        )

    return file_bytes


def _validate_filename(filename: str) -> None:
    if not filename or not filename.strip():
        raise PdfValidationError("The uploaded file must have a filename.")

    if len(filename) > MAX_FILENAME_LENGTH:
        raise PdfValidationError("The uploaded filename is too long.")

    basename = filename.replace("\\", "/").split("/")[-1]
    if basename != filename or ".." in filename:
        raise PdfValidationError("The uploaded filename is invalid.")

    if not basename.lower().endswith(".pdf"):
        raise PdfValidationError("Only PDF files are supported.")


def _read_file_bytes(uploaded_file: Any) -> bytes:
    if hasattr(uploaded_file, "getvalue"):
        data = uploaded_file.getvalue()
    elif isinstance(uploaded_file, (bytes, bytearray)):
        data = bytes(uploaded_file)
    elif hasattr(uploaded_file, "read"):
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        data = uploaded_file.read()
    else:
        raise PdfValidationError("Invalid file upload.")

    if hasattr(uploaded_file, "seek"):
        try:
            uploaded_file.seek(0)
        except Exception:
            logger.debug("Could not reset upload stream position", exc_info=True)

    if not isinstance(data, (bytes, bytearray)):
        raise PdfValidationError("Invalid file upload.")

    return bytes(data)


def _detect_repeated_edge_lines(
    pages: list[dict[str, int | str]],
) -> tuple[set[str], set[str]]:
    """Detect conservative repeated header/footer candidates."""
    if len(pages) < HEADER_FOOTER_MIN_PAGES:
        return set(), set()

    first_lines: list[str] = []
    last_lines: list[str] = []

    for page in pages:
        lines = [line.strip() for line in str(page["text"]).splitlines() if line.strip()]
        if not lines:
            continue
        first_lines.append(lines[0])
        last_lines.append(lines[-1])

    threshold = max(HEADER_FOOTER_MIN_PAGES, int(len(pages) * HEADER_FOOTER_MIN_PAGE_RATIO))

    headers = {
        line
        for line in first_lines
        if first_lines.count(line) >= threshold
        and len(line) <= HEADER_FOOTER_MAX_LINE_CHARS
    }
    footers = {
        line
        for line in last_lines
        if last_lines.count(line) >= threshold
        and len(line) <= HEADER_FOOTER_MAX_LINE_CHARS
    }
    return headers, footers


def _detect_repeated_page_numbers(
    pages: list[dict[str, int | str]],
) -> set[str]:
    """Detect standalone page-number lines repeated across many pages."""
    if len(pages) < HEADER_FOOTER_MIN_PAGES:
        return set()

    candidates: list[str] = []
    for page in pages:
        lines = [line.strip() for line in str(page["text"]).splitlines() if line.strip()]
        if not lines:
            continue
        for line in (lines[0], lines[-1]):
            if PAGE_NUMBER_LINE_PATTERN.match(line):
                candidates.append(line)

    threshold = max(HEADER_FOOTER_MIN_PAGES, int(len(pages) * HEADER_FOOTER_MIN_PAGE_RATIO))
    return {
        line
        for line in candidates
        if candidates.count(line) >= threshold
    }


def _strip_edge_lines(text: str, headers: set[str], footers: set[str]) -> str:
    if not text:
        return text

    lines = text.splitlines()
    if not lines:
        return text

    if lines[0].strip() in headers:
        lines = lines[1:]
    if lines and lines[-1].strip() in footers:
        lines = lines[:-1]

    return "\n".join(lines)
