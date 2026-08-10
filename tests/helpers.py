"""Shared helpers for PDF extraction tests."""

from __future__ import annotations

import io
from dataclasses import dataclass


@dataclass
class FakeUpload:
    name: str
    data: bytes

    @property
    def size(self) -> int:
        return len(self.data)

    def getvalue(self) -> bytes:
        return self.data

    def read(self) -> bytes:
        return self.data

    def seek(self, position: int) -> None:
        return None


def make_valid_pdf_bytes(body: bytes = b"1 0 obj\n<<>>\nendobj\n") -> bytes:
    """Return bytes that pass PDF magic-byte validation."""
    return b"%PDF-1.4\n" + body


def build_text_pdf(text: str) -> bytes:
    """
    Build a minimal valid PDF containing *text*.

    Offsets are computed dynamically so the file opens with pdfplumber.
    """
    stream = (
        "BT /F1 12 Tf 50 700 Td ("
        + _escape_pdf_text(text)
        + ") Tj ET"
    ).encode("latin-1", errors="replace")
    stream_header = f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
    stream_obj = stream_header + stream + b"\nendstream"

    parts: list[bytes] = []
    offsets: list[int] = []

    def add(chunk: bytes) -> None:
        offsets.append(sum(len(part) for part in parts))
        parts.append(chunk)

    add(b"%PDF-1.4\n")
    add(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    add(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
    add(
        b"3 0 obj\n"
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\n"
        b"endobj\n"
    )
    add(b"4 0 obj\n" + stream_obj + b"\nendobj\n")
    add(b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    xref_offset = sum(len(part) for part in parts)
    xref_lines = ["xref", "0 6", "0000000000 65535 f "]
    for offset in offsets:
        xref_lines.append(f"{offset:010d} 00000 n ")
    xref = "\n".join(xref_lines).encode("ascii") + b"\n"
    parts.append(xref)

    trailer = (
        f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")
    parts.append(trailer)
    return b"".join(parts)


def _escape_pdf_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )
