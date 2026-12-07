"""Document ingestion: text-based PDF (PyMuPDF) and structured CSV/JSON (pandas)."""

from __future__ import annotations

from pathlib import Path

from app.ingestion.pdf_parser import DocumentParseError, ParsedDocument, parse_pdf
from app.ingestion.structured_parser import ParsedStructuredContract, parse_structured


def parse_document(source: str | Path | bytes, filename: str) -> ParsedDocument | ParsedStructuredContract:
    """Dispatch to the right parser by file extension (validate the file first with core.security)."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return parse_pdf(source, filename)
    if ext in {".csv", ".json"}:
        return parse_structured(source, filename)
    raise DocumentParseError(f"Unsupported file type '{ext}'.", code="UNSUPPORTED_TYPE")


__all__ = ["DocumentParseError", "ParsedDocument", "ParsedStructuredContract", "parse_document"]
