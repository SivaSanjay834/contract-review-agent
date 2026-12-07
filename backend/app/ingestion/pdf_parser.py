"""
Text-based PDF parser (BRD 8: PyMuPDF).

* Uses `import pymupdf` (the old `fitz` alias is deprecated).
* Extracts text block-by-block, so each paragraph becomes one line in
  `full_text` (PDF line-wraps inside a paragraph are joined).
* Tracks page character offsets, so any clause span can be mapped back to the
  page it came from (`page_for_offset`) for citations.
* Scanned / image-only PDFs, encrypted PDFs and oversized PDFs raise
  DocumentParseError with a machine-readable `code`, so the Secure Intake node
  can route the run to manual review (OCR is an optional stretch feature).
* `extract_header_fields` pulls matter id, contract id, title, effective date and
  parties with deterministic regexes; anything not found is reported as missing,
  never guessed (BRD 5.1).
"""

from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path
from typing import Any

import pymupdf
from dateutil import parser as date_parser
from pydantic import BaseModel, Field

MAX_PAGES = 100
MIN_CHARS_PER_PAGE = 40  # below this on average, treat the PDF as scanned / image-only


class DocumentParseError(Exception):
    """Raised when a document cannot be parsed. `code` drives workflow routing."""

    def __init__(self, message: str, code: str = "PARSE_ERROR") -> None:
        super().__init__(message)
        self.code = code


class ParsedPage(BaseModel):
    page_number: int  # 1-based
    text: str
    char_start: int
    char_end: int
    block_count: int


class Party(BaseModel):
    name: str
    role: str | None = None


class HeaderFields(BaseModel):
    title: str | None = None
    matter_id: str | None = None
    contract_ref: str | None = None
    effective_date: date | None = None
    effective_date_text: str | None = None
    parties: list[Party] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    uncertain: list[str] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    source_file: str
    file_type: str = "pdf"
    sha256: str
    size_bytes: int
    page_count: int
    pages: list[ParsedPage]
    full_text: str
    pdf_metadata: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    def page_for_offset(self, offset: int) -> int | None:
        """1-based page number that contains character `offset` of full_text."""
        for page in self.pages:
            if page.char_start <= offset < page.char_end:
                return page.page_number
        if self.pages and offset == self.pages[-1].char_end:
            return self.pages[-1].page_number
        return None

    def find_span(self, quote: str, start: int = 0) -> tuple[int, int] | None:
        """Exact location of `quote` in full_text (whitespace-insensitive fallback)."""
        idx = self.full_text.find(quote, start)
        if idx >= 0:
            return idx, idx + len(quote)
        pattern = r"\s+".join(re.escape(tok) for tok in quote.split())
        m = re.search(pattern, self.full_text[start:])
        return (start + m.start(), start + m.end()) if m else None


# ----------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------
def _clean_block(text: str) -> str:
    text = text.replace("­", "")                    # soft hyphen
    text = re.sub(r"-\n(?=[a-z])", "", text)             # word-hyphen at line end
    text = re.sub(r"\s*\n\s*", " ", text)                # join wrapped lines
    text = re.sub(r"[ \t ]+", " ", text)
    return text.strip()


def parse_pdf(source: str | Path | bytes, filename: str | None = None) -> ParsedDocument:
    """Parse a text-based PDF from a path or raw bytes."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise DocumentParseError(f"PDF not found: {path.name}", code="NOT_FOUND")
        content = path.read_bytes()
        filename = filename or path.name
    else:
        content = source
        filename = filename or "upload.pdf"

    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise DocumentParseError(f"Could not open PDF '{filename}': {exc}", code="CORRUPT_PDF") from exc

    try:
        if doc.needs_pass or doc.is_encrypted:
            raise DocumentParseError("PDF is password-protected or encrypted.", code="ENCRYPTED_PDF")
        if doc.page_count == 0:
            raise DocumentParseError("PDF has no pages.", code="EMPTY_PDF")
        if doc.page_count > MAX_PAGES:
            raise DocumentParseError(
                f"PDF has {doc.page_count} pages; the MVP limit is {MAX_PAGES}.", code="TOO_MANY_PAGES"
            )

        pages: list[ParsedPage] = []
        parts: list[str] = []
        warnings: list[str] = []
        cursor = 0
        page_sep = "\n\n"

        for index, page in enumerate(doc):
            blocks = page.get_text("blocks", sort=True)
            paragraphs = [_clean_block(b[4]) for b in blocks if len(b) > 6 and b[6] == 0]
            paragraphs = [p for p in paragraphs if p]
            page_text = "\n".join(paragraphs)
            if not page_text:
                warnings.append(f"Page {index + 1} has no extractable text.")

            if parts:
                parts.append(page_sep)
                cursor += len(page_sep)
            start = cursor
            parts.append(page_text)
            cursor += len(page_text)
            pages.append(
                ParsedPage(
                    page_number=index + 1,
                    text=page_text,
                    char_start=start,
                    char_end=cursor,
                    block_count=len(paragraphs),
                )
            )

        full_text = "".join(parts)
        text_chars = sum(len(p.text) for p in pages)
        if text_chars / max(1, len(pages)) < MIN_CHARS_PER_PAGE:
            raise DocumentParseError(
                "PDF has little or no extractable text (scanned/image PDF). OCR is out of MVP scope; "
                "route to manual review.",
                code="NOT_TEXT_BASED",
            )

        meta = {k: v for k, v in (doc.metadata or {}).items() if v}
        return ParsedDocument(
            source_file=filename,
            sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content),
            page_count=doc.page_count,
            pages=pages,
            full_text=full_text,
            pdf_metadata=meta,
            warnings=warnings,
        )
    finally:
        doc.close()


# ----------------------------------------------------------------------
# Header extraction (deterministic, no LLM)
# ----------------------------------------------------------------------
_MATTER_RE = re.compile(r"\bMatter\s*ID\s*[:#]\s*([A-Za-z0-9_\-]+)", re.IGNORECASE)
_CONTRACT_RE = re.compile(r"\bContract\s*ID\s*[:#]\s*([A-Za-z0-9_\-]+)", re.IGNORECASE)
_DATE_RE = re.compile(
    r"\b(?:made|entered\s+into|dated)\s+(?:on|as\s+of)?\s*"
    r"(?P<date>\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+,?\s+\d{4}|[A-Za-z]+\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)
_PARTY_RE = re.compile(
    r"^\(\s*\d+\s*\)\s*(?P<name>[^,\n]+?),.*?\(\s*[\"“](?P<role>[A-Za-z][A-Za-z ]{1,40})[\"”]\s*\)",
    re.MULTILINE,
)


def extract_header_fields(full_text: str, max_chars: int = 3000) -> HeaderFields:
    head = full_text[:max_chars]
    fields = HeaderFields()

    first_line = next((ln.strip() for ln in head.splitlines() if ln.strip()), "")
    fields.title = first_line[:250] or None

    if m := _MATTER_RE.search(head):
        fields.matter_id = m.group(1)
    if m := _CONTRACT_RE.search(head):
        fields.contract_ref = m.group(1)

    if m := _DATE_RE.search(head):
        raw = m.group("date")
        fields.effective_date_text = raw
        try:
            fields.effective_date = date_parser.parse(raw, dayfirst=True).date()
        except (ValueError, OverflowError):
            fields.uncertain.append("effective_date")

    for m in _PARTY_RE.finditer(head):
        fields.parties.append(Party(name=m.group("name").strip(), role=m.group("role").strip()))

    for name in ("title", "matter_id", "contract_ref", "effective_date_text"):
        if not getattr(fields, name):
            fields.missing.append(name)
    if not fields.parties:
        fields.missing.append("parties")
    elif len(fields.parties) < 2:
        fields.uncertain.append("parties")
    return fields
