"""
Section-aware chunker for approved clause playbooks.

Strategy (BRD 15 - "simple chunking strategy"):
1. Read the playbook file and its front-matter header (playbook_id, version, status ...).
2. Reject anything whose status is not APPROVED (BRD 5.1: compare only with approved playbooks).
3. Split the body on "## " headings so a chunk never mixes two clause rules.
4. Split each section with a character splitter: CHUNK_SIZE (500-800) and
   CHUNK_OVERLAP (50-100). A section shorter than CHUNK_SIZE stays one chunk.
5. Every chunk keeps the exact source text plus metadata needed for citations
   (playbook, version, rule id, clause type, character offsets, content hash).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from app.config import get_settings

SUPPORTED_PLAYBOOK_EXTENSIONS = {".md", ".txt"}
GLOBAL_SCOPE = "GLOBAL"

_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_RULE_HEADING_RE = re.compile(r"^##\s+RULE\s+(?P<rule_id>[A-Za-z0-9\-_.]+)\s*\|\s*(?P<name>.+?)\s*$")
_HEADING_RE = re.compile(r"^##\s+(?P<name>.+?)\s*$")


class PlaybookError(Exception):
    """Raised when a playbook file is missing, unsupported, unapproved or malformed."""


class PlaybookMetadata(BaseModel):
    playbook_id: str
    title: str
    version: str
    status: str
    approved_by: str = ""
    effective_date: str = ""
    matter_scope: str = GLOBAL_SCOPE
    source_file: str


class Chunk(BaseModel):
    chunk_id: str
    text: str = Field(min_length=1)
    metadata: dict[str, str | int | float | bool]

    @property
    def length(self) -> int:
        return len(self.text)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def normalize_clause_key(name: str) -> str:
    """'Limitation of Liability' -> 'limitation_of_liability'. Used for exact filtering."""
    key = re.sub(r"[^a-z0-9]+", "_", name.strip().lower())
    return key.strip("_")


def _parse_front_matter(raw: str) -> tuple[dict[str, str], str, int]:
    """
    Parse a simple 'key: value' front-matter block.
    Returns (fields, body, body_offset) where body_offset is the character
    position of the body inside the original file (for citation offsets).
    """
    match = _FRONT_MATTER_RE.match(raw)
    if not match:
        raise PlaybookError("Playbook has no front-matter header (--- ... ---).")
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if not line.strip() or line.strip().startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        fields[key.strip().lower()] = value.strip().strip('"').strip("'")
    return fields, raw[match.end():], match.end()


def _split_sections(body: str) -> list[tuple[str, str, str, int]]:
    """
    Split the body on '## ' headings.
    Returns a list of (heading_name, rule_id, section_text, offset_in_body).
    Text before the first '## ' heading becomes the 'Overview' section.
    """
    sections: list[tuple[str, str, str, int]] = []
    starts = [m.start() for m in re.finditer(r"^##\s+", body, flags=re.MULTILINE)]
    boundaries = [0] + starts + [len(body)]

    for i in range(len(boundaries) - 1):
        start, end = boundaries[i], boundaries[i + 1]
        text = body[start:end]
        if not text.strip():
            continue
        first_line = text.strip().splitlines()[0]
        rule_match = _RULE_HEADING_RE.match(first_line)
        heading_match = _HEADING_RE.match(first_line)
        if rule_match:
            name, rule_id = rule_match.group("name"), rule_match.group("rule_id")
        elif heading_match:
            name, rule_id = heading_match.group("name"), ""
        else:
            name, rule_id = "Overview", ""
        # Strip surrounding whitespace but keep accurate offsets.
        lead = len(text) - len(text.lstrip())
        sections.append((name, rule_id, text.strip(), start + lead))
    return sections


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
def load_playbook(path: str | Path) -> tuple[PlaybookMetadata, str, int]:
    """Read and validate a playbook file. Returns (metadata, body, body_offset)."""
    path = Path(path)
    if not path.is_file():
        raise PlaybookError(f"Playbook not found: {path}")
    if path.suffix.lower() not in SUPPORTED_PLAYBOOK_EXTENSIONS:
        raise PlaybookError(f"Unsupported playbook type '{path.suffix}'. Use .md or .txt.")

    raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    fields, body, body_offset = _parse_front_matter(raw)

    for required in ("playbook_id", "title", "version", "status"):
        if not fields.get(required):
            raise PlaybookError(f"Playbook front-matter is missing '{required}': {path.name}")

    if fields["status"].upper() != "APPROVED":
        raise PlaybookError(
            f"Playbook {fields['playbook_id']} has status '{fields['status']}'. "
            "Only APPROVED playbooks may be indexed."
        )

    meta = PlaybookMetadata(
        playbook_id=fields["playbook_id"],
        title=fields["title"],
        version=fields["version"],
        status="APPROVED",
        approved_by=fields.get("approved_by", ""),
        effective_date=fields.get("effective_date", ""),
        matter_scope=fields.get("matter_scope", GLOBAL_SCOPE) or GLOBAL_SCOPE,
        source_file=path.name,
    )
    return meta, body, body_offset


def chunk_playbook(
    path: str | Path,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> tuple[PlaybookMetadata, list[Chunk]]:
    """Chunk one approved playbook into citation-ready chunks."""
    settings = get_settings()
    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap or settings.chunk_overlap
    if not (500 <= size <= 800 and 50 <= overlap <= 100):
        raise PlaybookError("Chunk size must be 500-800 and overlap 50-100 characters (BRD 15).")

    meta, body, body_offset = load_playbook(path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        keep_separator=False,
    )

    chunks: list[Chunk] = []
    for section_index, (heading, rule_id, section_text, section_offset) in enumerate(_split_sections(body)):
        pieces = [section_text] if len(section_text) <= size else splitter.split_text(section_text)
        search_from = 0
        for piece_index, piece in enumerate(pieces):
            piece = piece.strip()
            if not piece:
                continue
            local = section_text.find(piece, search_from)
            if local < 0:  # should not happen; fall back to sequential position
                local = search_from
            search_from = local + max(1, len(piece) - overlap)

            char_start = body_offset + section_offset + local
            char_end = char_start + len(piece)
            rule_part = rule_id or f"SEC{section_index:02d}"
            chunk_id = f"{meta.playbook_id}::v{meta.version}::{rule_part}::{piece_index:02d}"

            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=piece,
                    metadata={
                        "source_type": "PLAYBOOK",
                        "playbook_id": meta.playbook_id,
                        "playbook_title": meta.title,
                        "version": meta.version,
                        "status": meta.status,
                        "approved_by": meta.approved_by,
                        "effective_date": meta.effective_date,
                        "matter_id": meta.matter_scope,
                        "source_file": meta.source_file,
                        "rule_id": rule_id,
                        "clause_type": heading if rule_id else "",
                        "clause_key": normalize_clause_key(heading) if rule_id else "",
                        "section_heading": heading,
                        "section_index": section_index,
                        "chunk_index": piece_index,
                        "chunks_in_section": len(pieces),
                        "char_start": char_start,
                        "char_end": char_end,
                        "char_count": len(piece),
                        "content_hash": hashlib.sha256(piece.encode("utf-8")).hexdigest()[:16],
                    },
                )
            )

    if not chunks:
        raise PlaybookError(f"Playbook {meta.playbook_id} produced no chunks.")
    return meta, chunks


def embedding_text(chunk: Chunk) -> str:
    """
    Text that is embedded for a chunk. A continuation chunk (2nd+ piece of a long
    section) gets its section heading prepended so it still retrieves for that
    clause type. The STORED text stays exact for citations.
    """
    heading = str(chunk.metadata.get("section_heading", ""))
    if heading and heading not in chunk.text.splitlines()[0]:
        return f"{heading}\n{chunk.text}"
    return chunk.text
