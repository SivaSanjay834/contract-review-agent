"""
Playbook indexer: chunk -> embed -> store, plus an index manifest.

* Only APPROVED playbooks are indexed (enforced in chunker.load_playbook).
* At most MAX_PLAYBOOKS (3) knowledge documents (BRD 5).
* Re-indexing a playbook first removes all its old chunks, so exactly one
  approved version per playbook is active in the index.
* A JSON manifest (vector_store/index_manifest.json) records what was indexed,
  with which model and chunking settings. The database layer will later load it
  into the KnowledgeDocument table.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.config import get_settings
from app.rag.chunker import SUPPORTED_PLAYBOOK_EXTENSIONS, PlaybookError, chunk_playbook, embedding_text
from app.rag.embedder import get_embedder
from app.rag.vector_store import get_vector_store

logger = logging.getLogger(__name__)

MANIFEST_NAME = "index_manifest.json"


class IndexReport(BaseModel):
    playbook_id: str
    title: str
    version: str
    source_file: str
    matter_scope: str
    chunk_count: int
    min_chunk_chars: int
    max_chunk_chars: int
    removed_old_chunks: int
    embedding_model: str
    embedding_dimension: int
    chunk_size: int
    chunk_overlap: int
    collection: str
    indexed_at: str
    chunk_ids: list[str]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def index_playbook(path: str | Path) -> IndexReport:
    """Index a single approved playbook file and return a report."""
    settings = get_settings()
    embedder = get_embedder()
    store = get_vector_store()

    meta, chunks = chunk_playbook(path)
    vectors = embedder.embed_documents([embedding_text(c) for c in chunks])

    removed = store.delete_playbook(meta.playbook_id)
    store.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[
            {**c.metadata, "embedding_model": settings.embedding_model_name, "indexed_at": _now()}
            for c in chunks
        ],
    )

    sizes = [c.length for c in chunks]
    report = IndexReport(
        playbook_id=meta.playbook_id,
        title=meta.title,
        version=meta.version,
        source_file=meta.source_file,
        matter_scope=meta.matter_scope,
        chunk_count=len(chunks),
        min_chunk_chars=min(sizes),
        max_chunk_chars=max(sizes),
        removed_old_chunks=removed,
        embedding_model=settings.embedding_model_name,
        embedding_dimension=len(vectors[0]),
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        collection=settings.chroma_collection,
        indexed_at=_now(),
        chunk_ids=[c.chunk_id for c in chunks],
    )
    logger.info("Indexed %s v%s: %d chunks", meta.playbook_id, meta.version, len(chunks))
    return report


def discover_playbooks(directory: str | Path | None = None) -> list[Path]:
    directory = Path(directory) if directory else get_settings().playbook_dir
    if not directory.is_dir():
        raise PlaybookError(f"Playbook directory not found: {directory}")
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_PLAYBOOK_EXTENSIONS and not p.name.startswith(".")
    )


def index_directory(directory: str | Path | None = None, reset: bool = False) -> list[IndexReport]:
    """Index every approved playbook in the folder (max 3) and write the manifest."""
    settings = get_settings()
    files = discover_playbooks(directory)
    if not files:
        raise PlaybookError("No playbook files (.md/.txt) found to index.")
    if len(files) > settings.max_playbooks:
        raise PlaybookError(
            f"Found {len(files)} playbooks; the MVP allows at most {settings.max_playbooks} (BRD 5)."
        )

    store = get_vector_store()
    if reset:
        store.reset()

    reports: list[IndexReport] = []
    errors: list[dict[str, str]] = []
    for f in files:
        try:
            reports.append(index_playbook(f))
        except PlaybookError as exc:  # e.g. a DRAFT playbook: skip it, keep going
            logger.warning("Skipped %s: %s", f.name, exc)
            errors.append({"file": f.name, "error": str(exc)})

    write_manifest(reports, errors)
    return reports


def write_manifest(reports: list[IndexReport], errors: list[dict[str, str]] | None = None) -> Path:
    settings = get_settings()
    settings.vector_store_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "generated_at": _now(),
        "config": settings.safe_snapshot(),
        "knowledge_documents": [r.model_dump() for r in reports],
        "skipped": errors or [],
    }
    path = settings.vector_store_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def read_manifest() -> dict[str, Any] | None:
    path = get_settings().vector_store_dir / MANIFEST_NAME
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
