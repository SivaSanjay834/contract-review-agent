"""
Top-3 retriever with matter isolation and explicit "Insufficient Evidence".

Rules implemented here:
* Always top-3 (BRD 5, 15).
* Only APPROVED playbook chunks; only GLOBAL or same-matter chunks (BRD 13
  "No content from one synthetic matter is retrieved for another matter").
  Isolation is enforced twice: in the Chroma `where` filter AND by re-checking
  every hit afterwards (defence in depth).
* Hits below RELEVANCE_THRESHOLD are kept as visible `candidates` for the demo
  but are NOT used as `evidence`. No evidence -> status INSUFFICIENT_EVIDENCE.
* Embedding / vector-store failures never raise to the caller: status ERROR,
  so the LangGraph router can send the run to the manual-review path (BRD 6).
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.config import get_settings
from app.rag.chunker import GLOBAL_SCOPE, normalize_clause_key
from app.rag.citation import INSUFFICIENT_EVIDENCE, Citation, playbook_citation
from app.rag.embedder import EmbeddingError, get_embedder
from app.rag.vector_store import VectorStoreError, get_vector_store

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 2000
_MATTER_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")

RetrievalStatus = Literal["EVIDENCED", "INSUFFICIENT_EVIDENCE", "ERROR"]


class EvidenceItem(BaseModel):
    rank: int
    label: str
    chunk_id: str
    text: str
    similarity: float
    above_threshold: bool
    metadata: dict[str, Any]
    citation: Citation


class RetrievalResult(BaseModel):
    query: str
    matter_id: str
    clause_type: str | None = None
    playbook_id: str | None = None
    status: RetrievalStatus
    message: str = ""
    evidence: list[EvidenceItem] = Field(default_factory=list, description="Hits that passed the threshold")
    candidates: list[EvidenceItem] = Field(default_factory=list, description="All top-k hits, for transparency")
    top_k: int
    relevance_threshold: float
    embedding_model: str
    retrieved_at: str

    @property
    def is_evidenced(self) -> bool:
        return self.status == "EVIDENCED"

    def citations(self) -> list[Citation]:
        return [e.citation for e in self.evidence]


class RetrievalInputError(ValueError):
    """Bad query or matter id (raised before any retrieval happens)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _build_where(matter_id: str, clause_type: str | None, playbook_id: str | None) -> dict[str, Any]:
    conditions: list[dict[str, Any]] = [
        {"status": "APPROVED"},
        {"matter_id": {"$in": [GLOBAL_SCOPE, matter_id]}},
    ]
    if clause_type:
        conditions.append({"clause_key": normalize_clause_key(clause_type)})
    if playbook_id:
        conditions.append({"playbook_id": playbook_id})
    return {"$and": conditions}


def _validate_inputs(query: str, matter_id: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise RetrievalInputError("Query must be non-empty text.")
    if not isinstance(matter_id, str) or not _MATTER_ID_RE.match(matter_id) or matter_id == GLOBAL_SCOPE:
        raise RetrievalInputError(f"Invalid matter_id '{matter_id}'.")
    return " ".join(query.split())[:MAX_QUERY_CHARS]


def retrieve(
    query: str,
    matter_id: str,
    clause_type: str | None = None,
    playbook_id: str | None = None,
) -> RetrievalResult:
    """
    Retrieve the top-3 approved playbook chunks for `query` within `matter_id`.

    clause_type: optional exact filter, e.g. "Limitation of Liability". When the
                 playbook has no rule for that clause type the result is
                 INSUFFICIENT_EVIDENCE (no fallback to unrelated rules).
    """
    settings = get_settings()
    clean_query = _validate_inputs(query, matter_id)
    base = {
        "query": clean_query,
        "matter_id": matter_id,
        "clause_type": clause_type,
        "playbook_id": playbook_id,
        "top_k": settings.top_k,
        "relevance_threshold": settings.relevance_threshold,
        "embedding_model": settings.embedding_model_name,
        "retrieved_at": _now(),
    }

    try:
        query_vector = get_embedder().embed_query(clean_query)
        hits = get_vector_store().query(
            query_embedding=query_vector,
            n_results=settings.top_k,
            where=_build_where(matter_id, clause_type, playbook_id),
        )
    except (EmbeddingError, VectorStoreError) as exc:
        logger.error("Retrieval failed for matter %s: %s", matter_id, exc)
        return RetrievalResult(status="ERROR", message=f"Retrieval failed: {exc}", **base)

    # Defence in depth: re-check isolation and approval on every hit.
    allowed_scopes = {GLOBAL_SCOPE, matter_id}
    safe_hits = [
        h for h in hits
        if h["metadata"].get("matter_id") in allowed_scopes and h["metadata"].get("status") == "APPROVED"
    ]
    if len(safe_hits) != len(hits):
        logger.warning("Dropped %d hit(s) that violated matter isolation.", len(hits) - len(safe_hits))

    candidates: list[EvidenceItem] = []
    for rank, hit in enumerate(safe_hits[: settings.top_k], start=1):
        label = f"E{rank}"
        candidates.append(
            EvidenceItem(
                rank=rank,
                label=label,
                chunk_id=hit["chunk_id"],
                text=hit["text"],
                similarity=hit["similarity"],
                above_threshold=hit["similarity"] >= settings.relevance_threshold,
                metadata=hit["metadata"],
                citation=playbook_citation(label, hit["chunk_id"], hit["text"], hit["metadata"], hit["similarity"]),
            )
        )

    evidence = [c for c in candidates if c.above_threshold]

    if not evidence:
        reason = (
            f"No approved playbook rule exists for clause type '{clause_type}'."
            if clause_type and not candidates
            else f"No approved playbook chunk reached the relevance threshold "
                 f"({settings.relevance_threshold:.2f})."
        )
        return RetrievalResult(
            status="INSUFFICIENT_EVIDENCE",
            message=f"{INSUFFICIENT_EVIDENCE}: {reason} Refer to counsel.",
            candidates=candidates,
            **base,
        )

    return RetrievalResult(
        status="EVIDENCED",
        message=f"{len(evidence)} approved evidence chunk(s) retrieved.",
        evidence=evidence,
        candidates=candidates,
        **base,
    )
