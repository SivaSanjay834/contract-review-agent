"""
Node 3 - Legal Retrieval.

For every analysed clause:
1. Run top-3 retrieval over approved playbook chunks, scoped to the run's matter
   (GLOBAL + same-matter chunks only; enforced inside app.rag.retriever).
2. Keep all 3 hits as `candidates` (shown in the UI), but only chunks that are
   (a) above the relevance threshold AND (b) for the SAME clause type become usable
   `evidence`. A liability clause is never benchmarked against a termination rule.
3. No usable chunk -> INSUFFICIENT_EVIDENCE (Deviation node then answers deterministically).

The per-clause evidence list is also the source of playbook citations for
obligations (Node 5 attaches them by clause number).

Retrieval/embedding failure -> NodeFailure("RETRIEVAL_ERROR") -> manual review.
Every candidate is persisted to RetrievedEvidence (BRD 5: persist retrieved evidence).
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import delete, select

from app.config import get_settings
from app.db.database import session_scope
from app.db.models import KnowledgeDocument, RetrievedEvidence, RetrievalStatus
from app.rag.chunker import normalize_clause_key
from app.rag.retriever import retrieve
from app.rag.vector_store import VectorStoreError, get_vector_store
from app.schemas.clause import REVIEWABLE_CLAUSE_TYPES, SegmentedClause
from app.schemas.evidence import ClauseEvidence, RetrievalSummary
from app.workflow.common import NodeFailure, dump, workflow_node
from app.workflow.state import NODE_LEGAL_RETRIEVAL, WorkflowState

# Clause types that go through retrieval + deviation analysis.
# Reviewable types have a playbook rule; the others are substantive clauses that
# must be reported as "Insufficient Evidence" rather than silently skipped.
ANALYSED_CLAUSE_TYPES: tuple[str, ...] = REVIEWABLE_CLAUSE_TYPES + (
    "Data Protection",
    "Insurance",
    "Services and Service Levels",
)
MAX_QUERY_CLAUSE_CHARS = 1200


def analysed_clauses(clauses: list[SegmentedClause]) -> list[SegmentedClause]:
    return [c for c in clauses if c.clause_type in ANALYSED_CLAUSE_TYPES]


def build_query(clause: SegmentedClause) -> str:
    return f"{clause.clause_type}. {clause.title}. {clause.text[:MAX_QUERY_CLAUSE_CHARS]}"


def _type_matched(clause: SegmentedClause, raw: ClauseEvidence) -> ClauseEvidence:
    """Keep only above-threshold chunks whose playbook rule is for this clause type."""
    usable = [e for e in raw.evidence
              if e.above_threshold and e.rule_id and clause.clause_key
              and normalize_clause_key(e.section) == clause.clause_key]
    if usable:
        status, message = "EVIDENCED", f"{len(usable)} approved chunk(s) for '{clause.clause_type}'."
    elif raw.status == "ERROR":
        status, message = "ERROR", raw.message
    else:
        others = ", ".join(sorted({e.section for e in raw.candidates if e.section})) or "none"
        status = "INSUFFICIENT_EVIDENCE"
        message = (f"Insufficient Evidence: no approved playbook rule for clause type '{clause.clause_type}'. "
                   f"Top-3 candidates covered: {others}. Refer to counsel.")
    return ClauseEvidence(
        clause_number=clause.clause_number,
        clause_type=clause.clause_type,
        query=raw.query,
        status=status,
        message=message,
        evidence=usable if status == "EVIDENCED" else [],
        candidates=raw.candidates,
        relevance_threshold=raw.relevance_threshold,
        embedding_model=raw.embedding_model,
        retrieved_at=raw.retrieved_at,
    )


@workflow_node(NODE_LEGAL_RETRIEVAL)
def legal_retrieval_node(state: WorkflowState) -> dict[str, Any]:
    settings = get_settings()
    run_id, matter_id = state["run_id"], state["matter_id"]

    # Approved knowledge references + vector index metadata (shared state, BRD 6).
    with session_scope() as db:
        docs = db.scalars(select(KnowledgeDocument).where(KnowledgeDocument.is_active.is_(True))).all()
        knowledge_refs = [
            {"playbook_id": d.playbook_id, "version": d.version, "title": d.title, "chunk_count": d.chunk_count,
             "matter_scope": d.matter_scope, "embedding_model": d.embedding_model}
            for d in docs if d.matter_scope in ("GLOBAL", matter_id)
        ]
    if not knowledge_refs:
        raise NodeFailure("NO_APPROVED_KNOWLEDGE",
                          "No active approved playbook is registered. Run build_index.py and init_db.py.")
    try:
        store = get_vector_store()
        chunk_count = store.count()
    except VectorStoreError as exc:
        raise NodeFailure("RETRIEVAL_ERROR", str(exc)) from exc
    if chunk_count == 0:
        raise NodeFailure("RETRIEVAL_ERROR", "The vector index is empty. Run scripts/build_index.py --reset.")
    vector_index = {
        "store": "chromadb", "collection": settings.chroma_collection, "chunk_count": chunk_count,
        "embedding_model": settings.embedding_model_name, "top_k": settings.top_k,
        "relevance_threshold": settings.relevance_threshold,
        "chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap,
    }

    clauses = [SegmentedClause.model_validate(c) for c in state["clauses"]]
    targets = analysed_clauses(clauses)
    if not targets:
        raise NodeFailure("NO_REVIEWABLE_CLAUSES", "No clause of a reviewable type was found in the contract.")

    results: list[ClauseEvidence] = []
    for clause in targets:
        raw = retrieve(build_query(clause), matter_id=matter_id)
        if raw.status == "ERROR":
            raise NodeFailure("RETRIEVAL_ERROR", f"Clause {clause.clause_number}: {raw.message}")
        results.append(_type_matched(clause, ClauseEvidence.from_retrieval(clause.clause_number, raw)))

    clause_db = {c.clause_number: c.db_id for c in clauses}
    with session_scope() as db:
        db.execute(delete(RetrievedEvidence).where(RetrievedEvidence.workflow_run_id == run_id))
        for item in results:
            usable = {e.chunk_id for e in item.evidence}
            if not item.candidates:
                db.add(RetrievedEvidence(
                    workflow_run_id=run_id, matter_id=matter_id, clause_id=clause_db.get(item.clause_number),
                    query_text=item.query, clause_type_filter=item.clause_type,
                    retrieval_status=RetrievalStatus(item.status), above_threshold=False, citation={},
                ))
            for cand in item.candidates:
                db.add(RetrievedEvidence(
                    workflow_run_id=run_id, matter_id=matter_id, clause_id=clause_db.get(item.clause_number),
                    query_text=item.query, clause_type_filter=item.clause_type,
                    retrieval_status=RetrievalStatus(item.status),
                    rank=cand.rank, label=cand.label, chunk_id=cand.chunk_id, playbook_id=cand.playbook_id,
                    playbook_version=cand.playbook_version, rule_id=cand.rule_id, chunk_text=cand.text,
                    similarity=cand.similarity, above_threshold=cand.chunk_id in usable,
                    citation=cand.citation.model_dump(mode="json"),
                ))

    summary = RetrievalSummary.from_items(results)
    return {
        "knowledge_refs": knowledge_refs,
        "vector_index": vector_index,
        "evidence": [dump(r) for r in results],
        "retrieval_summary": dump(summary),
        "node_message": (
            f"Top-{settings.top_k} retrieval for {summary.clauses_queried} clause(s): "
            f"{summary.evidenced} evidenced, {summary.insufficient_evidence} insufficient evidence"
        ),
    }
