"""
Knowledge, configuration and system endpoints.

GET /api/playbooks                         active approved playbooks (KnowledgeDocuments) with rules
GET /api/playbooks/{playbook_id}           one playbook with its rules and chunk ids
GET /api/retrieval/search?q=&matter_id=    live top-3 retrieval demo (matter-isolated, with citations)
GET /api/system/config                     safe model / embedding / RAG configuration (no secrets)
GET /api/system/health                     database, vector index, LLM key, checkpoint store
GET /api/system/graph                      LangGraph Mermaid diagram of the 8-node workflow
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import PlainTextResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, matter_access
from app.config import get_settings
from app.db.database import get_db, ping
from app.db.models import KnowledgeDocument, PlaybookRule, User
from app.llm.client import get_llm_client
from app.llm.prompts import PROMPT_VERSION
from app.rag.indexer import read_manifest
from app.rag.retriever import RetrievalInputError, retrieve
from app.rag.vector_store import get_vector_store
from app.workflow.graph import CHECKPOINT_DB, get_runner
from app.workflow.state import NODE_LABELS, NODE_ORDER

router = APIRouter(tags=["knowledge & system"])


def _doc_dict(doc: KnowledgeDocument, include_rules: bool = True) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": doc.id, "playbook_id": doc.playbook_id, "title": doc.title, "version": doc.version,
        "status": doc.status, "approved_by": doc.approved_by, "effective_date": doc.effective_date,
        "matter_scope": doc.matter_scope, "source_file": doc.source_file, "chunk_count": doc.chunk_count,
        "embedding_model": doc.embedding_model, "embedding_dimension": doc.embedding_dimension,
        "chunk_size": doc.chunk_size, "chunk_overlap": doc.chunk_overlap,
        "vector_collection": doc.vector_collection, "is_active": doc.is_active,
        "indexed_at": doc.indexed_at.isoformat() if doc.indexed_at else None,
    }
    if include_rules:
        data["rules"] = [{
            "rule_id": r.rule_id, "clause_type": r.clause_type, "clause_key": r.clause_key,
            "standard_position": r.standard_position, "acceptable_fallback": r.acceptable_fallback,
            "escalation_triggers": r.escalation_triggers, "additional_notes": r.additional_notes,
        } for r in sorted(doc.rules, key=lambda x: x.rule_id)]
    return data


@router.get("/playbooks")
def list_playbooks(include_inactive: bool = False, _user: User = Depends(get_current_user),
                   db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    stmt = select(KnowledgeDocument).order_by(KnowledgeDocument.playbook_id, KnowledgeDocument.version)
    if not include_inactive:
        stmt = stmt.where(KnowledgeDocument.is_active.is_(True))
    return [_doc_dict(d) for d in db.scalars(stmt)]


@router.get("/playbooks/{playbook_id}")
def get_playbook(playbook_id: str, _user: User = Depends(get_current_user),
                 db: Session = Depends(get_db)) -> dict[str, Any]:
    doc = db.scalar(select(KnowledgeDocument).where(KnowledgeDocument.playbook_id == playbook_id,
                                                    KnowledgeDocument.is_active.is_(True)))
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No active playbook {playbook_id}.")
    data = _doc_dict(doc)
    data["chunk_ids"] = doc.chunk_ids
    return data


@router.get("/playbook-rules")
def list_rules(_user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = db.scalars(select(PlaybookRule).join(KnowledgeDocument)
                      .where(KnowledgeDocument.is_active.is_(True)).order_by(PlaybookRule.rule_id))
    return [{"rule_id": r.rule_id, "playbook_id": r.playbook_id, "version": r.version,
             "clause_type": r.clause_type, "standard_position": r.standard_position} for r in rows]


@router.get("/retrieval/search")
def retrieval_search(
    q: str = Query(..., min_length=3, max_length=2000, description="Query text, e.g. a clause"),
    matter_id: str = Query(..., description="Matter scope for isolation"),
    clause_type: str | None = Query(None, description="Optional exact clause-type filter"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Live RAG demo: the same top-3 retriever the workflow uses."""
    matter_access(db, user, matter_id)
    try:
        result = retrieve(q, matter_id=matter_id, clause_type=clause_type)
    except RetrievalInputError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    return result.model_dump(mode="json")


@router.get("/system/config")
def system_config(_user: User = Depends(get_current_user)) -> dict[str, Any]:
    settings = get_settings()
    manifest = read_manifest() or {}
    return {
        "rag": settings.safe_snapshot(),
        "llm": get_llm_client().describe(),
        "prompt_version": PROMPT_VERSION,
        "index_manifest": {
            "generated_at": manifest.get("generated_at"),
            "knowledge_documents": [
                {k: d.get(k) for k in ("playbook_id", "version", "chunk_count", "embedding_model", "indexed_at")}
                for d in manifest.get("knowledge_documents", [])
            ],
            "skipped": manifest.get("skipped", []),
        },
        "limits": {"max_upload_mb": settings.max_upload_mb, "allowed_extensions": sorted(settings.allowed_extension_set),
                   "max_playbooks": settings.max_playbooks},
        "workflow_nodes": [{"node": n, "label": NODE_LABELS[n]} for n in NODE_ORDER],
    }


@router.get("/system/health")
def system_health() -> dict[str, Any]:
    """Unauthenticated liveness/readiness summary (no secrets, no matter data)."""
    settings = get_settings()
    checks: dict[str, Any] = {"database": ping()}
    try:
        checks["vector_chunks"] = get_vector_store().count()
        checks["vector_store"] = checks["vector_chunks"] > 0
    except Exception as exc:  # noqa: BLE001
        checks["vector_store"], checks["vector_error"] = False, str(exc)[:200]
    checks["llm_key_configured"] = bool(settings.safe_snapshot()["llm_api_key_configured"]) \
        if settings.llm_provider == "groq" else True
    checks["checkpoint_store"] = CHECKPOINT_DB.parent.is_dir()
    ok = checks["database"] and checks.get("vector_store", False) and checks["llm_key_configured"]
    return {"status": "ok" if ok else "degraded", "checks": checks,
            "llm_model": settings.llm_model, "embedding_model": settings.embedding_model_name}


@router.get("/system/graph", response_class=PlainTextResponse)
def system_graph() -> str:
    """Mermaid source of the compiled LangGraph (paste into mermaid.live or render in the UI)."""
    return get_runner().mermaid()
