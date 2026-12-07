"""
Workflow run endpoints.

POST /api/matters/{matter_id}/runs            start a run on a matter file (background; ?wait=true = synchronous)
GET  /api/matters/{matter_id}/runs            runs in the matter
GET  /api/runs/{run_id}                       full run: node transitions, evidence, deviations,
                                              obligations, validation, review state, audit log
GET  /api/runs/{run_id}/audit                 audit log only
POST /api/runs/{run_id}/decision              Counsel Review decision -> resumes the LangGraph interrupt
GET  /api/runs/{run_id}/report                final report JSON (only after APPROVED + COMPLETED)
GET  /api/runs/{run_id}/report.html|.pdf      report artifacts

Runs execute in a small background thread pool so the UI can poll node transitions.
The reviewer of a decision is ALWAYS the authenticated caller (role COUNSEL), never a body field.
"""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.api.deps import (
    get_current_user,
    get_job,
    get_matter,
    get_run_matter_checked,
    jobs_for_matter,
    require_roles,
    set_job,
)
from app.api.routes_matters import resolve_matter_file
from app.db.database import get_db
from app.db.models import AuditLog, Contract, Matter, User, UserRole, WorkflowRun
from app.workflow.graph import RunResult, WorkflowRunner, get_runner
from app.workflow.nodes.reporting import REPORTS_DIR

router = APIRouter(tags=["runs"])

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="workflow")


# ----------------------------------------------------------------------
# Request bodies
# ----------------------------------------------------------------------
class StartRunRequest(BaseModel):
    file_name: str = Field(min_length=1, max_length=200, description="A file listed by GET /matters/{id}/files")


class DecisionBody(BaseModel):
    decision: Literal["APPROVED", "REJECTED"]
    rationale: str = Field(min_length=1, max_length=4000)
    item_notes: dict[str, str] = Field(default_factory=dict)
    acknowledged_injection_warning: bool = False


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _execute(runner: WorkflowRunner, run_id: str, matter_id: str, username: str, path: Path) -> None:
    try:
        result = runner.start(matter_id, username, path, run_id=run_id)
        set_job(run_id, state="FINISHED", status=result.status, finished_at=_now())
    except Exception as exc:  # noqa: BLE001 - the graph itself should never raise; report if it does
        set_job(run_id, state="CRASHED", status="FAILED", error=str(exc)[:500], finished_at=_now())


def _report_urls(run_id: str) -> dict[str, str]:
    base = f"/api/runs/{run_id}/report"
    return {"json": base, "html": f"{base}.html", "pdf": f"{base}.pdf"}


def _effective_status(result: RunResult | None, job: dict[str, Any] | None, db_run: WorkflowRun | None) -> str:
    if result is not None and result.interrupt is not None:
        return "AWAITING_REVIEW"
    if job and job.get("state") == "RUNNING":
        return "RUNNING"
    if job and job.get("state") == "CRASHED":
        return "FAILED"
    if result is not None and result.state.get("workflow_status"):
        return result.state["workflow_status"]
    return db_run.status.value if db_run else "UNKNOWN"


def _audit_rows(db: Session, run_id: str, matter_id: str) -> list[dict[str, Any]]:
    rows = db.scalars(
        select(AuditLog).where(or_(AuditLog.workflow_run_id == run_id,
                                   (AuditLog.workflow_run_id.is_(None)) & (AuditLog.matter_id == matter_id)))
        .order_by(AuditLog.id)
    ).all()
    out = []
    for a in rows:
        if a.workflow_run_id is None and (a.details or {}).get("run_id") != run_id:
            continue
        out.append({"id": a.id, "at": _iso(a.created_at), "actor": a.actor, "event_type": a.event_type,
                    "node": a.node_name, "message": a.message, "details": a.details})
    return out


def _run_summary(run: WorkflowRun, contract: Contract | None) -> dict[str, Any]:
    return {
        "run_id": run.id,
        "matter_id": run.matter_id,
        "status": run.status.value,
        "current_node": run.current_node,
        "contract_ref": contract.contract_ref if contract else None,
        "contract_title": contract.title if contract else None,
        "source_file": contract.source_file if contract else None,
        "started_at": _iso(run.started_at),
        "updated_at": _iso(run.updated_at),
        "completed_at": _iso(run.completed_at),
        "error_message": run.error_message,
        "has_report": run.final_report is not None,
    }


# ----------------------------------------------------------------------
# Start / list
# ----------------------------------------------------------------------
@router.post("/matters/{matter_id}/runs", status_code=status.HTTP_202_ACCEPTED)
def start_run(
    body: StartRunRequest,
    wait: bool = Query(False, description="Run synchronously and return when paused or finished"),
    matter: Matter = Depends(get_matter),
    user: User = Depends(require_roles(UserRole.REVIEWER, UserRole.COUNSEL, UserRole.ADMIN)),
    runner: WorkflowRunner = Depends(get_runner),
) -> dict[str, Any]:
    path = resolve_matter_file(matter.id, body.file_name)
    run_id = str(uuid.uuid4())
    set_job(run_id, state="RUNNING", matter_id=matter.id, file_name=path.name,
             started_by=user.username, started_at=_now())
    if wait:
        _execute(runner, run_id, matter.id, user.username, path)
    else:
        _executor.submit(_execute, runner, run_id, matter.id, user.username, path)
    job = get_job(run_id) or {}
    return {"run_id": run_id, "matter_id": matter.id, "file_name": path.name,
            "status": job.get("status", "RUNNING"), "poll_url": f"/api/runs/{run_id}"}


@router.get("/matters/{matter_id}/runs")
def list_runs(matter: Matter = Depends(get_matter), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    runs = db.scalars(select(WorkflowRun).where(WorkflowRun.matter_id == matter.id)
                      .order_by(WorkflowRun.started_at.desc())).all()
    out = [_run_summary(r, db.get(Contract, r.contract_id)) for r in runs]
    known = {r.id for r in runs}
    pending = [(rid, job) for rid, job in jobs_for_matter(matter.id) if rid not in known]
    for rid, job in pending:  # runs still in intake, or that failed before a WorkflowRun row existed
        out.insert(0, {"run_id": rid, "matter_id": matter.id,
                       "status": "RUNNING" if job.get("state") == "RUNNING" else job.get("status", "MANUAL_REVIEW"),
                       "current_node": None, "contract_ref": None, "contract_title": None,
                       "source_file": job.get("file_name"), "started_at": job.get("started_at"),
                       "updated_at": job.get("finished_at"), "completed_at": job.get("finished_at"),
                       "error_message": job.get("error"), "has_report": False})
    return out


# ----------------------------------------------------------------------
# Details
# ----------------------------------------------------------------------
@router.get("/runs/{run_id}")
def get_run(
    run_id: str,
    include_text: bool = Query(False, description="Include the full parsed contract text"),
    include_packet: bool = Query(False, description="Include the full review packet when paused"),
    matter_id: str = Depends(get_run_matter_checked),
    db: Session = Depends(get_db),
    runner: WorkflowRunner = Depends(get_runner),
) -> dict[str, Any]:
    try:
        result: RunResult | None = runner.get(run_id)
    except Exception:  # noqa: BLE001
        result = None
    state = dict(result.state) if result else {}
    job = get_job(run_id)
    db_run = db.get(WorkflowRun, run_id)

    review: dict[str, Any] | None = None
    if result is not None and result.interrupt is not None:
        payload = result.interrupt
        review = {
            "required": True,
            "attempt": payload.get("attempt"),
            "previous_submission_rejected": payload.get("previous_submission_rejected"),
            "instructions": (payload.get("review_packet") or {}).get("instructions"),
            "injection": (payload.get("review_packet") or {}).get("injection"),
        }
        if include_packet:
            review["review_packet"] = payload.get("review_packet")

    report = state.get("final_report")
    return {
        "run_id": run_id,
        "matter_id": matter_id,
        "status": _effective_status(result, job, db_run),
        "current_node": state.get("current_node") or (db_run.current_node if db_run else None),
        "next_nodes": result.next_nodes if result else [],
        "job": job,
        "db_run": None if db_run is None else {
            "status": db_run.status.value, "current_node": db_run.current_node, "node_status": db_run.node_status,
            "error_message": db_run.error_message, "started_at": _iso(db_run.started_at),
            "updated_at": _iso(db_run.updated_at), "completed_at": _iso(db_run.completed_at),
            "report_generated_at": _iso(db_run.report_generated_at),
        },
        "config_snapshot": state.get("config_snapshot") or (db_run.config_snapshot if db_run else {}),
        "node_history": state.get("node_history", []),
        "error": state.get("error"),
        "errors": state.get("errors", []),
        "contract": state.get("contract"),
        "document_text": state.get("document_text") if include_text else None,
        "injection": state.get("injection"),
        "header_missing": state.get("header_missing", []),
        "header_uncertain": state.get("header_uncertain", []),
        "knowledge_refs": state.get("knowledge_refs", []),
        "vector_index": state.get("vector_index"),
        "clauses": state.get("clauses", []),
        "segmentation_warnings": state.get("segmentation_warnings", []),
        "evidence": state.get("evidence", []),
        "retrieval_summary": state.get("retrieval_summary"),
        "deviations": state.get("deviations", []),
        "obligations": state.get("obligations", []),
        "initial_term_months": state.get("initial_term_months"),
        "extraction_warnings": state.get("extraction_warnings", []),
        "validation": state.get("validation"),
        "review": review,
        "human_decision": state.get("human_decision"),
        "report": None if not report else {
            "report_id": report.get("report_id"),
            "generated_at": report.get("generated_at"),
            "headline": (report.get("executive_summary") or {}).get("headline"),
            "urls": _report_urls(run_id),
        },
        "llm_calls": state.get("llm_calls", []),
        "audit_logs": _audit_rows(db, run_id, matter_id),
    }


@router.get("/runs/{run_id}/audit")
def get_run_audit(run_id: str, matter_id: str = Depends(get_run_matter_checked),
                  db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return _audit_rows(db, run_id, matter_id)


# ----------------------------------------------------------------------
# Counsel Review decision
# ----------------------------------------------------------------------
@router.post("/runs/{run_id}/decision")
def submit_decision(
    run_id: str,
    body: DecisionBody,
    matter_id: str = Depends(get_run_matter_checked),
    user: User = Depends(require_roles(UserRole.COUNSEL)),
    runner: WorkflowRunner = Depends(get_runner),
) -> dict[str, Any]:
    job = get_job(run_id)
    if job and job.get("state") == "RUNNING" and runner.get(run_id).interrupt is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "The run is still processing; wait for Counsel Review.")

    payload = {
        "reviewer_username": user.username,  # reviewer identity comes from auth, never from the body
        "decision": body.decision,
        "rationale": body.rationale,
        "item_notes": body.item_notes,
        "acknowledged_injection_warning": body.acknowledged_injection_warning,
    }
    try:
        result = runner.resume(run_id, payload)
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc

    if result.interrupt is not None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, {
            "message": "Decision refused by the Counsel Review gate; the run is still paused.",
            "reason": result.interrupt.get("previous_submission_rejected"),
            "attempt": result.interrupt.get("attempt"),
        })
    set_job(run_id, state="FINISHED", status=result.status, finished_at=_now())
    return {
        "run_id": run_id,
        "matter_id": matter_id,
        "status": result.status,
        "decision": (result.state.get("human_decision") or {}).get("decision"),
        "report": _report_urls(run_id) if result.state.get("final_report") else None,
        "error": result.state.get("error"),
    }


# ----------------------------------------------------------------------
# Reports
# ----------------------------------------------------------------------
def _completed_run(db: Session, run_id: str) -> WorkflowRun:
    run = db.get(WorkflowRun, run_id)
    if run is None or run.final_report is None:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "No report: reports exist only after counsel APPROVAL and the Reporting node.")
    return run


def _report_file(run: WorkflowRun, ext: str) -> Path:
    contract_ref = (run.final_report.get("contract") or {}).get("contract_ref", "report")
    path = REPORTS_DIR / run.matter_id / run.id / f"{contract_ref}_report.{ext}"
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Report file missing: {path.name}")
    return path


@router.get("/runs/{run_id}/report")
def get_report_json(run_id: str, _m: str = Depends(get_run_matter_checked),
                    db: Session = Depends(get_db)) -> dict[str, Any]:
    return _completed_run(db, run_id).final_report


@router.get("/runs/{run_id}/report.html", response_class=HTMLResponse)
def get_report_html(run_id: str, _m: str = Depends(get_run_matter_checked),
                    db: Session = Depends(get_db)) -> HTMLResponse:
    path = _report_file(_completed_run(db, run_id), "html")
    return HTMLResponse(path.read_text(encoding="utf-8"))


@router.get("/runs/{run_id}/report.pdf")
def get_report_pdf(run_id: str, _m: str = Depends(get_run_matter_checked),
                   db: Session = Depends(get_db)) -> FileResponse:
    run = _completed_run(db, run_id)
    path = _report_file(run, "pdf")
    return FileResponse(path, media_type="application/pdf", filename=path.name)


@router.get("/runs/{run_id}/report.json")
def download_report_json(run_id: str, _m: str = Depends(get_run_matter_checked),
                         db: Session = Depends(get_db)) -> FileResponse:
    path = _report_file(_completed_run(db, run_id), "json")
    return FileResponse(path, media_type="application/json", filename=path.name)


@router.get("/whoami-can-review")
def can_review(user: User = Depends(get_current_user)) -> dict[str, bool]:
    """Small helper for the UI: show the decision form only to COUNSEL."""
    return {"can_review": user.role == UserRole.COUNSEL}
