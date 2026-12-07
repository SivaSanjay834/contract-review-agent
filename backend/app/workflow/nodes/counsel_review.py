"""
Node 7 - Counsel Review (mandatory human-in-the-loop gate).

1. Build the ReviewPacket (findings, obligations, evidence summary, validation,
   injection warning) and mark the run AWAITING_REVIEW.
2. Pause with LangGraph `interrupt(packet)`. The run is checkpointed in SQLite and
   can be resumed later - from the API or scripts/run_workflow.py - with
   `Command(resume=<CounselDecisionRequest dict>)`.
3. On resume, validate the submission deterministically:
     - schema (decision, rationale >= 20 chars and meaningful),
     - reviewer exists, is active, has role COUNSEL and access to this matter,
     - APPROVED on a HIGH-injection-risk contract requires acknowledged_injection_warning.
   An invalid submission does NOT advance the graph: the node interrupts again
   with the rejection reason, so nothing can bypass the gate.
4. Persist CounselDecision + audit, set status APPROVED or REJECTED.

LangGraph re-runs this node from the top when resumed, so everything before
`interrupt()` is idempotent.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError
from sqlalchemy import select

from app.core.security import MatterAccessError, assert_matter_access, require_role
from app.db.database import session_scope
from app.db.models import AuditLog, CounselDecision, DecisionType, User, UserRole, WorkflowStatus
from app.schemas.deviation import DeviationFinding, DeviationSummary
from app.schemas.evidence import RetrievalSummary
from app.schemas.obligation import ObligationRecord, ObligationSummary
from app.schemas.review import (
    CounselDecisionRecord,
    CounselDecisionRequest,
    InjectionSummary,
    ReviewPacket,
    ValidationSummary,
)
from app.workflow.common import dump, now_iso, record_audit, update_run, workflow_node
from app.workflow.state import NODE_COUNSEL_REVIEW, WorkflowState

MAX_INVALID_SUBMISSIONS = 5


def build_review_packet(state: WorkflowState) -> ReviewPacket:
    contract = state["contract"]
    deviations = [DeviationFinding.model_validate(d) for d in state.get("deviations", [])]
    obligations = [ObligationRecord.model_validate(o) for o in state.get("obligations", [])]
    injection = {k: v for k, v in state.get("injection", {}).items() if k != "findings"}
    return ReviewPacket(
        run_id=state["run_id"],
        matter_id=state["matter_id"],
        contract_ref=contract["contract_ref"],
        contract_title=contract["title"],
        parties=contract.get("parties", []),
        effective_date=contract.get("effective_date"),
        deviations=deviations,
        obligations=obligations,
        deviation_summary=DeviationSummary.from_findings(deviations),
        obligation_summary=ObligationSummary.from_records(obligations),
        retrieval_summary=RetrievalSummary.model_validate(state["retrieval_summary"]),
        validation=ValidationSummary.model_validate(state["validation"]),
        injection=InjectionSummary.model_validate(injection),
        config_snapshot=state.get("config_snapshot", {}),
    )


def check_decision(payload: Any, state: WorkflowState) -> tuple[CounselDecisionRecord | None, str | None]:
    """Return (record, None) if the submission is acceptable, else (None, reason)."""
    if not isinstance(payload, dict):
        return None, "Decision must be a JSON object."
    try:
        req = CounselDecisionRequest.model_validate(payload)
    except ValidationError as exc:
        return None, "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5])

    with session_scope() as db:
        user = db.scalar(select(User).where(User.username == req.reviewer_username))
        try:
            require_role(user, UserRole.COUNSEL)
            assert_matter_access(db, user, state["matter_id"])
        except MatterAccessError as exc:
            return None, f"Reviewer not authorised: {exc}"
        reviewer_id, reviewer_name = user.id, user.full_name

    if (req.decision == "APPROVED" and state.get("injection", {}).get("risk_level") == "HIGH"
            and not req.acknowledged_injection_warning):
        return None, ("This contract contains HIGH-risk prompt-injection text. Set "
                      "acknowledged_injection_warning=true to confirm you reviewed it before approving.")

    return CounselDecisionRecord(
        run_id=state["run_id"], matter_id=state["matter_id"], reviewer_id=reviewer_id,
        reviewer_username=req.reviewer_username, reviewer_name=reviewer_name, decision=req.decision,
        rationale=req.rationale, item_notes=req.item_notes,
    ), None


@workflow_node(NODE_COUNSEL_REVIEW)
def counsel_review_node(state: WorkflowState) -> dict[str, Any]:
    run_id, matter_id = state["run_id"], state["matter_id"]
    packet = build_review_packet(state)
    packet_dict = dump(packet)
    update_run(run_id, node=NODE_COUNSEL_REVIEW, node_state="PAUSED", status=WorkflowStatus.AWAITING_REVIEW)

    rejection_reason: str | None = None
    record: CounselDecisionRecord | None = None
    for attempt in range(MAX_INVALID_SUBMISSIONS + 1):
        payload = interrupt({
            "type": "COUNSEL_REVIEW_REQUIRED",
            "run_id": run_id,
            "attempt": attempt + 1,
            "previous_submission_rejected": rejection_reason,
            "review_packet": packet_dict,
        })
        record, rejection_reason = check_decision(payload, state)
        if record is not None:
            break
        _audit_rejection_once(run_id, matter_id, attempt + 1, rejection_reason or "invalid submission",
                              payload.get("reviewer_username") if isinstance(payload, dict) else None)
    if record is None:
        raise RuntimeError(f"Too many invalid counsel submissions ({MAX_INVALID_SUBMISSIONS + 1}).")

    approved = record.decision == "APPROVED"
    with session_scope() as db:
        existing = db.scalar(select(CounselDecision).where(CounselDecision.workflow_run_id == run_id))
        if existing is not None:
            db.delete(existing)
            db.flush()
        db.add(CounselDecision(
            workflow_run_id=run_id, matter_id=matter_id, reviewer_id=record.reviewer_id,
            decision=DecisionType(record.decision), rationale=record.rationale, item_notes=record.item_notes,
        ))
    record_audit(run_id, matter_id, record.reviewer_id, "REVIEW_DECISION", NODE_COUNSEL_REVIEW,
                 f"{record.decision} by {record.reviewer_username}",
                 {"rationale": record.rationale[:500], "item_notes": record.item_notes})
    update_run(run_id, status=WorkflowStatus.APPROVED if approved else WorkflowStatus.REJECTED,
               **({} if approved else {"completed_at": _utcnow()}))

    return {
        "review_packet": packet_dict,
        "human_decision": dump(record),
        "workflow_status": "APPROVED" if approved else "REJECTED",
        "node_message": f"{record.decision} by {record.reviewer_name} at {now_iso()}",
    }


def _audit_rejection_once(run_id: str, matter_id: str, attempt: int, reason: str, reviewer: str | None) -> None:
    """LangGraph replays earlier interrupts on resume; log each rejected attempt only once."""
    with session_scope() as db:
        rows = db.scalars(select(AuditLog).where(AuditLog.workflow_run_id == run_id,
                                                 AuditLog.event_type == "REVIEW_SUBMISSION_REJECTED"))
        if any((r.details or {}).get("attempt") == attempt for r in rows):
            return
    record_audit(run_id, matter_id, "counsel_review", "REVIEW_SUBMISSION_REJECTED", NODE_COUNSEL_REVIEW,
                 reason, {"attempt": attempt, "reviewer": reviewer})


def _utcnow():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc)
