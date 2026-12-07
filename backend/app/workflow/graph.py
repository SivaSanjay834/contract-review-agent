"""
The predefined 8-node LangGraph workflow (BRD 5.2, 6, 15).

    START -> secure_intake -> clause_segmentation -> legal_retrieval -> deviation_analysis
          -> obligation_extraction -> validation -> counsel_review --(APPROVED)--> reporting -> END
                                                                   \\-(REJECTED)--> END
    any node with state["error"] -------------------------------------------> manual_review -> END

* Fixed topology: no dynamic nodes, no self-modifying routing (BRD 15).
* Deterministic conditional edges read only `error` and `workflow_status`.
* There is no edge that skips validation or counsel_review: reporting is reachable
  only from counsel_review with an APPROVED decision (BRD 7).
* SqliteSaver checkpoints every step (data/checkpoints.sqlite), so a run paused at
  Counsel Review survives restarts and is resumed by its run_id (= thread_id).
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.config import PROJECT_ROOT, get_settings
from app.db.models import WorkflowStatus
from app.workflow.common import now_iso, record_audit, update_run
from app.workflow.nodes.counsel_review import counsel_review_node
from app.workflow.nodes.deviation import deviation_analysis_node
from app.workflow.nodes.intake import secure_intake_node
from app.workflow.nodes.obligation import obligation_extraction_node
from app.workflow.nodes.reporting import reporting_node
from app.workflow.nodes.retrieval import legal_retrieval_node
from app.workflow.nodes.segmentation import clause_segmentation_node
from app.workflow.nodes.validation import validation_node
from app.workflow.state import (
    NODE_CLAUSE_SEGMENTATION,
    NODE_COUNSEL_REVIEW,
    NODE_DEVIATION_ANALYSIS,
    NODE_LABELS,
    NODE_LEGAL_RETRIEVAL,
    NODE_MANUAL_REVIEW,
    NODE_OBLIGATION_EXTRACTION,
    NODE_REPORTING,
    NODE_SECURE_INTAKE,
    NODE_VALIDATION,
    WorkflowState,
    initial_state,
)

CHECKPOINT_DB = PROJECT_ROOT / "data" / "checkpoints.sqlite"


# ----------------------------------------------------------------------
# Exception path
# ----------------------------------------------------------------------
def manual_review_node(state: WorkflowState) -> dict[str, Any]:
    """Controlled terminal path for parse / retrieval / model / validation failures."""
    error = state.get("error") or {"code": "UNKNOWN", "message": "Unknown failure", "node": "?"}
    message = f"Manual review required: [{error.get('code')}] {error.get('message')} (at {error.get('node')})"
    record_audit(state.get("run_id"), state.get("matter_id"), NODE_MANUAL_REVIEW, "MANUAL_REVIEW_REQUIRED",
                 NODE_MANUAL_REVIEW, message, {"error": error})
    update_run(state.get("run_id", ""), node=NODE_MANUAL_REVIEW, node_state="COMPLETED",
               status=WorkflowStatus.MANUAL_REVIEW, error_message=message[:2000])
    return {
        "workflow_status": "MANUAL_REVIEW",
        "current_node": NODE_MANUAL_REVIEW,
        "node_history": [{"node": NODE_MANUAL_REVIEW, "label": NODE_LABELS[NODE_MANUAL_REVIEW],
                          "status": "COMPLETED", "started_at": now_iso(), "finished_at": now_iso(),
                          "duration_ms": 0, "message": message}],
    }


# ----------------------------------------------------------------------
# Routing (deterministic)
# ----------------------------------------------------------------------
def _next_or_manual(target: str):
    def route(state: WorkflowState) -> str:
        return NODE_MANUAL_REVIEW if state.get("error") else target
    route.__name__ = f"route_to_{target}"
    return route


def route_after_counsel(state: WorkflowState) -> str:
    if state.get("error"):
        return NODE_MANUAL_REVIEW
    if state.get("workflow_status") == "APPROVED" and (state.get("human_decision") or {}).get("decision") == "APPROVED":
        return NODE_REPORTING
    return END


def build_graph() -> StateGraph:
    g = StateGraph(WorkflowState)
    g.add_node(NODE_SECURE_INTAKE, secure_intake_node)
    g.add_node(NODE_CLAUSE_SEGMENTATION, clause_segmentation_node)
    g.add_node(NODE_LEGAL_RETRIEVAL, legal_retrieval_node)
    g.add_node(NODE_DEVIATION_ANALYSIS, deviation_analysis_node)
    g.add_node(NODE_OBLIGATION_EXTRACTION, obligation_extraction_node)
    g.add_node(NODE_VALIDATION, validation_node)
    g.add_node(NODE_COUNSEL_REVIEW, counsel_review_node)
    g.add_node(NODE_REPORTING, reporting_node)
    g.add_node(NODE_MANUAL_REVIEW, manual_review_node)

    g.add_edge(START, NODE_SECURE_INTAKE)
    chain = [NODE_SECURE_INTAKE, NODE_CLAUSE_SEGMENTATION, NODE_LEGAL_RETRIEVAL, NODE_DEVIATION_ANALYSIS,
             NODE_OBLIGATION_EXTRACTION, NODE_VALIDATION, NODE_COUNSEL_REVIEW]
    for current, nxt in zip(chain, chain[1:]):
        g.add_conditional_edges(current, _next_or_manual(nxt), {nxt: nxt, NODE_MANUAL_REVIEW: NODE_MANUAL_REVIEW})
    g.add_conditional_edges(NODE_COUNSEL_REVIEW, route_after_counsel,
                            {NODE_REPORTING: NODE_REPORTING, NODE_MANUAL_REVIEW: NODE_MANUAL_REVIEW, END: END})
    g.add_conditional_edges(NODE_REPORTING, _next_or_manual(END), {END: END, NODE_MANUAL_REVIEW: NODE_MANUAL_REVIEW})
    g.add_edge(NODE_MANUAL_REVIEW, END)
    return g


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------
@dataclass
class RunResult:
    run_id: str
    status: str
    state: dict[str, Any]
    interrupt: dict[str, Any] | None = None
    next_nodes: list[str] = field(default_factory=list)

    @property
    def awaiting_review(self) -> bool:
        return self.interrupt is not None


class WorkflowRunner:
    """Compile once; start, resume and inspect runs by run_id (LangGraph thread_id)."""

    def __init__(self, checkpoint_path: Path | str | None = None) -> None:
        path = Path(checkpoint_path or CHECKPOINT_DB)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self.checkpointer = SqliteSaver(self._conn)
        self.graph = build_graph().compile(checkpointer=self.checkpointer)
        self._lock = threading.Lock()

    @staticmethod
    def _config(run_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": run_id}, "recursion_limit": 50}

    def _result(self, run_id: str) -> RunResult:
        snapshot = self.graph.get_state(self._config(run_id))
        values = dict(snapshot.values or {})
        interrupts = list(getattr(snapshot, "interrupts", ()) or ())
        if not interrupts:
            for task in getattr(snapshot, "tasks", ()) or ():
                interrupts.extend(getattr(task, "interrupts", ()) or ())
        payload = interrupts[0].value if interrupts else None
        status = "AWAITING_REVIEW" if payload is not None else values.get("workflow_status", "UNKNOWN")
        return RunResult(run_id=run_id, status=status, state=values, interrupt=payload,
                         next_nodes=list(snapshot.next or ()))

    def start(self, matter_id: str, username: str, file_path: str | Path, run_id: str | None = None) -> RunResult:
        run_id = run_id or str(uuid.uuid4())
        path = Path(file_path).resolve()
        get_settings().ensure_directories()
        record_audit(run_id, matter_id, username, "RUN_STARTED", None, f"Workflow started for {path.name}",
                     {"file": path.name})
        with self._lock:
            self.graph.invoke(initial_state(run_id, matter_id, username, str(path), path.name),
                              self._config(run_id))
        return self._result(run_id)

    def resume(self, run_id: str, decision: dict[str, Any]) -> RunResult:
        current = self._result(run_id)
        if current.interrupt is None:
            raise ValueError(f"Run {run_id} is not waiting for counsel review (status {current.status}).")
        with self._lock:
            self.graph.invoke(Command(resume=decision), self._config(run_id))
        return self._result(run_id)

    def get(self, run_id: str) -> RunResult:
        return self._result(run_id)

    def mermaid(self) -> str:
        """Graph diagram for the docs / demo."""
        return self.graph.get_graph().draw_mermaid()

    def close(self) -> None:
        self._conn.close()


_runner: WorkflowRunner | None = None


def get_runner() -> WorkflowRunner:
    global _runner
    if _runner is None:
        _runner = WorkflowRunner()
    return _runner
