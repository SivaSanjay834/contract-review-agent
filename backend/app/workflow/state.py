"""
Shared LangGraph state for the 8-node Contract Review workflow (BRD 6).

BRD 6 requires the shared state to hold: case input, approved knowledge references,
chunks / vector-index metadata, retrieved evidence, agent outputs, validation
status, human decision, workflow status and final report. Each is a key below.

Design notes
* TypedDict (LangGraph's native state type). Values are plain JSON-compatible
  dicts/lists - Pydantic models are dumped with `model_dump(mode="json")` - so the
  SQLite checkpointer can always serialise a paused run.
* `node_history`, `errors` and `llm_calls` use an `operator.add` reducer: every
  node APPENDS its entry, nothing is overwritten (audit-friendly).
* `error` is the single routing signal: if a node sets it, the conditional edge
  sends the run to the controlled `manual_review` path.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

WorkflowStatusName = Literal[
    "PENDING", "RUNNING", "AWAITING_REVIEW", "APPROVED", "REJECTED", "COMPLETED", "MANUAL_REVIEW", "FAILED",
]

# Node names, in BRD order (used for routing, UI timelines and audit).
NODE_SECURE_INTAKE = "secure_intake"
NODE_CLAUSE_SEGMENTATION = "clause_segmentation"
NODE_LEGAL_RETRIEVAL = "legal_retrieval"
NODE_DEVIATION_ANALYSIS = "deviation_analysis"
NODE_OBLIGATION_EXTRACTION = "obligation_extraction"
NODE_VALIDATION = "validation"
NODE_COUNSEL_REVIEW = "counsel_review"
NODE_REPORTING = "reporting"
NODE_MANUAL_REVIEW = "manual_review"  # controlled exception path (not one of the 8 BRD nodes)

NODE_ORDER: list[str] = [
    NODE_SECURE_INTAKE,
    NODE_CLAUSE_SEGMENTATION,
    NODE_LEGAL_RETRIEVAL,
    NODE_DEVIATION_ANALYSIS,
    NODE_OBLIGATION_EXTRACTION,
    NODE_VALIDATION,
    NODE_COUNSEL_REVIEW,
    NODE_REPORTING,
]
NODE_LABELS: dict[str, str] = {
    NODE_SECURE_INTAKE: "Secure Intake",
    NODE_CLAUSE_SEGMENTATION: "Clause Segmentation",
    NODE_LEGAL_RETRIEVAL: "Legal Retrieval",
    NODE_DEVIATION_ANALYSIS: "Deviation Analysis",
    NODE_OBLIGATION_EXTRACTION: "Obligation Extraction",
    NODE_VALIDATION: "Validation",
    NODE_COUNSEL_REVIEW: "Counsel Review",
    NODE_REPORTING: "Reporting",
    NODE_MANUAL_REVIEW: "Manual Review",
}


class NodeEvent(TypedDict, total=False):
    node: str
    label: str
    status: Literal["COMPLETED", "FAILED", "PAUSED"]
    started_at: str
    finished_at: str
    duration_ms: int
    message: str


class WorkflowError(TypedDict, total=False):
    node: str
    code: str
    message: str
    details: dict[str, Any]
    at: str


class WorkflowState(TypedDict, total=False):
    # ---- Case input ------------------------------------------------------
    run_id: str
    matter_id: str
    username: str                      # user who started the run
    file_path: str                     # absolute path of the contract file
    file_name: str

    # ---- Secure Intake outputs ------------------------------------------
    contract: dict[str, Any]           # db id, contract_ref, title, parties, effective_date, pages ...
    document_text: str                 # exact parsed text (citations point into this)
    pages: list[dict[str, Any]]        # [{page_number, char_start, char_end}]
    structured_clauses: list[dict[str, Any]]  # CSV/JSON input only
    injection: dict[str, Any]          # InjectionSummary + findings
    header_missing: list[str]
    header_uncertain: list[str]

    # ---- Approved knowledge / vector index -----------------------------
    knowledge_refs: list[dict[str, Any]]   # active KnowledgeDocuments (playbook id, version, chunks)
    vector_index: dict[str, Any]           # collection, chunk count, embedding model, top_k, threshold

    # ---- Agent outputs -----------------------------------------------------
    clauses: list[dict[str, Any]]          # SegmentedClause dumps
    segmentation_warnings: list[str]
    evidence: list[dict[str, Any]]         # ClauseEvidence dumps (retrieved chunks + status)
    retrieval_summary: dict[str, Any]
    deviations: list[dict[str, Any]]       # DeviationFinding dumps
    obligations: list[dict[str, Any]]      # ObligationRecord dumps
    initial_term_months: int | None
    extraction_warnings: list[str]

    # ---- Validation / human decision / report ---------------------------
    validation: dict[str, Any]             # ValidationSummary dump
    review_packet: dict[str, Any]          # ReviewPacket dump shown to counsel
    human_decision: dict[str, Any]         # CounselDecisionRecord dump
    final_report: dict[str, Any]           # FinalReport dump
    report_paths: dict[str, str]           # json / html / pdf file paths

    # ---- Workflow control --------------------------------------------------
    workflow_status: WorkflowStatusName
    current_node: str
    config_snapshot: dict[str, Any]
    error: WorkflowError | None
    node_history: Annotated[list[NodeEvent], operator.add]
    errors: Annotated[list[WorkflowError], operator.add]
    llm_calls: Annotated[list[dict[str, Any]], operator.add]


def initial_state(run_id: str, matter_id: str, username: str, file_path: str, file_name: str) -> WorkflowState:
    """The only fields a caller provides; every node fills in the rest."""
    return WorkflowState(
        run_id=run_id,
        matter_id=matter_id,
        username=username,
        file_path=file_path,
        file_name=file_name,
        workflow_status="RUNNING",
        current_node="",
        error=None,
        node_history=[],
        errors=[],
        llm_calls=[],
    )
