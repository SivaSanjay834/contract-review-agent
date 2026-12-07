"""
Node 1 - Secure Intake.

1. Authorise: the user must be active and granted the matter (matter isolation).
2. Validate the file: allow-listed type, size, content signature (core.security).
3. Parse: text-based PDF via PyMuPDF, or CSV/JSON via pandas.
4. Check the file's declared matter id matches the target matter.
5. Run the prompt-injection guard on the full text (findings carry page numbers).
6. Persist the Contract (idempotent per matter + file hash) and create the
   WorkflowRun row, with the safe model/embedding configuration snapshot.

Any failure raises NodeFailure -> the graph routes to manual review.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.config import PROJECT_ROOT, get_settings
from app.core.injection_guard import scan_text
from app.core.security import (
    FileValidationError,
    MatterAccessError,
    assert_declared_matter,
    assert_matter_access,
    validate_file_on_disk,
)
from app.db.database import session_scope
from app.db.models import Contract, ParseStatus, User, WorkflowRun, WorkflowStatus
from app.ingestion.pdf_parser import DocumentParseError, extract_header_fields, parse_pdf
from app.ingestion.structured_parser import parse_structured
from app.llm.client import get_llm_client
from app.llm.prompts import PROMPT_VERSION
from app.schemas.review import InjectionSummary
from app.workflow.common import NodeFailure, attach_orphan_audit_rows, dump, record_audit, workflow_node
from app.workflow.state import NODE_SECURE_INTAKE, WorkflowState


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return path.name


@workflow_node(NODE_SECURE_INTAKE)
def secure_intake_node(state: WorkflowState) -> dict[str, Any]:
    settings = get_settings()
    run_id, matter_id, username = state["run_id"], state["matter_id"], state["username"]
    path = Path(state["file_path"])

    # 1. Authorisation -------------------------------------------------
    with session_scope() as db:
        user = db.scalar(select(User).where(User.username == username))
        try:
            assert_matter_access(db, user, matter_id)
        except MatterAccessError as exc:
            raise NodeFailure("ACCESS_DENIED", str(exc)) from exc
        user_id = user.id

    # 2. File validation -------------------------------------------------
    try:
        validation, _content = validate_file_on_disk(path)
    except FileValidationError as exc:
        raise NodeFailure("INVALID_FILE", str(exc), {"file": path.name}) from exc

    # 3-4. Parse + declared matter -------------------------------------
    pages: list[dict[str, Any]] = []
    structured_clauses: list[dict[str, Any]] = []
    try:
        if validation.extension == "pdf":
            parsed = parse_pdf(path)
            header = extract_header_fields(parsed.full_text)
            text = parsed.full_text
            pages = [{"page_number": p.page_number, "char_start": p.char_start, "char_end": p.char_end}
                     for p in parsed.pages]
            page_count = parsed.page_count
            declared_matter, contract_ref = header.matter_id, header.contract_ref
            title, parties = header.title, [p.model_dump() for p in header.parties]
            effective_date, effective_text = header.effective_date, header.effective_date_text
            missing, uncertain, warnings = header.missing, header.uncertain, parsed.warnings
        else:
            parsed_s = parse_structured(path, path.name)
            text = parsed_s.full_text
            page_count = None
            declared_matter, contract_ref = parsed_s.matter_id, parsed_s.contract_ref
            title, parties = parsed_s.title, [p.model_dump() for p in parsed_s.parties]
            effective_date, effective_text = parsed_s.effective_date, parsed_s.effective_date_text
            missing, uncertain, warnings = parsed_s.missing, parsed_s.uncertain, parsed_s.warnings
            structured_clauses = [c.model_dump() for c in parsed_s.clauses]
    except DocumentParseError as exc:
        raise NodeFailure(f"PARSE_{exc.code}", str(exc), {"file": path.name}) from exc

    try:
        assert_declared_matter(declared_matter, matter_id)
    except MatterAccessError as exc:
        raise NodeFailure("MATTER_MISMATCH", str(exc)) from exc

    # 5. Prompt-injection guard ----------------------------------------
    scan = scan_text(text, source=path.name)
    findings = []
    for f in scan.findings:
        item = f.model_dump()
        item["page"] = next((p["page_number"] for p in pages if p["char_start"] <= f.start < p["char_end"]), None)
        findings.append(item)
    injection = InjectionSummary(
        flagged=scan.flagged,
        risk_level=scan.risk_level,
        finding_count=scan.finding_count,
        pages=sorted({f["page"] for f in findings if f["page"]}),
        patterns=sorted({f["pattern_id"] for f in findings}),
    )

    # 6. Persist Contract + WorkflowRun -------------------------------
    config_snapshot = {
        **settings.safe_snapshot(),
        "llm": get_llm_client().describe(),
        "prompt_version": PROMPT_VERSION,
    }
    with session_scope() as db:
        contract = db.scalar(select(Contract).where(Contract.matter_id == matter_id,
                                                    Contract.file_sha256 == validation.sha256))
        if contract is None:
            contract = Contract(matter_id=matter_id, file_sha256=validation.sha256)
            db.add(contract)
        contract.contract_ref = contract_ref or path.stem[:60]
        contract.title = (title or path.stem)[:250]
        contract.source_file = _relative(path)
        contract.file_type = validation.extension
        contract.file_size_bytes = validation.size_bytes
        contract.page_count = page_count
        contract.parties = parties
        contract.effective_date = effective_date
        contract.effective_date_text = effective_text
        contract.raw_text = text
        contract.parse_status = ParseStatus.PARSED
        contract.parse_warnings = list(warnings) + [f"missing:{m}" for m in missing] + [f"uncertain:{u}" for u in uncertain]
        contract.injection_flagged = scan.flagged
        contract.injection_risk = scan.risk_level
        contract.injection_findings = findings
        contract.uploaded_by = user_id
        db.flush()

        run = db.get(WorkflowRun, run_id)
        if run is None:
            run = WorkflowRun(id=run_id, matter_id=matter_id, contract_id=contract.id, started_by=user_id)
            db.add(run)
        run.status = WorkflowStatus.RUNNING
        run.config_snapshot = config_snapshot
        db.flush()
        contract_info = {
            "id": contract.id,
            "contract_ref": contract.contract_ref,
            "title": contract.title,
            "source_file": contract.source_file,
            "file_type": contract.file_type,
            "sha256": validation.sha256,
            "page_count": page_count,
            "parties": parties,
            "effective_date": effective_date.isoformat() if effective_date else None,
            "effective_date_text": effective_text,
        }

    attach_orphan_audit_rows(run_id, matter_id)
    record_audit(run_id, matter_id, user_id, "FILE_INGESTED", NODE_SECURE_INTAKE,
                 f"{contract_info['contract_ref']} validated and parsed",
                 {"sha256": validation.sha256, "size": validation.size_bytes, "type": validation.extension})
    if scan.flagged:
        record_audit(run_id, matter_id, "injection_guard", "INJECTION_FLAGGED", NODE_SECURE_INTAKE,
                     scan.summary(), {"risk": scan.risk_level, "pages": injection.pages,
                                      "patterns": injection.patterns})

    injection_state = dump(injection)
    injection_state["findings"] = findings
    return {
        "contract": contract_info,
        "document_text": text,
        "pages": pages,
        "structured_clauses": structured_clauses,
        "injection": injection_state,
        "header_missing": list(missing),
        "header_uncertain": list(uncertain),
        "config_snapshot": config_snapshot,
        "workflow_status": "RUNNING",
        "node_message": (
            f"{contract_info['contract_ref']} parsed ({page_count or len(structured_clauses)} "
            f"{'pages' if page_count else 'rows'}, {len(text):,} chars); injection risk {scan.risk_level}"
        ),
    }
