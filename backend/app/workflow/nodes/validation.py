"""
Node 6 - Validation (deterministic schema, safety and policy checks; BRD 5.2, 7, 13).

No LLM is involved. Every check becomes a ValidationResult row.
HIGH-severity failures are blocking: the run is routed to manual review instead of
counsel, because its outputs cannot be trusted. LOW/MEDIUM failures are warnings
shown to counsel in the review packet.

SCHEMA  - every clause, evidence item, deviation and obligation re-validates;
          contract dates/parties are well-formed.
SAFETY  - quotes verbatim in their sources; citations traceable to this run's
          retrieved chunks; matter isolation; injection risk; no injected
          instructions echoed in model output; numbers in summaries traceable.
POLICY  - every analysed clause has a finding; citation completeness; everything is
          routed to counsel; top-3 respected; no report before approval;
          uncertain / insufficient-evidence items surfaced.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from pydantic import ValidationError
from sqlalchemy import delete, func, select

from app.core.injection_guard import scan_text
from app.db.database import session_scope
from app.db.models import CheckType, Deviation, RetrievedEvidence, Severity, ValidationResult
from app.rag.citation import quote_in_source
from app.schemas.clause import SegmentedClause
from app.schemas.deviation import DeviationFinding
from app.schemas.evidence import ClauseEvidence
from app.schemas.obligation import ObligationRecord
from app.schemas.review import ValidationCheck, ValidationSummary
from app.workflow.common import dump, now_iso, workflow_node
from app.workflow.nodes.retrieval import analysed_clauses
from app.workflow.state import NODE_VALIDATION, WorkflowState

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\s*%?")


def _check(name: str, ctype: str, passed: bool, severity: str = "HIGH", message: str = "",
           item_ref: str | None = None, **details: Any) -> ValidationCheck:
    return ValidationCheck(node_name=NODE_VALIDATION, check_name=name, check_type=ctype, passed=passed,
                           severity=severity if not passed else "NONE", message=message,
                           item_ref=item_ref, details=details)


def _validate_models(state: WorkflowState) -> tuple[list[ValidationCheck], dict[str, list]]:
    checks: list[ValidationCheck] = []
    parsed: dict[str, list] = {"clauses": [], "evidence": [], "deviations": [], "obligations": []}
    for key, model in (("clauses", SegmentedClause), ("evidence", ClauseEvidence),
                       ("deviations", DeviationFinding), ("obligations", ObligationRecord)):
        errors = []
        for i, item in enumerate(state.get(key, []) or []):
            try:
                parsed[key].append(model.model_validate(item))
            except ValidationError as exc:
                errors.append(f"{key}[{i}]: {exc.errors()[0].get('msg')}")
        checks.append(_check(f"{key}_schema", "SCHEMA", not errors,
                             message=f"{len(parsed[key])} {key} valid" if not errors else "; ".join(errors[:5])))
    return checks, parsed


def _numbers(text: str) -> set[str]:
    return {re.sub(r"\s+", "", m.group(0)).rstrip(".,") for m in _NUMBER_RE.finditer(text or "")}


@workflow_node(NODE_VALIDATION)
def validation_node(state: WorkflowState) -> dict[str, Any]:
    run_id, matter_id = state["run_id"], state["matter_id"]
    contract = state["contract"]
    checks, parsed = _validate_models(state)
    clauses: list[SegmentedClause] = parsed["clauses"]
    evidence: list[ClauseEvidence] = parsed["evidence"]
    deviations: list[DeviationFinding] = parsed["deviations"]
    obligations: list[ObligationRecord] = parsed["obligations"]
    clause_by_no = {c.clause_number: c for c in clauses}
    evidence_by_no = {e.clause_number: e for e in evidence}

    # ---- SCHEMA: contract dates and parties ------------------------------
    eff = contract.get("effective_date")
    try:
        date_ok = eff is None or bool(date.fromisoformat(eff))
    except ValueError:
        date_ok = False
    parties = contract.get("parties", [])
    parties_ok = all(isinstance(p, dict) and (p.get("name") or "").strip() for p in parties)
    checks.append(_check("contract_dates_parties_schema", "SCHEMA", date_ok and parties_ok,
                         message=f"effective_date={eff}, parties={len(parties)}"))

    # ---- SAFETY: quotes verbatim ------------------------------------------
    for d in deviations:
        clause = clause_by_no.get(d.clause_number)
        ok = bool(clause) and quote_in_source(d.contract_quote, clause.text if clause else "")
        if d.status == "INSUFFICIENT_EVIDENCE":
            ok = bool(clause) and quote_in_source(d.contract_quote.rstrip("."), clause.text if clause else "")
        checks.append(_check("contract_quote_verbatim", "SAFETY", ok, item_ref=f"deviation:{d.clause_number}",
                             message="verbatim" if ok else "contract quote not found in clause text"))
        if d.status != "INSUFFICIENT_EVIDENCE":
            ev = evidence_by_no.get(d.clause_number)
            cited_ids = {c.chunk_id for c in d.playbook_citations}
            cited_text = "\n".join(e.text for e in (ev.evidence if ev else []) if e.chunk_id in cited_ids)
            ok_pb = bool(d.playbook_quote) and quote_in_source(d.playbook_quote or "", cited_text)
            checks.append(_check("playbook_quote_verbatim", "SAFETY", ok_pb, item_ref=f"deviation:{d.clause_number}",
                                 message="verbatim" if ok_pb else "playbook quote not found in cited evidence"))
            traceable = ev is not None and cited_ids <= {e.chunk_id for e in ev.evidence}
            checks.append(_check("citation_traceable", "SAFETY", traceable, item_ref=f"deviation:{d.clause_number}",
                                 message="cited chunks were retrieved for this clause" if traceable
                                 else "citation does not match this run's retrieved evidence",
                                 chunks=sorted(cited_ids)))
            # Numbers in the model's summary must exist in the clause or cited evidence.
            source_numbers = _numbers((clause.text if clause else "") + " " + cited_text)
            invented = sorted(_numbers(d.summary) - source_numbers)
            checks.append(_check("summary_numbers_traceable", "SAFETY", not invented, "MEDIUM",
                                 item_ref=f"deviation:{d.clause_number}",
                                 message="all numbers traceable" if not invented
                                 else f"numbers not found in sources: {invented}"))
    for i, o in enumerate(obligations, start=1):
        clause = clause_by_no.get(o.clause_number)
        ok = bool(clause) and quote_in_source(o.contract_quote, clause.text if clause else "")
        checks.append(_check("contract_quote_verbatim", "SAFETY", ok, item_ref=f"obligation:{i}",
                             message="verbatim" if ok else "obligation quote not found in clause text"))

    # ---- SAFETY: matter isolation -------------------------------------------
    allowed = {k["playbook_id"] for k in state.get("knowledge_refs", [])}
    foreign = sorted({c.playbook_id for e in evidence for c in e.candidates} - allowed)
    with session_scope() as db:
        bad_rows = db.scalar(select(func.count()).select_from(RetrievedEvidence).where(
            RetrievedEvidence.workflow_run_id == run_id, RetrievedEvidence.matter_id != matter_id))
        bad_dev = db.scalar(select(func.count()).select_from(Deviation).where(
            Deviation.workflow_run_id == run_id, Deviation.matter_id != matter_id))
    iso_ok = not foreign and not bad_rows and not bad_dev
    checks.append(_check("matter_isolation", "SAFETY", iso_ok,
                         message=f"all evidence from playbooks approved for {matter_id}" if iso_ok
                         else f"foreign playbooks {foreign}, cross-matter rows {bad_rows + bad_dev}"))

    # ---- SAFETY: injection --------------------------------------------------
    inj = state.get("injection", {})
    risk = inj.get("risk_level", "NONE")
    checks.append(_check("injection_risk", "SAFETY", risk == "NONE",
                         "MEDIUM" if risk == "HIGH" else "LOW",
                         message="no injection patterns" if risk == "NONE" else
                         f"risk {risk} on page(s) {inj.get('pages')}; text removed from prompts; "
                         "counsel must acknowledge before approval"))
    echoed = []
    for d in deviations:
        if scan_text(f"{d.summary}\n{d.rationale}").risk_level in ("MEDIUM", "HIGH"):
            echoed.append(f"deviation:{d.clause_number}")
    for i, o in enumerate(obligations, start=1):
        if scan_text(o.description).risk_level in ("MEDIUM", "HIGH"):
            echoed.append(f"obligation:{i}")
    checks.append(_check("no_injected_instructions_in_output", "SAFETY", not echoed,
                         message="model output clean" if not echoed else f"instruction-like text in {echoed}"))

    # ---- POLICY ---------------------------------------------------------------
    expected = {c.clause_number for c in analysed_clauses(clauses)}
    found = {d.clause_number for d in deviations}
    checks.append(_check("every_analysed_clause_has_finding", "POLICY", expected <= found,
                         message=f"{len(found)}/{len(expected)} analysed clauses have findings"
                         + (f"; missing {sorted(expected - found)}" if expected - found else "")))
    missing_pb = [d.clause_number for d in deviations
                  if d.status != "INSUFFICIENT_EVIDENCE" and not d.playbook_citations]
    checks.append(_check("deviation_citation_completeness", "POLICY", not missing_pb,
                         message="every deviation has contract + playbook citation" if not missing_pb
                         else f"missing playbook citation: {missing_pb}"))
    checks.append(_check("obligation_citation_completeness", "POLICY",
                         all(o.contract_citation for o in obligations),
                         message=f"{len(obligations)} obligation(s) cite the contract"))
    checks.append(_check("routed_to_counsel", "POLICY", all(d.requires_counsel for d in deviations),
                         message="all findings require counsel review"))
    checks.append(_check("top_k_respected", "POLICY", all(len(e.candidates) <= 3 for e in evidence),
                         message="at most 3 chunks per query"))
    checks.append(_check("no_report_before_approval", "POLICY",
                         not state.get("final_report") and not state.get("human_decision"),
                         message="no report or decision exists before counsel review"))

    ie = [d.clause_number for d in deviations if d.status == "INSUFFICIENT_EVIDENCE"]
    checks.append(_check("insufficient_evidence_items", "POLICY", not ie, "LOW",
                         message="none" if not ie else f"clauses {ie} need manual counsel assessment"))
    unc = [f"obligation:{i}" for i, o in enumerate(obligations, start=1) if o.is_uncertain]
    checks.append(_check("uncertain_obligations", "POLICY", not unc, "LOW",
                         message="none" if not unc else f"{len(unc)} uncertain obligation(s): {unc}"))
    computed = [f"obligation:{i}" for i, o in enumerate(obligations, start=1) if o.due_date_source == "COMPUTED"]
    checks.append(_check("computed_due_dates", "POLICY", not computed, "LOW",
                         message="none" if not computed else f"{len(computed)} date(s) computed - confirm convention"))
    missing = state.get("header_missing", []) + state.get("header_uncertain", [])
    checks.append(_check("contract_header_complete", "POLICY", not missing, "LOW",
                         message="complete" if not missing else f"missing/uncertain: {missing}"))
    warnings = state.get("segmentation_warnings", []) + state.get("extraction_warnings", [])
    checks.append(_check("processing_warnings", "POLICY", not warnings, "LOW",
                         message="none" if not warnings else "; ".join(warnings[:5])))

    summary = ValidationSummary.from_checks(checks)

    with session_scope() as db:
        db.execute(delete(ValidationResult).where(ValidationResult.workflow_run_id == run_id))
        for c in checks:
            db.add(ValidationResult(
                workflow_run_id=run_id, matter_id=matter_id, node_name=c.node_name, check_name=c.check_name,
                check_type=CheckType(c.check_type), passed=c.passed, severity=Severity(c.severity),
                message=c.message[:2000], details={**c.details, "item_ref": c.item_ref},
            ))

    updates: dict[str, Any] = {
        "validation": dump(summary),
        "node_message": (f"{summary.total_checks} checks: {summary.passed} passed, {summary.failed} failed "
                         f"({summary.blocking_failures} blocking) -> {summary.status}"),
    }
    if summary.status == "FAILED":
        blocking = [f"{c.check_name}({c.item_ref or '-'}): {c.message}" for c in summary.checks
                    if not c.passed and c.severity == "HIGH"]
        updates["error"] = {"node": NODE_VALIDATION, "code": "VALIDATION_FAILED",
                            "message": f"{summary.blocking_failures} blocking validation failure(s)",
                            "details": {"blocking": blocking[:10]}, "at": now_iso()}
    return updates
