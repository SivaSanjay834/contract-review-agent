"""
Node 4 - Deviation Analysis.

For each analysed clause:
* Retrieval status != EVIDENCED -> deterministic "Insufficient Evidence" finding
  (no LLM call, so nothing can be invented).
* Otherwise one LLM call (prompts.build_deviation_prompt) returning a validated
  DeviationAssessmentLLM, then deterministic verification:
    - cited labels must exist in this clause's evidence (unknown labels are dropped);
    - contract_quote must appear verbatim in the clause text;
    - playbook_quote must appear verbatim in the cited evidence chunk(s);
    - near-miss quotes are replaced by the exact source sentence (and noted);
    - anything still unverifiable is kept but marked verified=False, which the
      Validation node treats as a blocking failure.
* LLM failure (timeout, auth, invalid output after repairs) -> manual review.

Findings are persisted to the Deviation table with both citations.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import delete, select

from app.db.database import session_scope
from app.db.models import Deviation, DeviationStatus, PlaybookRule, Severity
from app.llm.client import get_llm_client
from app.llm.prompts import PROMPT_VERSION, build_deviation_prompt
from app.rag.citation import INSUFFICIENT_EVIDENCE, contract_citation
from app.schemas.clause import SegmentedClause
from app.schemas.deviation import (
    DeviationAssessmentLLM,
    DeviationFinding,
    DeviationSummary,
    insufficient_evidence_finding,
)
from app.schemas.evidence import ClauseEvidence
from app.workflow.common import call_llm_with_rate_limit_wait, dump, verify_or_repair_quote, workflow_node
from app.workflow.nodes.retrieval import analysed_clauses
from app.workflow.state import NODE_DEVIATION_ANALYSIS, WorkflowState


def _clause_citation(contract: dict[str, Any], clause: SegmentedClause, quote: str):
    return contract_citation(
        contract_id=contract["contract_ref"],
        clause_number=clause.clause_number,
        clause_title=clause.title,
        text=quote,
        page=clause.page_start,
        source_file=contract.get("source_file", ""),
    )


def _analyse_one(state: WorkflowState, clause: SegmentedClause, evidence: ClauseEvidence
                 ) -> tuple[DeviationFinding, dict[str, Any]]:
    contract = state["contract"]
    system, user, name = build_deviation_prompt(clause, evidence)
    result = call_llm_with_rate_limit_wait(
        lambda: get_llm_client().generate_structured(
            system_prompt=system, user_prompt=user, schema=DeviationAssessmentLLM,
            prompt_name=name, prompt_version=PROMPT_VERSION),
        state["run_id"], state["matter_id"], NODE_DEVIATION_ANALYSIS,
    )
    a = result.data
    notes: list[str] = [f"normalised: {n}" for n in a.normalized_fields]
    verified = True

    # Model decided the evidence does not cover this clause.
    if a.status == "INSUFFICIENT_EVIDENCE":
        finding = insufficient_evidence_finding(
            clause.clause_number, clause.title, clause.clause_type, clause.text,
            _clause_citation(contract, clause, clause.text[:300]),
            reason=a.summary.removeprefix(f"{INSUFFICIENT_EVIDENCE}:").strip() or "model found the evidence "
                                                                                 "does not cover this clause",
        )
        finding.source = "LLM"
        finding.llm_meta = result.meta.to_dict()
        return finding, result.meta.to_dict()

    # 1. Labels must exist in the retrieved evidence for THIS clause.
    known = [label for label in a.playbook_labels if evidence.by_label(label)]
    unknown = sorted(set(a.playbook_labels) - set(known))
    if unknown:
        notes.append(f"Dropped unknown evidence label(s): {unknown}.")
    if not known:
        known = evidence.labels[:1]
        verified = False
        notes.append("Model cited no valid evidence label; defaulted to the top evidence chunk for review.")
    cited = [evidence.by_label(label) for label in known]

    # 2. Contract quote must be verbatim in the clause.
    contract_quote, note = verify_or_repair_quote(a.contract_quote, clause.text)
    if note:
        notes.append(f"Contract quote: {note}")
    if contract_quote is None:
        verified = False
        contract_quote = a.contract_quote

    # 3. Playbook quote must be verbatim in the cited evidence.
    cited_text = "\n".join(e.text for e in cited)
    playbook_quote, note = verify_or_repair_quote(a.playbook_quote, cited_text)
    if note:
        notes.append(f"Playbook quote: {note}")
    if playbook_quote is None:
        verified = False
        playbook_quote = a.playbook_quote

    finding = DeviationFinding(
        clause_number=clause.clause_number,
        clause_title=clause.title,
        clause_type=clause.clause_type or "Other",
        status=a.status,
        severity=a.severity,
        matched_position=a.matched_position,
        summary=a.summary,
        rationale=a.rationale,
        contract_quote=contract_quote,
        playbook_quote=playbook_quote,
        contract_citation=_clause_citation(contract, clause, contract_quote),
        playbook_citations=[e.citation for e in cited],
        playbook_rule_id=cited[0].rule_id or None,
        source="LLM",
        verified=verified,
        verification_notes=notes,
        llm_meta=result.meta.to_dict(),
    )
    return finding, result.meta.to_dict()


@workflow_node(NODE_DEVIATION_ANALYSIS)
def deviation_analysis_node(state: WorkflowState) -> dict[str, Any]:
    contract = state["contract"]
    clauses = analysed_clauses([SegmentedClause.model_validate(c) for c in state["clauses"]])
    evidence_by_clause = {e["clause_number"]: ClauseEvidence.model_validate(e) for e in state.get("evidence", [])}

    findings: list[DeviationFinding] = []
    llm_calls: list[dict[str, Any]] = []
    for clause in clauses:
        ev = evidence_by_clause.get(clause.clause_number)
        if ev is None or ev.status != "EVIDENCED":
            reason = (ev.message.removeprefix(f"{INSUFFICIENT_EVIDENCE}:").strip() if ev
                      else "no retrieval was performed for this clause.")
            findings.append(insufficient_evidence_finding(
                clause.clause_number, clause.title, clause.clause_type, clause.text,
                _clause_citation(contract, clause, clause.text[:300]), reason,
            ))
            continue
        finding, meta = _analyse_one(state, clause, ev)
        findings.append(finding)
        llm_calls.append({**meta, "node": NODE_DEVIATION_ANALYSIS, "clause": clause.clause_number})

    # Persist
    clause_db = {c.clause_number: c.db_id for c in clauses}
    with session_scope() as db:
        rule_ids = {r.rule_id: r.id for r in db.scalars(select(PlaybookRule))}
        db.execute(delete(Deviation).where(Deviation.workflow_run_id == state["run_id"]))
        for f in findings:
            row = Deviation(
                workflow_run_id=state["run_id"], matter_id=state["matter_id"],
                clause_id=clause_db[f.clause_number],
                playbook_rule_id=rule_ids.get(f.playbook_rule_id or ""),
                clause_type=f.clause_type, status=DeviationStatus(f.status), severity=Severity(f.severity),
                summary=f.summary, rationale=f.rationale, contract_quote=f.contract_quote,
                playbook_quote=f.playbook_quote,
                contract_citation=f.contract_citation.model_dump(mode="json"),
                playbook_citations=[c.model_dump(mode="json") for c in f.playbook_citations],
                requires_counsel=True,
            )
            db.add(row)
            db.flush()
            f.db_id = row.id

    summary = DeviationSummary.from_findings(findings)
    unverified = [f.clause_number for f in findings if not f.verified]
    return {
        "deviations": [dump(f) for f in findings],
        "llm_calls": llm_calls,
        "node_message": (
            f"{summary.total} clause(s) analysed {summary.by_status}; {len(llm_calls)} LLM call(s); "
            f"unverified quotes: {unverified or 'none'}"
        ),
    }
