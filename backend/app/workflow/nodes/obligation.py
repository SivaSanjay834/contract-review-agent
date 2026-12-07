"""
Node 5 - Obligation Extraction.

1. Send the substantive clauses to the LLM in small batches (keeps each response
   well inside the token limit) and validate each reply as ObligationBatchLLM.
2. Verify every obligation deterministically:
   - the clause number must exist (obligations that cannot be cited are dropped and reported);
   - contract_quote must be verbatim in that clause (near-misses repaired, else unverified);
   - a stated due_date must actually appear in the clause (year check), else it is removed;
   - the obligated party must be one of the contract parties (or both/either), else uncertain.
3. Resolve relative timing in Python (schemas.obligation.resolve_due_date). The initial
   term length is used only if its quote is verbatim in the contract.
4. Attach playbook citations from the clause's Legal Retrieval evidence; when the
   clause had none, the obligation is labelled NOT_EVIDENCED (no invented link).
5. Persist Obligation rows.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from sqlalchemy import delete

from app.db.database import session_scope
from app.db.models import Obligation
from app.llm.client import get_llm_client
from app.llm.prompts import PROMPT_VERSION, build_obligation_prompt
from app.rag.citation import NOT_EVIDENCED, contract_citation, quote_in_source
from app.schemas.clause import SegmentedClause
from app.schemas.evidence import ClauseEvidence
from app.schemas.obligation import (
    ObligationBatchLLM,
    ObligationLLM,
    ObligationRecord,
    ObligationSummary,
    resolve_due_date,
)
from app.workflow.common import call_llm_with_rate_limit_wait, dump, verify_or_repair_quote, workflow_node
from app.workflow.state import NODE_OBLIGATION_EXTRACTION, WorkflowState

# Definitions stay in: they often carry the initial term length needed to compute renewal deadlines.
EXCLUDED_TYPES = {"Signatures", "Parties and Recitals"}
BATCH_CHAR_BUDGET = 1400
_PARTY_WORDS = {"both", "either", "each", "the parties", "parties", "each party"}


def _batches(clauses: list[SegmentedClause]) -> list[list[SegmentedClause]]:
    batches: list[list[SegmentedClause]] = []
    current: list[SegmentedClause] = []
    size = 0
    for c in clauses:
        length = len(c.text) + len(c.title) + 10
        if current and size + length > BATCH_CHAR_BUDGET:
            batches.append(current)
            current, size = [], 0
        current.append(c)
        size += length
    if current:
        batches.append(current)
    return batches


def _resolve_clause(number: str, by_number: dict[str, SegmentedClause]) -> SegmentedClause | None:
    """'2.2' -> clause '2'; 'Clause 4' -> '4'."""
    n = number.strip()
    n = re.sub(r"^(clause|section)\s+", "", n, flags=re.IGNORECASE)
    if n in by_number:
        return by_number[n]
    head = n.split(".")[0]
    return by_number.get(head)


def _party_known(party: str, parties: list[dict[str, Any]]) -> bool:
    p = party.strip().lower()
    if not p or p == NOT_EVIDENCED.lower():
        return False
    if any(w in p for w in _PARTY_WORDS):
        return True
    for known in parties:
        name, role = (known.get("name") or "").lower(), (known.get("role") or "").lower()
        if (role and role in p) or (name and (name in p or p in name)):
            return True
    return False


def _to_record(o: ObligationLLM, clause: SegmentedClause, contract: dict[str, Any], effective: date | None,
               term_months: int | None, evidence: ClauseEvidence | None) -> ObligationRecord:
    notes: list[str] = []
    uncertain, reasons = o.is_uncertain, [o.uncertainty_reason] if o.uncertainty_reason else []
    verified = True

    quote, note = verify_or_repair_quote(o.contract_quote, clause.text)
    if note:
        notes.append(f"Contract quote: {note}")
    if quote is None:
        verified = False
        quote = o.contract_quote

    due_date, source, basis = None, "NONE", None
    if o.due_date:
        stated = date.fromisoformat(o.due_date)
        if str(stated.year) in clause.text:
            due_date, source, basis = stated, "STATED", "date written in the clause"
        else:
            uncertain = True
            reasons.append(f"model gave due date {o.due_date} that is not written in the clause")
    if due_date is None and o.relative_due is not None:
        computed, basis = resolve_due_date(o.relative_due, effective, term_months)
        if computed:
            due_date, source = computed, "COMPUTED"
        elif o.relative_due.anchor in ("EFFECTIVE_DATE", "INITIAL_TERM_END"):
            uncertain = True
            reasons.append(f"due date could not be computed: {basis}")

    party = o.party
    if not _party_known(party, contract.get("parties", [])):
        uncertain = True
        reasons.append(f"party '{party}' does not match a contract party")

    citations, ev_status = [], "NOT_EVIDENCED"
    if evidence is not None and evidence.status == "EVIDENCED":
        citations, ev_status = [e.citation for e in evidence.evidence], "EVIDENCED"

    return ObligationRecord(
        clause_number=clause.clause_number,
        clause_title=clause.title,
        description=o.description,
        party=party,
        owner=o.owner,
        due_date=due_date,
        due_date_text=o.due_date_text,
        due_date_source=source,
        due_date_basis=basis,
        recurrence=o.recurrence,
        renewal_details=o.renewal_details,
        notice_details=o.notice_details,
        is_uncertain=uncertain,
        uncertainty_reason=(("; ".join(dict.fromkeys(r for r in reasons if r)) or "Flagged as uncertain.")
                            if uncertain else None),
        contract_quote=quote,
        contract_citation=contract_citation(contract["contract_ref"], clause.clause_number, clause.title,
                                            quote, clause.page_start, contract.get("source_file", "")),
        playbook_citations=citations,
        playbook_evidence_status=ev_status,
        verified=verified,
        verification_notes=notes,
    )


@workflow_node(NODE_OBLIGATION_EXTRACTION)
def obligation_extraction_node(state: WorkflowState) -> dict[str, Any]:
    contract = state["contract"]
    all_clauses = [SegmentedClause.model_validate(c) for c in state["clauses"]]
    clauses = [c for c in all_clauses if c.clause_type not in EXCLUDED_TYPES]
    by_number = {c.clause_number: c for c in all_clauses}
    evidence_by_clause = {e["clause_number"]: ClauseEvidence.model_validate(e) for e in state.get("evidence", [])}
    effective = date.fromisoformat(contract["effective_date"]) if contract.get("effective_date") else None

    raw: list[ObligationLLM] = []
    term_months: int | None = None
    warnings: list[str] = []
    llm_calls: list[dict[str, Any]] = []
    for batch in _batches(clauses):
        system, user, name = build_obligation_prompt(batch, contract.get("parties", []), effective)
        result = call_llm_with_rate_limit_wait(
            lambda s=system, u=user, n=name: get_llm_client().generate_structured(
                system_prompt=s, user_prompt=u, schema=ObligationBatchLLM,
                prompt_name=n, prompt_version=PROMPT_VERSION),
            state["run_id"], state["matter_id"], NODE_OBLIGATION_EXTRACTION,
        )
        llm_calls.append({**result.meta.to_dict(), "node": NODE_OBLIGATION_EXTRACTION,
                          "clauses": [c.clause_number for c in batch]})
        raw.extend(result.data.obligations)
        if term_months is None and result.data.initial_term_months:
            if quote_in_source(result.data.initial_term_quote or "", state["document_text"]):
                term_months = result.data.initial_term_months
            else:
                warnings.append("Model's initial term length was ignored: its quote is not in the contract.")

    records: list[ObligationRecord] = []
    seen: set[tuple[str, str]] = set()
    for o in raw:
        clause = _resolve_clause(o.clause_number, by_number)
        if clause is None:
            warnings.append(f"Dropped obligation '{o.description[:60]}': clause '{o.clause_number}' does not exist.")
            continue
        key = (clause.clause_number, " ".join(o.contract_quote.lower().split()))
        if key in seen:
            continue
        seen.add(key)
        records.append(_to_record(o, clause, contract, effective, term_months,
                                  evidence_by_clause.get(clause.clause_number)))

    with session_scope() as db:
        db.execute(delete(Obligation).where(Obligation.workflow_run_id == state["run_id"]))
        for r in records:
            row = Obligation(
                workflow_run_id=state["run_id"], matter_id=state["matter_id"], contract_id=contract["id"],
                clause_id=by_number[r.clause_number].db_id, description=r.description, party=r.party,
                owner=r.owner, due_date=r.due_date, due_date_text=r.due_date_text, recurrence=r.recurrence,
                renewal_details=r.renewal_details, notice_details=r.notice_details,
                is_uncertain=r.is_uncertain, uncertainty_reason=r.uncertainty_reason,
                contract_quote=r.contract_quote,
                contract_citation=r.contract_citation.model_dump(mode="json"),
                playbook_citations=[c.model_dump(mode="json") for c in r.playbook_citations],
            )
            db.add(row)
            db.flush()
            r.db_id = row.id

    summary = ObligationSummary.from_records(records)
    return {
        "obligations": [dump(r) for r in records],
        "initial_term_months": term_months,
        "extraction_warnings": warnings,
        "llm_calls": llm_calls,
        "node_message": (
            f"{summary.total} obligation(s) extracted in {len(llm_calls)} LLM call(s); "
            f"{summary.uncertain} uncertain, {summary.computed_dates} computed date(s); "
            f"initial term {term_months or 'not evidenced'} months"
        ),
    }
