"""
Node 2 - Clause Segmentation.

Deterministic first:
* PDF text: split on numbered headings ("8. Limitation of Liability"), schedule
  headings ("Schedule A - Service Description") and the signature block. Text before
  the first heading becomes the "Parties and Recitals" preamble.
* CSV/JSON: clauses already arrive as rows (with exact char spans).
* Each clause keeps its EXACT source text, char span and page span.

Classification:
* Title keywords (schemas.clause.classify_by_title) - no LLM needed for standard headings.
* LLM fallback (one batched call) only for headings no keyword matches. If that call
  fails, those clauses are marked "Other"/UNCLASSIFIED and reported - the run continues
  because classification of non-standard headings is not required for the reviewed types.

Each clause is scanned by the injection guard and persisted as a Clause row.
"""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy import delete

from app.core.injection_guard import scan_text
from app.db.database import session_scope
from app.db.models import Clause
from app.llm.client import LLMError, get_llm_client
from app.llm.prompts import PROMPT_VERSION, build_classification_prompt
from app.schemas.clause import (
    ClauseClassificationBatch,
    SegmentationResult,
    SegmentedClause,
    classify_by_title,
    sort_key,
)
from app.workflow.common import NodeFailure, call_llm_with_rate_limit_wait, dump, workflow_node
from app.workflow.state import NODE_CLAUSE_SEGMENTATION, WorkflowState

_NUMBERED_HEADING = re.compile(r"^(?P<num>\d{1,2})\.\s+(?P<title>[A-Z][A-Za-z ,&/'()\-]{1,80})$")
_SCHEDULE_HEADING = re.compile(
    r"^(?P<kind>Schedule|Annex|Annexure|Appendix|Exhibit)\s+(?P<id>[A-Z0-9]{1,3})\b\s*(?:[-–—:]\s*(?P<title>.+))?$",
    re.IGNORECASE,
)
_SIGNATURE_HEADING = re.compile(r"^(signatures?|execution|signed by the parties|in witness whereof.*)$", re.IGNORECASE)


def _page_for(offset: int, pages: list[dict[str, Any]]) -> int | None:
    for p in pages:
        if p["char_start"] <= offset < p["char_end"]:
            return p["page_number"]
    return pages[-1]["page_number"] if pages and offset >= pages[-1]["char_end"] else None


def _detect_heading(line: str) -> tuple[str, str, str] | None:
    """Return (kind, clause_number, title) if the line is a clause heading."""
    stripped = line.strip()
    if m := _NUMBERED_HEADING.match(stripped):
        title = m.group("title").strip()
        if len(title.split()) <= 8 and not title.endswith("."):
            return "NUMBERED", m.group("num"), title
    if m := _SCHEDULE_HEADING.match(stripped):
        number = f"{m.group('kind').title()} {m.group('id').upper()}"
        return "SCHEDULE", number, (m.group("title") or number).strip()
    if _SIGNATURE_HEADING.match(stripped):
        return "SIGNATURES", "Signatures", stripped
    return None


def _segment_text(text: str, pages: list[dict[str, Any]]) -> tuple[list[SegmentedClause], list[str]]:
    warnings: list[str] = []
    headings: list[tuple[int, int, str, str, str]] = []  # (line_start, line_end, kind, number, title)
    for m in re.finditer(r"[^\n]+", text):
        detected = _detect_heading(m.group(0))
        if detected:
            headings.append((m.start(), m.end(), *detected))

    if not headings:
        raise NodeFailure("SEGMENTATION_FAILED",
                          "No numbered clause headings were found; the document needs manual segmentation.")

    clauses: list[SegmentedClause] = []

    def make(number: str, title: str, kind: str, start: int, end: int) -> None:
        body = text[start:end]
        lead = len(body) - len(body.lstrip())
        body = body.strip()
        if not body:
            warnings.append(f"Heading '{number} {title}' has no body text.")
            return
        s = start + lead
        e = s + len(body)
        if kind == "SCHEDULE":
            ctype, conf, method = "Schedule", 1.0, "TITLE_RULE"
        elif kind == "SIGNATURES":
            ctype, conf, method = "Signatures", 1.0, "TITLE_RULE"
        elif kind == "PREAMBLE":
            ctype, conf, method = "Parties and Recitals", 1.0, "TITLE_RULE"
        else:
            ctype, conf = classify_by_title(title)
            method = "TITLE_RULE" if ctype else "UNCLASSIFIED"
        clauses.append(SegmentedClause(
            clause_number=number, title=title, text=body, char_start=s, char_end=e,
            page_start=_page_for(s, pages), page_end=_page_for(max(s, e - 1), pages),
            clause_type=ctype, classification_confidence=conf, classification_method=method,
        ))

    if headings[0][0] > 0:
        make("0", "Parties and Recitals", "PREAMBLE", 0, headings[0][0])
    seen: set[str] = set()
    for i, (_ls, line_end, kind, number, title) in enumerate(headings):
        body_end = headings[i + 1][0] if i + 1 < len(headings) else len(text)
        if number in seen:
            warnings.append(f"Duplicate heading number '{number}' - kept as '{number}b'.")
            number = f"{number}b"
        seen.add(number)
        make(number, title, kind, line_end, body_end)
    return clauses, warnings


def _segment_structured(rows: list[dict[str, Any]]) -> list[SegmentedClause]:
    clauses = []
    for r in rows:
        title = r.get("clause_title") or ""
        ctype, conf = classify_by_title(title)
        clauses.append(SegmentedClause(
            clause_number=str(r["clause_number"]), title=title, text=r["clause_text"],
            char_start=r["char_start"], char_end=r["char_end"],
            clause_type=ctype, classification_confidence=conf,
            classification_method="TITLE_RULE" if ctype else "UNCLASSIFIED",
        ))
    return clauses


def _llm_classify(clauses: list[SegmentedClause], state: WorkflowState) -> tuple[list[dict[str, Any]], list[str]]:
    """Classify headings no keyword matched. Returns (llm_call_meta list, warnings)."""
    pending = [c for c in clauses if c.clause_type is None]
    if not pending:
        return [], []
    system, user, name = build_classification_prompt(pending)
    try:
        result = call_llm_with_rate_limit_wait(
            lambda: get_llm_client().generate_structured(
                system_prompt=system, user_prompt=user, schema=ClauseClassificationBatch,
                prompt_name=name, prompt_version=PROMPT_VERSION),
            state["run_id"], state["matter_id"], NODE_CLAUSE_SEGMENTATION,
        )
    except LLMError as exc:
        for c in pending:
            c.clause_type, c.classification_method, c.classification_confidence = "Other", "UNCLASSIFIED", 0.0
        return [], [f"LLM classification unavailable ({exc.code}); {len(pending)} clause(s) set to 'Other'."]

    by_number = {c.clause_number: c for c in result.data.classifications}
    warnings = []
    for c in pending:
        item = by_number.get(c.clause_number)
        if item is None:
            c.clause_type, c.classification_method = "Other", "UNCLASSIFIED"
            warnings.append(f"Clause {c.clause_number}: model returned no classification; set to 'Other'.")
            continue
        c.clause_type = item.clause_type
        c.classification_confidence = item.confidence
        c.classification_method = "LLM"
        if item.confidence < 0.6:
            warnings.append(f"Clause {c.clause_number}: low-confidence classification '{item.clause_type}' "
                            f"({item.confidence:.2f}).")
    return [{**result.meta.to_dict(), "node": NODE_CLAUSE_SEGMENTATION}], warnings


@workflow_node(NODE_CLAUSE_SEGMENTATION)
def clause_segmentation_node(state: WorkflowState) -> dict[str, Any]:
    contract = state["contract"]
    if state.get("structured_clauses"):
        clauses, warnings = _segment_structured(state["structured_clauses"]), []
    else:
        clauses, warnings = _segment_text(state["document_text"], state.get("pages", []))

    llm_calls, llm_warnings = _llm_classify(clauses, state)
    warnings += llm_warnings

    # Re-validate after classification (clause_key is derived in the validator).
    clauses = [SegmentedClause.model_validate(c.model_dump()) for c in clauses]

    for c in clauses:
        scan = scan_text(c.text, source=f"clause {c.clause_number}")
        c.injection_flagged, c.injection_risk = scan.flagged, scan.risk_level

    clauses.sort(key=lambda c: sort_key(c.clause_number))

    with session_scope() as db:
        db.execute(delete(Clause).where(Clause.workflow_run_id == state["run_id"]))
        for c in clauses:
            row = Clause(
                contract_id=contract["id"], matter_id=state["matter_id"], workflow_run_id=state["run_id"],
                clause_number=c.clause_number, title=c.title, clause_type=c.clause_type, clause_key=c.clause_key,
                text=c.text, page_start=c.page_start, page_end=c.page_end, char_start=c.char_start,
                char_end=c.char_end, classification_confidence=c.classification_confidence,
                injection_flagged=c.injection_flagged,
            )
            db.add(row)
            db.flush()
            c.db_id = row.id

    result = SegmentationResult(
        contract_ref=contract["contract_ref"],
        clause_count=len(clauses),
        clauses=clauses,
        reviewable_count=sum(c.is_reviewable for c in clauses),
        unclassified=[c.clause_number for c in clauses if c.classification_method == "UNCLASSIFIED"],
        warnings=warnings,
    )
    flagged = [c.clause_number for c in clauses if c.injection_flagged]
    return {
        "clauses": [dump(c) for c in result.clauses],
        "segmentation_warnings": result.warnings,
        "llm_calls": llm_calls,
        "node_message": (
            f"{result.clause_count} clauses segmented, {result.reviewable_count} reviewable; "
            f"{len(llm_calls)} LLM call(s); injection flagged in {flagged or 'none'}"
        ),
    }
