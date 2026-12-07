"""
Shared helpers for workflow nodes.

* `workflow_node(name)` - decorator every node uses. It records NODE_ENTER /
  NODE_EXIT / NODE_ERROR audit events, keeps WorkflowRun.current_node and
  node_status up to date, times the node, appends to `node_history`, and turns
  ANY exception into a controlled `error` (=> manual-review route) so the graph
  never crashes (BRD 10 Reliability). LangGraph's interrupt is re-raised untouched.
* `NodeFailure` - raise this inside a node for an expected, coded failure.
* `call_llm_with_rate_limit_wait` - waits and retries on provider rate limits
  (BRD 10 performance target excludes external API throttling).
* `verify_or_repair_quote` - keeps quotes verbatim: an exact match passes; a
  near-match is replaced by the exact source sentence (and noted); otherwise None.
"""

from __future__ import annotations

import difflib
import functools
import logging
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, TypeVar

from langgraph.errors import GraphBubbleUp
from sqlalchemy import select

from app.core.logging import mask_secrets
from app.db.database import session_scope
from app.db.models import AuditLog, WorkflowRun, WorkflowStatus
from app.llm.client import LLMError, LLMRateLimitError
from app.rag.citation import quote_in_source
from app.workflow.state import NODE_LABELS, WorkflowState

logger = logging.getLogger(__name__)

T = TypeVar("T")

RATE_LIMIT_WAITS_SECONDS = (20, 40)
QUOTE_REPAIR_MIN_RATIO = 0.85


class NodeFailure(Exception):
    """Expected, coded failure inside a node (routes to manual review)."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------
# Persistence helpers
# ----------------------------------------------------------------------
def run_exists(run_id: str) -> bool:
    with session_scope() as db:
        return db.get(WorkflowRun, run_id) is not None


def record_audit(run_id: str | None, matter_id: str | None, actor: str, event_type: str,
                 node: str | None = None, message: str = "", details: dict[str, Any] | None = None) -> None:
    """Write one audit row. Before the WorkflowRun row exists, the run id is kept in details."""
    try:
        with session_scope() as db:
            has_run = bool(run_id) and db.get(WorkflowRun, run_id) is not None
            payload = dict(details or {})
            if run_id and not has_run:
                payload["run_id"] = run_id
            db.add(AuditLog(
                workflow_run_id=run_id if has_run else None,
                matter_id=matter_id,
                actor=actor,
                event_type=event_type,
                node_name=node,
                message=mask_secrets(message)[:2000],
                details=payload,
            ))
    except Exception as exc:  # audit must never break the workflow
        logger.error("Audit write failed: %s", exc)


def update_run(run_id: str, *, node: str | None = None, node_state: str | None = None,
               status: WorkflowStatus | None = None, **fields: Any) -> None:
    """Update the WorkflowRun row if it exists (it is created by Secure Intake)."""
    try:
        with session_scope() as db:
            run = db.get(WorkflowRun, run_id)
            if run is None:
                return
            if node:
                run.current_node = node
            if node and node_state:
                ns = dict(run.node_status or {})
                ns[node] = {"status": node_state, "at": now_iso()}
                run.node_status = ns  # reassign so SQLAlchemy detects the JSON change
            if status is not None:
                run.status = status
            for key, value in fields.items():
                setattr(run, key, value)
    except Exception as exc:
        logger.error("WorkflowRun update failed: %s", exc)


def attach_orphan_audit_rows(run_id: str, matter_id: str) -> None:
    """After the WorkflowRun row is created, link audit rows written before it existed."""
    with session_scope() as db:
        rows = db.scalars(select(AuditLog).where(AuditLog.workflow_run_id.is_(None),
                                                 AuditLog.matter_id == matter_id))
        for row in rows:
            if (row.details or {}).get("run_id") == run_id:
                row.workflow_run_id = run_id


# ----------------------------------------------------------------------
# Node decorator
# ----------------------------------------------------------------------
def workflow_node(name: str) -> Callable[[Callable[[WorkflowState], dict[str, Any]]], Callable[[WorkflowState], dict[str, Any]]]:
    label = NODE_LABELS.get(name, name)

    def decorator(fn: Callable[[WorkflowState], dict[str, Any]]) -> Callable[[WorkflowState], dict[str, Any]]:
        @functools.wraps(fn)
        def wrapper(state: WorkflowState) -> dict[str, Any]:
            run_id, matter_id = state.get("run_id"), state.get("matter_id")
            started_at, t0 = now_iso(), time.perf_counter()
            record_audit(run_id, matter_id, name, "NODE_ENTER", name, f"{label} started")
            update_run(run_id, node=name, node_state="RUNNING")
            try:
                updates = fn(state) or {}
            except GraphBubbleUp:
                # LangGraph interrupt (Counsel Review pause) - not an error.
                update_run(run_id, node=name, node_state="PAUSED")
                raise
            except Exception as exc:  # noqa: BLE001 - every failure becomes a controlled route
                duration = int((time.perf_counter() - t0) * 1000)
                code = getattr(exc, "code", None) or type(exc).__name__.upper()
                details = getattr(exc, "details", None) or (exc.to_dict() if isinstance(exc, LLMError) else {})
                message = mask_secrets(str(exc))[:1500]
                logger.error("Node %s failed [%s]: %s", name, code, message)
                error = {"node": name, "code": str(code), "message": message, "details": details, "at": now_iso()}
                record_audit(run_id, matter_id, name, "NODE_ERROR", name, message, {"code": code, **details})
                update_run(run_id, node=name, node_state="FAILED", error_message=f"[{code}] {message}")
                return {
                    "error": error,
                    "errors": [error],
                    "current_node": name,
                    "node_history": [{
                        "node": name, "label": label, "status": "FAILED", "started_at": started_at,
                        "finished_at": now_iso(), "duration_ms": duration, "message": f"[{code}] {message}",
                    }],
                }

            duration = int((time.perf_counter() - t0) * 1000)
            message = str(updates.pop("node_message", f"{label} completed"))
            failed = bool(updates.get("error"))
            record_audit(run_id, matter_id, name, "NODE_ERROR" if failed else "NODE_EXIT", name, message,
                         {"duration_ms": duration})
            update_run(run_id, node=name, node_state="FAILED" if failed else "COMPLETED")
            history = list(updates.pop("node_history", []))
            history.append({
                "node": name, "label": label, "status": "FAILED" if failed else "COMPLETED",
                "started_at": started_at, "finished_at": now_iso(), "duration_ms": duration, "message": message,
            })
            updates["node_history"] = history
            updates["current_node"] = name
            if failed:
                updates["errors"] = [updates["error"]]
            return updates

        return wrapper

    return decorator


# ----------------------------------------------------------------------
# LLM helper
# ----------------------------------------------------------------------
def call_llm_with_rate_limit_wait(fn: Callable[[], T], run_id: str | None = None,
                                  matter_id: str | None = None, node: str = "") -> T:
    """Run an LLM call; on a provider rate limit wait 20s then 40s before giving up."""
    for attempt, wait in enumerate((0, *RATE_LIMIT_WAITS_SECONDS)):
        if wait:
            record_audit(run_id, matter_id, node, "LLM_RATE_LIMIT_WAIT", node,
                         f"Rate limited by the LLM provider; waiting {wait}s (attempt {attempt + 1}).")
            time.sleep(wait)
        try:
            return fn()
        except LLMRateLimitError:
            if attempt == len(RATE_LIMIT_WAITS_SECONDS):
                raise
    raise RuntimeError("unreachable")


# ----------------------------------------------------------------------
# Quote verification
# ----------------------------------------------------------------------
# Sentence boundaries: after . ; : + whitespace, at line breaks, and before a
# sub-clause number such as "4.4 " that starts a new provision mid-line.
_BOUNDARY_RE = re.compile(r"(?<=[.;:])\s+|\n+|\s+(?=\d+(?:\.\d+)+\s)")
_SUBCLAUSE_NUM_RE = re.compile(r"(?:(?<=\s)|^)\(?\d+(?:\.\d+)+\)?\s+")
MAX_WINDOW_SENTENCES = 4
MIN_SEGMENT_CHARS = 3


def _norm(text: str) -> str:
    text = (text.replace("\u2019", "'").replace("\u2018", "'")
            .replace("\u201c", '"').replace("\u201d", '"'))
    return re.sub(r"\s+", " ", text).strip().lower()


def _norm_no_numbers(text: str) -> str:
    """Normalise and drop sub-clause numbers ("11.1 ", "(4.4) ") for similarity scoring."""
    return _norm(_SUBCLAUSE_NUM_RE.sub(" ", text))


def _clean_quote(quote: str) -> str:
    q = quote.strip().strip('"').strip("\u201c\u201d").strip()
    q = re.sub(r"(\.\.\.|\u2026)\s*$", "", q).strip()
    return q


def _sentence_spans(source_text: str) -> list[tuple[int, int]]:
    """(start, end) offsets of each sentence-like segment in source_text."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for m in _BOUNDARY_RE.finditer(source_text):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(source_text):
        spans.append((pos, len(source_text)))
    out = []
    for s, e in spans:
        while s < e and source_text[s].isspace():
            s += 1
        while e > s and source_text[e - 1].isspace():
            e -= 1
        if e - s >= MIN_SEGMENT_CHARS:
            out.append((s, e))
    return out


def _token_pattern_match(quote: str, source_text: str) -> tuple[int, int] | None:
    """
    Exact word-for-word match that tolerates (a) any whitespace/line breaks,
    (b) curly vs straight quotes, and (c) sub-clause numbers in the source that the
    quote omitted. Returns the span of the verbatim substring in source_text.
    """
    tokens = _SUBCLAUSE_NUM_RE.sub(" ", quote).split()
    if len(tokens) < 3:
        return None
    parts = []
    for tok in tokens:
        esc = re.escape(tok)
        esc = esc.replace("'", "['\u2018\u2019]").replace('"', '["\u201c\u201d]')
        esc = esc.replace("\\u2019", "['\u2018\u2019]")
        parts.append(esc)
    gap = r"\s+(?:\(?\d+(?:\.\d+)+\)?\s+)?"
    m = re.search(gap.join(parts), source_text, flags=re.IGNORECASE)
    return (m.start(), m.end()) if m else None


def verify_or_repair_quote(quote: str | None, source_text: str) -> tuple[str | None, str | None]:
    """
    Make sure a model quote is verbatim source text.

    Returns (quote_to_store, note):
    1. exact (normalised) match                          -> (quote, None)
    2. same words, but sub-clause numbers / line breaks
       / quote characters differ                          -> (exact source substring, note)
    3. >= 85% similar to a contiguous window of 1-4
       source sentences (numbers ignored when scoring)    -> (exact source substring, note)
    4. otherwise                                          -> (None, reason)  => verification fails

    Steps 2-3 always return text copied from `source_text`, so the stored quote
    passes `quote_in_source` in the Validation node; fabricated quotes stay below
    the threshold and fail.
    """
    if not quote or not quote.strip():
        return None, "empty quote"
    if quote_in_source(quote, source_text):
        return quote.strip(), None

    cleaned = _clean_quote(quote)
    if cleaned and quote_in_source(cleaned, source_text):
        return cleaned, None

    span = _token_pattern_match(cleaned, source_text)
    if span:
        return source_text[span[0]:span[1]], (
            "Model quote matched the source word for word after ignoring sub-clause numbering and line "
            "breaks; stored the exact source text."
        )

    q = _norm_no_numbers(cleaned)
    if not q:
        return None, "empty quote"
    spans = _sentence_spans(source_text)
    norm_segments = [_norm_no_numbers(source_text[s:e]) for s, e in spans]
    best: tuple[float, int, int, int] | None = None  # ratio, start, end, n_sentences
    for i in range(len(spans)):
        joined = ""
        for n in range(1, MAX_WINDOW_SENTENCES + 1):
            j = i + n - 1
            if j >= len(spans):
                break
            joined = f"{joined} {norm_segments[j]}".strip()
            if len(joined) < 0.5 * len(q):
                continue
            if len(joined) > 1.8 * len(q):
                break
            ratio = difflib.SequenceMatcher(None, q, joined, autojunk=False).ratio()
            if best is None or ratio > best[0]:
                best = (ratio, spans[i][0], spans[j][1], n)

    if best and best[0] >= QUOTE_REPAIR_MIN_RATIO:
        ratio, s, e, n = best
        return source_text[s:e], (
            f"Model quote was not verbatim; replaced with the exact source text "
            f"({n} sentence{'s' if n > 1 else ''}, similarity {ratio:.2f})."
        )
    return None, f"Quote not found in source (best similarity {best[0] if best else 0.0:.2f})."


def dump(model: Any) -> dict[str, Any]:
    """Pydantic model -> JSON-compatible dict for the checkpointed state."""
    return model.model_dump(mode="json")
