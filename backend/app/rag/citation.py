"""
Citation builder and verifier.

* Builds a structured citation for every retrieved playbook chunk and every
  contract clause, so each deviation / obligation can show BOTH sources (BRD 13).
* Formats an evidence block for LLM prompts, with labels [E1] [E2] [E3] and
  clear delimiters marking the text as reference data, not instructions.
* Verifies that any quote the model claims came from a source really appears
  in that source (zero-hallucination check used later by the Validation node).
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

INSUFFICIENT_EVIDENCE = "Insufficient Evidence"
NOT_EVIDENCED = "Not Evidenced"


class Citation(BaseModel):
    label: str = Field(description="Short label used in prompts and reports, e.g. E1 or C8.1")
    source_type: Literal["PLAYBOOK", "CONTRACT"]
    source_id: str = Field(description="playbook_id or contract_id")
    version: str = ""
    section: str = ""
    rule_id: str = ""
    chunk_id: str = ""
    source_file: str = ""
    page: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    similarity: float | None = None
    excerpt: str = ""
    display: str = ""


# ----------------------------------------------------------------------
# Builders
# ----------------------------------------------------------------------
def _excerpt(text: str, limit: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3].rstrip() + "..."


def playbook_citation(label: str, chunk_id: str, text: str, metadata: dict[str, Any],
                      similarity: float | None = None) -> Citation:
    pid = str(metadata.get("playbook_id", "UNKNOWN"))
    version = str(metadata.get("version", ""))
    rule_id = str(metadata.get("rule_id", ""))
    section = str(metadata.get("section_heading", ""))
    idx = int(metadata.get("chunk_index", 0)) + 1
    total = int(metadata.get("chunks_in_section", 1))

    parts = [f"{pid} v{version}"]
    if rule_id:
        parts.append(f"Rule {rule_id}")
    if section:
        parts.append(section)
    if total > 1:
        parts.append(f"part {idx}/{total}")

    return Citation(
        label=label,
        source_type="PLAYBOOK",
        source_id=pid,
        version=version,
        section=section,
        rule_id=rule_id,
        chunk_id=chunk_id,
        source_file=str(metadata.get("source_file", "")),
        char_start=_as_int(metadata.get("char_start")),
        char_end=_as_int(metadata.get("char_end")),
        similarity=similarity,
        excerpt=_excerpt(text),
        display="[" + " · ".join(parts) + "]",
    )


def contract_citation(contract_id: str, clause_number: str, clause_title: str, text: str,
                      page: int | None = None, source_file: str = "") -> Citation:
    parts = [contract_id, f"Clause {clause_number}"]
    if clause_title:
        parts.append(clause_title)
    if page is not None:
        parts.append(f"p.{page}")
    return Citation(
        label=f"C{clause_number}",
        source_type="CONTRACT",
        source_id=contract_id,
        section=clause_title,
        source_file=source_file,
        page=page,
        excerpt=_excerpt(text),
        display="[" + " · ".join(parts) + "]",
    )


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------
# Prompt formatting
# ----------------------------------------------------------------------
def format_evidence_block(evidence: list[dict[str, Any]]) -> str:
    """
    Render retrieved evidence for an LLM prompt. Each item needs 'citation'
    (Citation or dict) and 'text'. If the list is empty the block says
    Insufficient Evidence explicitly so the model cannot invent a benchmark.
    """
    if not evidence:
        return (
            "<approved_evidence>\n"
            f"NO APPROVED PLAYBOOK EVIDENCE WAS RETRIEVED. Answer exactly '{INSUFFICIENT_EVIDENCE}'.\n"
            "</approved_evidence>"
        )
    lines = ["<approved_evidence>"]
    for item in evidence:
        cit = item["citation"]
        cit = cit if isinstance(cit, Citation) else Citation(**cit)
        lines.append(f'<evidence label="{cit.label}" source="{cit.display}">')
        lines.append(item["text"])
        lines.append("</evidence>")
    lines.append("</approved_evidence>")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Verification (anti-hallucination)
# ----------------------------------------------------------------------
def _normalise(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def quote_in_source(quote: str, source_text: str, min_chars: int = 12) -> bool:
    """
    True if `quote` appears verbatim (whitespace/quote-style insensitive) in
    `source_text`. Quotes shorter than `min_chars` are rejected as too weak to
    count as evidence. A trailing '...' from excerpts is ignored.
    """
    if not quote or not source_text:
        return False
    q = _normalise(quote).rstrip(".").removesuffix("...").strip()
    if len(q) < min_chars:
        return False
    return q in _normalise(source_text)


def labels_are_known(cited_labels: list[str], available: list[Citation]) -> list[str]:
    """Return any cited labels that do NOT exist in the retrieved evidence."""
    known = {c.label for c in available}
    return [label for label in cited_labels if label not in known]
