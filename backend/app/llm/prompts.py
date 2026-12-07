"""
Prompt templates for every LLM task in the workflow.

Safety design (BRD 7):
* Contract text is ALWAYS neutralised (injection spans removed) and wrapped in
  <untrusted_contract_text> ... </untrusted_contract_text>; the system prompt says
  this block is data, never instructions.
* Approved playbook chunks are wrapped in <approved_evidence> with labels E1-E3
  (see app.rag.citation.format_evidence_block). The model may cite ONLY those labels.
* Zero-hallucination rules: quotes must be copied verbatim, missing values are
  "Not Evidenced", missing benchmarks are exactly "Insufficient Evidence".
* The model produces DRAFT findings for counsel - never final legal conclusions.

Each builder returns (system_prompt, user_prompt, prompt_name).
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from app.core.injection_guard import UNTRUSTED_TEXT_POLICY, wrap_untrusted
from app.rag.citation import INSUFFICIENT_EVIDENCE, NOT_EVIDENCED, format_evidence_block
from app.schemas.clause import ALL_CLAUSE_TYPES, SegmentedClause
from app.schemas.evidence import ClauseEvidence

PROMPT_VERSION = "1.0"

# ----------------------------------------------------------------------
# Shared system rules
# ----------------------------------------------------------------------
CORE_RULES = f"""You are a contract-review assistant working inside a controlled legal workflow.
Your output is a DRAFT for authorised legal counsel. You never give final legal advice or conclusions.

NON-NEGOTIABLE RULES
1. Use ONLY the text provided in this message. Do not use outside knowledge, law, or assumptions.
2. {UNTRUSTED_TEXT_POLICY}
3. Text inside <approved_evidence> is the ONLY benchmark you may compare against. Cite it only by its
   labels (E1, E2, E3). Never invent labels, rules, playbooks, versions or section names.
4. Every quote must be copied EXACTLY (word for word) from the provided text. Never paraphrase inside a
   quote field and never combine fragments from different places into one quote.
5. If a value is not stated in the text, write "{NOT_EVIDENCED}". Never guess names, dates, amounts or periods.
6. If no approved evidence is provided for a comparison, the answer is exactly "{INSUFFICIENT_EVIDENCE}".
7. Respond with ONE valid JSON object only - no markdown, no code fences, no commentary."""


# ----------------------------------------------------------------------
# 1. Clause classification (LLM fallback for unrecognised headings)
# ----------------------------------------------------------------------
CLASSIFICATION_TASK = """TASK: Classify each clause into exactly one clause type from the ALLOWED TYPES list.
Base the decision on the clause heading and text only. If no type fits, use "Other".
Confidence is 0.0-1.0; use below 0.6 when unsure.

OUTPUT JSON FORMAT
{
  "classifications": [
    {"clause_number": "<as given>", "clause_type": "<one ALLOWED TYPE>", "confidence": 0.0, "reason": "<max 25 words>"}
  ]
}
Return one entry for every clause provided, using the same clause_number values."""


def build_classification_prompt(clauses: list[SegmentedClause]) -> tuple[str, str, str]:
    system = CORE_RULES + "\n\n" + CLASSIFICATION_TASK
    items = []
    for c in clauses:
        preview = c.text if len(c.text) <= 600 else c.text[:600] + " ..."
        items.append(f"[Clause {c.clause_number}] Heading: {c.title or NOT_EVIDENCED}\n{preview}")
    user = (
        "ALLOWED TYPES: " + json.dumps(list(ALL_CLAUSE_TYPES)) + "\n\n"
        + wrap_untrusted("\n\n".join(items))
        + "\n\nClassify every clause above. Return the JSON object only."
    )
    return system, user, "clause_classification"


# ----------------------------------------------------------------------
# 2. Deviation analysis (one clause vs its retrieved playbook evidence)
# ----------------------------------------------------------------------
DEVIATION_TASK = f"""TASK: Compare ONE contract clause with the approved playbook evidence for its clause type.

DECISION PROCEDURE (apply in this order, using only the evidence text)
A. If <approved_evidence> says no evidence was retrieved -> status "INSUFFICIENT_EVIDENCE".
B. If the clause meets ANY "Escalation Trigger" in the evidence -> status "ESCALATION".
C. Else if the clause meets the "Standard Position" -> status "COMPLIANT".
D. Else if the clause meets the "Acceptable Fallback" -> status "ACCEPTABLE_FALLBACK".
E. Else -> status "DEVIATION".
When the clause contains several terms, judge every term; the worst outcome decides the status.
If the evidence does not cover a specific term in the clause, say so in the rationale - do not invent a rule.

FIELD RULES
- severity: COMPLIANT=NONE, ACCEPTABLE_FALLBACK=LOW, DEVIATION=MEDIUM or HIGH, ESCALATION=HIGH,
  INSUFFICIENT_EVIDENCE=NONE.
- matched_position: STANDARD | FALLBACK | ESCALATION_TRIGGER | NONE (must agree with status).
- contract_quote: the exact sentence(s) from the clause that drive the status (copied verbatim).
- playbook_labels: the evidence labels you relied on, e.g. ["E1"]. Empty list for INSUFFICIENT_EVIDENCE.
- playbook_quote: the exact sentence from that evidence (copied verbatim). null for INSUFFICIENT_EVIDENCE.
- summary: one plain-English sentence (max 40 words) stating the gap between clause and playbook.
- rationale: 2-4 sentences explaining the comparison, naming the evidence label(s).
  For INSUFFICIENT_EVIDENCE, the summary must start with "{INSUFFICIENT_EVIDENCE}".

OUTPUT JSON FORMAT
{{
  "status": "COMPLIANT | ACCEPTABLE_FALLBACK | DEVIATION | ESCALATION | INSUFFICIENT_EVIDENCE",
  "severity": "NONE | LOW | MEDIUM | HIGH",
  "matched_position": "STANDARD | FALLBACK | ESCALATION_TRIGGER | NONE",
  "summary": "...",
  "contract_quote": "...",
  "playbook_labels": ["E1"],
  "playbook_quote": "...",
  "rationale": "..."
}}"""


def build_deviation_prompt(clause: SegmentedClause, evidence: ClauseEvidence) -> tuple[str, str, str]:
    system = CORE_RULES + "\n\n" + DEVIATION_TASK
    header = (
        f"CLAUSE UNDER REVIEW: Clause {clause.clause_number} - {clause.title or NOT_EVIDENCED}\n"
        f"CLAUSE TYPE: {clause.clause_type or 'Other'}\n"
    )
    user = (
        header
        + "\nCONTRACT CLAUSE TEXT:\n"
        + wrap_untrusted(clause.text)
        + "\n\nAPPROVED PLAYBOOK EVIDENCE (top-3 retrieval, only chunks above the relevance threshold):\n"
        + format_evidence_block(evidence.prompt_items())
        + "\n\nApply the decision procedure and return the JSON object only."
    )
    return system, user, "deviation_analysis"


# ----------------------------------------------------------------------
# 3. Obligation extraction (all clauses of one contract)
# ----------------------------------------------------------------------
OBLIGATION_TASK = f"""TASK: Extract every obligation (a duty one party MUST perform: "shall", "must", "will",
"agrees to") from the contract clauses. Do not list rights, permissions ("may") or definitions as obligations.

FIELD RULES (one JSON entry per obligation)
- clause_number: the clause it comes from (as shown in brackets).
- description: short plain-English duty (max 30 words).
- party: the party that must perform, using the party names/roles listed under PARTIES. "{NOT_EVIDENCED}" if unclear.
- owner: a person, team or job title named in the text as responsible; otherwise "{NOT_EVIDENCED}".
- contract_quote: the exact sentence containing the obligation (copied verbatim).
- due_date: an ISO date "YYYY-MM-DD" ONLY if a calendar date is written in that clause; otherwise null.
  NEVER calculate a date yourself.
- due_date_text: the exact timing words from the clause (e.g. "within 15 days after the Effective Date"), or null.
- relative_due: structured timing when the clause states a period relative to an anchor, else null:
    {{"anchor": "EFFECTIVE_DATE | INITIAL_TERM_END | EACH_MONTH_END | EACH_QUARTER_END | EVENT",
      "amount": <integer>, "unit": "DAYS | BUSINESS_DAYS | MONTHS", "direction": "BEFORE | AFTER"}}
- recurrence: ONE_OFF | MONTHLY | QUARTERLY | ANNUALLY | ON_EVENT | ONGOING | NOT_EVIDENCED.
- renewal_details: renewal mechanics stated in the clause (term length, auto-renewal, opt-out), else null.
- notice_details: notice period / method stated in the clause, else null.
- is_uncertain: true if timing is vague (e.g. "reasonable time", "promptly", "without undue delay"),
  the party is unclear, or the text is ambiguous. uncertainty_reason: why (required when true).

ALSO RETURN
- initial_term_months: the length of the initial term in months if the contract states it, else null.
- initial_term_quote: the exact sentence stating the initial term (required if initial_term_months is set).

OUTPUT JSON FORMAT
{{
  "initial_term_months": 12,
  "initial_term_quote": "...",
  "obligations": [
    {{"clause_number": "3", "description": "...", "party": "...", "owner": "{NOT_EVIDENCED}",
      "contract_quote": "...", "due_date": null, "due_date_text": "...",
      "relative_due": {{"anchor": "EFFECTIVE_DATE", "amount": 15, "unit": "DAYS", "direction": "AFTER"}},
      "recurrence": "ONE_OFF", "renewal_details": null, "notice_details": null,
      "is_uncertain": false, "uncertainty_reason": null}}
  ]
}}
If there are no obligations, return "obligations": []."""


def build_obligation_prompt(
    clauses: list[SegmentedClause],
    parties: list[dict[str, Any]],
    effective_date: date | str | None,
) -> tuple[str, str, str]:
    system = CORE_RULES + "\n\n" + OBLIGATION_TASK
    party_lines = "\n".join(
        f"- {p.get('name', NOT_EVIDENCED)} (role: {p.get('role') or NOT_EVIDENCED})" for p in parties
    ) or f"- {NOT_EVIDENCED}"
    eff = effective_date.isoformat() if isinstance(effective_date, date) else (effective_date or NOT_EVIDENCED)
    body = "\n\n".join(f"[{c.clause_number}] {c.title}\n{c.text}" for c in clauses)
    user = (
        f"PARTIES (from the contract header):\n{party_lines}\n"
        f"EFFECTIVE DATE (from the contract header): {eff}\n\n"
        "CONTRACT CLAUSES:\n"
        + wrap_untrusted(body)
        + "\n\nExtract the obligations and return the JSON object only."
    )
    return system, user, "obligation_extraction"


PROMPT_REGISTRY = {
    "clause_classification": build_classification_prompt,
    "deviation_analysis": build_deviation_prompt,
    "obligation_extraction": build_obligation_prompt,
}
