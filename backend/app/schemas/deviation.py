"""
Deviation schemas used by the Deviation Analysis and Validation nodes.

Two layers:
* `DeviationAssessmentLLM` - the ONLY shape the LLM may return for one clause.
  Strict field rules; severity/position are normalised deterministically from
  the status so the model cannot produce an inconsistent combination.
* `DeviationFinding` - the stored, citation-complete record (BRD 13: every
  deviation includes contract text AND playbook citation, or is explicitly
  "Insufficient Evidence").

Status ladder (decided against the approved playbook rule only):
    COMPLIANT            clause meets the Standard Position          severity NONE
    ACCEPTABLE_FALLBACK  clause meets the Acceptable Fallback        severity LOW
    DEVIATION            meets neither, but no escalation trigger    severity MEDIUM/HIGH
    ESCALATION           clause hits an Escalation Trigger           severity HIGH
    INSUFFICIENT_EVIDENCE no approved evidence was retrieved         severity NONE (not assessed)
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.rag.citation import INSUFFICIENT_EVIDENCE, Citation

DeviationStatusName = Literal["COMPLIANT", "ACCEPTABLE_FALLBACK", "DEVIATION", "ESCALATION", "INSUFFICIENT_EVIDENCE"]
SeverityName = Literal["NONE", "LOW", "MEDIUM", "HIGH"]
MatchedPosition = Literal["STANDARD", "FALLBACK", "ESCALATION_TRIGGER", "NONE"]

_FIXED_SEVERITY: dict[str, SeverityName] = {
    "COMPLIANT": "NONE",
    "ACCEPTABLE_FALLBACK": "LOW",
    "ESCALATION": "HIGH",
    "INSUFFICIENT_EVIDENCE": "NONE",
}
_FIXED_POSITION: dict[str, MatchedPosition] = {
    "COMPLIANT": "STANDARD",
    "ACCEPTABLE_FALLBACK": "FALLBACK",
    "DEVIATION": "NONE",
    "ESCALATION": "ESCALATION_TRIGGER",
    "INSUFFICIENT_EVIDENCE": "NONE",
}


class DeviationAssessmentLLM(BaseModel):
    """Structured output the LLM must return for one clause."""

    model_config = ConfigDict(extra="ignore")

    status: DeviationStatusName
    severity: SeverityName = "NONE"
    matched_position: MatchedPosition = "NONE"
    summary: str = Field(min_length=5, max_length=500)
    contract_quote: str = Field(min_length=12, max_length=1200,
                                description="Verbatim sentence(s) copied from the clause text")
    playbook_labels: list[str] = Field(default_factory=list, max_length=3,
                                       description="Evidence labels used, e.g. ['E1']")
    playbook_quote: str | None = Field(default=None, max_length=1200,
                                       description="Verbatim text copied from the cited evidence")
    rationale: str = Field(min_length=5, max_length=1200)
    normalized_fields: list[str] = Field(default_factory=list, description="Set by the validator, not the LLM")

    @field_validator("playbook_labels")
    @classmethod
    def _label_format(cls, v: list[str]) -> list[str]:
        cleaned = [s.strip().upper() for s in v if s and s.strip()]
        for label in cleaned:
            if label not in {"E1", "E2", "E3"}:
                raise ValueError(f"Invalid evidence label '{label}'. Use only E1, E2 or E3.")
        return list(dict.fromkeys(cleaned))

    @field_validator("playbook_quote")
    @classmethod
    def _empty_quote_is_none(cls, v: str | None) -> str | None:
        return v.strip() if v and v.strip() and v.strip().lower() not in {"null", "none", "n/a"} else None

    @model_validator(mode="after")
    def _rules(self) -> "DeviationAssessmentLLM":
        if self.status == "INSUFFICIENT_EVIDENCE":
            if self.playbook_labels or self.playbook_quote:
                raise ValueError("INSUFFICIENT_EVIDENCE must not cite playbook labels or quotes.")
            if INSUFFICIENT_EVIDENCE.lower() not in self.summary.lower():
                self.summary = f"{INSUFFICIENT_EVIDENCE}: {self.summary}"
        else:
            if not self.playbook_labels:
                raise ValueError(f"Status {self.status} requires at least one playbook label (E1-E3).")
            if not self.playbook_quote or len(self.playbook_quote) < 12:
                raise ValueError(f"Status {self.status} requires a verbatim playbook_quote (12+ chars).")

        # Deterministic normalisation (recorded, never silent).
        expected_sev = _FIXED_SEVERITY.get(self.status)
        if expected_sev and self.severity != expected_sev:
            self.normalized_fields.append(f"severity {self.severity}->{expected_sev}")
            self.severity = expected_sev
        if self.status == "DEVIATION" and self.severity not in ("MEDIUM", "HIGH"):
            self.normalized_fields.append(f"severity {self.severity}->MEDIUM")
            self.severity = "MEDIUM"
        expected_pos = _FIXED_POSITION[self.status]
        if self.matched_position != expected_pos:
            self.normalized_fields.append(f"matched_position {self.matched_position}->{expected_pos}")
            self.matched_position = expected_pos
        return self


class DeviationFinding(BaseModel):
    """Stored, citation-complete deviation for one clause."""

    model_config = ConfigDict(extra="forbid")

    clause_number: str
    clause_title: str = ""
    clause_type: str
    status: DeviationStatusName
    severity: SeverityName
    matched_position: MatchedPosition = "NONE"
    summary: str
    rationale: str = ""
    contract_quote: str = Field(min_length=1)
    playbook_quote: str | None = None
    contract_citation: Citation
    playbook_citations: list[Citation] = Field(default_factory=list)
    playbook_rule_id: str | None = None
    requires_counsel: bool = True
    source: Literal["LLM", "DETERMINISTIC"] = "LLM"
    verified: bool = False
    verification_notes: list[str] = Field(default_factory=list)
    llm_meta: dict[str, Any] = Field(default_factory=dict)
    db_id: str | None = None

    @model_validator(mode="after")
    def _citations_complete(self) -> "DeviationFinding":
        if self.contract_citation.source_type != "CONTRACT":
            raise ValueError("contract_citation must reference the CONTRACT.")
        if self.status == "INSUFFICIENT_EVIDENCE":
            if self.playbook_citations:
                raise ValueError("Insufficient Evidence findings must not carry playbook citations.")
        else:
            if not self.playbook_citations:
                raise ValueError(f"{self.status} finding requires at least one playbook citation (BRD 13).")
            if any(c.source_type != "PLAYBOOK" for c in self.playbook_citations):
                raise ValueError("playbook_citations must reference PLAYBOOK sources only.")
        # Every conclusion is routed to counsel (BRD 2, 5.1).
        self.requires_counsel = True
        return self

    @property
    def needs_attention(self) -> bool:
        return self.status in ("DEVIATION", "ESCALATION", "INSUFFICIENT_EVIDENCE")


def insufficient_evidence_finding(
    clause_number: str,
    clause_title: str,
    clause_type: str | None,
    clause_text: str,
    contract_citation: Citation,
    reason: str,
) -> DeviationFinding:
    """Deterministic finding for a clause with no approved evidence (no LLM call)."""
    quote = " ".join(clause_text.split())
    return DeviationFinding(
        clause_number=clause_number,
        clause_title=clause_title,
        clause_type=clause_type or "Other",
        status="INSUFFICIENT_EVIDENCE",
        severity="NONE",
        summary=f"{INSUFFICIENT_EVIDENCE}: {reason}",
        rationale="No approved playbook evidence was retrieved for this clause, so no comparison was made. "
                  "Counsel must assess this clause manually.",
        contract_quote=quote[:600] + ("..." if len(quote) > 600 else ""),
        contract_citation=contract_citation,
        playbook_citations=[],
        source="DETERMINISTIC",
        verified=True,
        verification_notes=["Created deterministically; no model output involved."],
    )


class DeviationSummary(BaseModel):
    total: int
    by_status: dict[str, int]
    high_severity: int
    insufficient_evidence: int

    @classmethod
    def from_findings(cls, findings: list[DeviationFinding]) -> "DeviationSummary":
        by_status: dict[str, int] = {}
        for f in findings:
            by_status[f.status] = by_status.get(f.status, 0) + 1
        return cls(
            total=len(findings),
            by_status=by_status,
            high_severity=sum(f.severity == "HIGH" for f in findings),
            insufficient_evidence=by_status.get("INSUFFICIENT_EVIDENCE", 0),
        )
