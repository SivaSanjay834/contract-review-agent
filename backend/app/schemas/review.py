"""
Validation and Counsel Review schemas.

* `ValidationCheck` / `ValidationSummary` - deterministic schema, safety and
  policy checks produced by the Validation node (BRD 5.2).
* `ReviewPacket` - everything counsel sees when the graph pauses at the
  Counsel Review interrupt.
* `CounselDecisionRequest` - what counsel submits to resume the graph
  (approve / reject + rationale). The Reporting node runs only after APPROVED.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.deviation import DeviationFinding, DeviationSummary
from app.schemas.evidence import RetrievalSummary
from app.schemas.obligation import ObligationRecord, ObligationSummary

CheckTypeName = Literal["SCHEMA", "SAFETY", "POLICY"]
SeverityName = Literal["NONE", "LOW", "MEDIUM", "HIGH"]
DecisionName = Literal["APPROVED", "REJECTED"]


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------
class ValidationCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_name: str
    check_name: str
    check_type: CheckTypeName
    passed: bool
    severity: SeverityName = "NONE"
    message: str = ""
    item_ref: str | None = Field(default=None, description="e.g. 'deviation:8' or 'obligation:3'")
    details: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _failed_needs_severity(self) -> "ValidationCheck":
        if not self.passed and self.severity == "NONE":
            self.severity = "MEDIUM"
        if self.passed:
            self.severity = "NONE"
        return self


class ValidationSummary(BaseModel):
    total_checks: int
    passed: int
    failed: int
    blocking_failures: int = Field(description="HIGH-severity failures - route to manual review")
    status: Literal["PASSED", "PASSED_WITH_WARNINGS", "FAILED"]
    checks: list[ValidationCheck]

    @classmethod
    def from_checks(cls, checks: list[ValidationCheck]) -> "ValidationSummary":
        failed = [c for c in checks if not c.passed]
        blocking = [c for c in failed if c.severity == "HIGH"]
        status = "FAILED" if blocking else ("PASSED_WITH_WARNINGS" if failed else "PASSED")
        return cls(
            total_checks=len(checks),
            passed=len(checks) - len(failed),
            failed=len(failed),
            blocking_failures=len(blocking),
            status=status,
            checks=checks,
        )


class InjectionSummary(BaseModel):
    flagged: bool
    risk_level: Literal["NONE", "LOW", "MEDIUM", "HIGH"]
    finding_count: int
    pages: list[int] = Field(default_factory=list)
    clauses: list[str] = Field(default_factory=list)
    patterns: list[str] = Field(default_factory=list)
    handling: str = ("Flagged text was removed from every LLM prompt; the original text is preserved "
                     "for citations. Counsel should review the flagged passage.")


# ----------------------------------------------------------------------
# Counsel Review interrupt
# ----------------------------------------------------------------------
class ReviewPacket(BaseModel):
    """Payload shown to counsel at the human-review interrupt."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    matter_id: str
    contract_ref: str
    contract_title: str
    parties: list[dict[str, Any]] = Field(default_factory=list)
    effective_date: str | None = None
    deviations: list[DeviationFinding]
    obligations: list[ObligationRecord]
    deviation_summary: DeviationSummary
    obligation_summary: ObligationSummary
    retrieval_summary: RetrievalSummary
    validation: ValidationSummary
    injection: InjectionSummary
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    prepared_at: str = Field(default_factory=utcnow_iso)
    instructions: str = (
        "These are DRAFT findings generated from approved playbook evidence. They are not legal advice. "
        "Approve only if you agree with every finding; otherwise reject with your reasons. "
        "Items marked 'Insufficient Evidence' or 'uncertain' need your manual assessment."
    )


class CounselDecisionRequest(BaseModel):
    """Submitted by authorised counsel to resume the paused workflow."""

    model_config = ConfigDict(extra="forbid")

    reviewer_username: str = Field(min_length=3, max_length=64)
    decision: DecisionName
    rationale: str = Field(min_length=20, max_length=4000,
                           description="Why the findings are approved or rejected (min 20 chars)")
    item_notes: dict[str, str] = Field(
        default_factory=dict,
        description="Optional notes keyed by item ref, e.g. {'deviation:8': 'Negotiate 12-month cap'}",
    )
    acknowledged_injection_warning: bool = Field(
        default=False, description="Must be true to APPROVE a contract with HIGH injection risk"
    )

    @field_validator("rationale")
    @classmethod
    def _meaningful(cls, v: str) -> str:
        text = " ".join(v.split())
        if len(set(text.lower().replace(" ", ""))) < 6 or len(re.findall(r"[A-Za-z]{3,}", text)) < 4:
            raise ValueError("Rationale must be a meaningful explanation (at least four words).")
        return text

    @field_validator("item_notes")
    @classmethod
    def _note_keys(cls, v: dict[str, str]) -> dict[str, str]:
        for key in v:
            if not re.match(r"^(deviation|obligation):[A-Za-z0-9.\- ]{1,30}$", key):
                raise ValueError(f"Invalid item note key '{key}'. Use 'deviation:<clause>' or 'obligation:<n>'.")
        return {k: " ".join(t.split())[:1000] for k, t in v.items() if t and t.strip()}


class CounselDecisionRecord(BaseModel):
    run_id: str
    matter_id: str
    reviewer_id: str
    reviewer_username: str
    reviewer_name: str
    decision: DecisionName
    rationale: str
    item_notes: dict[str, str] = Field(default_factory=dict)
    decided_at: str = Field(default_factory=utcnow_iso)
