"""
Obligation schemas used by the Obligation Extraction and Validation nodes.

BRD 5.1: extract party, obligation, owner, due date, renewal and notice details;
label missing or uncertain information instead of inventing it.

Design choices that prevent hallucinated dates:
* The LLM may give `due_date` ONLY if an exact calendar date is written in the clause.
* Relative timing ("90 days before the end of the term") is returned as a
  structured `RelativeDue`; the date is COMPUTED deterministically in Python by
  `resolve_due_date()` and labelled as computed.
* Vague timing ("within a reasonable time", "promptly", "without undue delay")
  is automatically flagged `is_uncertain=True`, whatever the model says.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Literal

from dateutil.relativedelta import relativedelta
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.rag.citation import NOT_EVIDENCED, Citation

Recurrence = Literal["ONE_OFF", "MONTHLY", "QUARTERLY", "ANNUALLY", "ON_EVENT", "ONGOING", "NOT_EVIDENCED"]
DueAnchor = Literal["EFFECTIVE_DATE", "INITIAL_TERM_END", "EACH_MONTH_END", "EACH_QUARTER_END", "EVENT", "NONE"]

VAGUE_TIMING_TERMS: tuple[str, ...] = (
    "reasonable time", "reasonably practicable", "as soon as practicable", "as soon as possible",
    "promptly", "without undue delay", "in due course", "from time to time", "timely", "forthwith",
    "at the earliest", "when required", "as required",
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_missing(value: str | None) -> bool:
    return value is None or not value.strip() or value.strip().lower() in {
        "not evidenced", "n/a", "na", "none", "null", "unknown", "not stated", "not specified",
    }


class RelativeDue(BaseModel):
    """Timing expressed relative to an anchor, e.g. 90 DAYS BEFORE INITIAL_TERM_END."""

    model_config = ConfigDict(extra="ignore")

    anchor: DueAnchor = "NONE"
    amount: int = Field(default=0, ge=0, le=3650)
    unit: Literal["DAYS", "BUSINESS_DAYS", "MONTHS"] = "DAYS"
    direction: Literal["BEFORE", "AFTER"] = "AFTER"


class ObligationLLM(BaseModel):
    """One obligation as returned by the LLM."""

    model_config = ConfigDict(extra="ignore")

    clause_number: str = Field(min_length=1, max_length=20)
    description: str = Field(min_length=5, max_length=500)
    party: str = Field(min_length=1, max_length=200, description="Party that must perform")
    owner: str = Field(default=NOT_EVIDENCED, max_length=200, description="Named role/person responsible, if stated")
    contract_quote: str = Field(min_length=12, max_length=1200)
    due_date: str | None = Field(default=None, description="YYYY-MM-DD only if written in the clause")
    due_date_text: str | None = Field(default=None, max_length=200)
    relative_due: RelativeDue | None = None
    recurrence: Recurrence = "NOT_EVIDENCED"
    renewal_details: str | None = Field(default=None, max_length=500)
    notice_details: str | None = Field(default=None, max_length=500)
    is_uncertain: bool = False
    uncertainty_reason: str | None = Field(default=None, max_length=400)
    auto_flags: list[str] = Field(default_factory=list, description="Set by the validator, not the LLM")

    @field_validator("owner", mode="before")
    @classmethod
    def _owner_default(cls, v: Any) -> str:
        return NOT_EVIDENCED if _is_missing(v if isinstance(v, str) else None) else str(v).strip()

    @field_validator("renewal_details", "notice_details", "due_date_text", mode="before")
    @classmethod
    def _optional_text(cls, v: Any) -> str | None:
        return None if _is_missing(v if isinstance(v, str) else None) else str(v).strip()

    @model_validator(mode="after")
    def _uncertainty_rules(self) -> "ObligationLLM":
        reasons: list[str] = []

        if self.due_date is not None:
            raw = self.due_date.strip()
            if _is_missing(raw):
                self.due_date = None
            elif not _ISO_DATE_RE.match(raw):
                reasons.append(f"due_date '{raw}' is not an ISO date")
                self.due_date = None
            else:
                try:
                    date.fromisoformat(raw)
                except ValueError:
                    reasons.append(f"due_date '{raw}' is not a valid calendar date")
                    self.due_date = None

        timing = f"{self.due_date_text or ''} {self.contract_quote}".lower()
        vague = [t for t in VAGUE_TIMING_TERMS if t in timing]
        if vague:
            reasons.append(f"vague timing: '{vague[0]}'")

        if _is_missing(self.party):
            self.party = NOT_EVIDENCED
            reasons.append("obligated party not stated")

        if self.due_date is None and self.relative_due is None and self.due_date_text is None \
                and self.recurrence in ("NOT_EVIDENCED", "ONE_OFF"):
            reasons.append("no due date or timing stated")

        if reasons:
            self.auto_flags.extend(reasons)
            self.is_uncertain = True
        if self.is_uncertain and _is_missing(self.uncertainty_reason):
            self.uncertainty_reason = "; ".join(reasons) or "Flagged as uncertain by the model."
        elif reasons and self.uncertainty_reason and reasons[0] not in self.uncertainty_reason:
            self.uncertainty_reason = f"{self.uncertainty_reason}; {'; '.join(reasons)}"
        return self


class ObligationBatchLLM(BaseModel):
    """Full LLM output for the Obligation Extraction node."""

    model_config = ConfigDict(extra="ignore")

    obligations: list[ObligationLLM] = Field(default_factory=list, max_length=40)
    initial_term_months: int | None = Field(default=None, ge=1, le=240)
    initial_term_quote: str | None = Field(default=None, max_length=400)

    @model_validator(mode="after")
    def _term_needs_quote(self) -> "ObligationBatchLLM":
        if self.initial_term_months is not None and _is_missing(self.initial_term_quote):
            raise ValueError("initial_term_months requires initial_term_quote copied from the contract.")
        return self


# ----------------------------------------------------------------------
# Deterministic date resolution
# ----------------------------------------------------------------------
def _add_business_days(start: date, days: int, forward: bool) -> date:
    step = 1 if forward else -1
    current, remaining = start, days
    while remaining > 0:
        current += timedelta(days=step)
        if current.weekday() < 5:
            remaining -= 1
    return current


def resolve_due_date(
    relative: RelativeDue | None,
    effective_date: date | None,
    initial_term_months: int | None,
) -> tuple[date | None, str]:
    """
    Compute a concrete date from a RelativeDue. Returns (date or None, basis text).
    Never guesses: returns None with the reason when an input is missing.
    Initial term end = effective_date + N months - 1 day (term "starting on" the effective date).
    Business days skip weekends only (public holidays are not modelled).
    """
    if relative is None or relative.anchor == "NONE":
        return None, "no relative timing"
    if relative.anchor in ("EACH_MONTH_END", "EACH_QUARTER_END"):
        return None, f"recurring: {relative.amount} {relative.unit.lower()} {relative.direction.lower()} " \
                     f"{relative.anchor.lower().replace('_', ' ')}"
    if relative.anchor == "EVENT":
        return None, f"event-driven: {relative.amount} {relative.unit.lower()} {relative.direction.lower()} the event"
    if effective_date is None:
        return None, "effective date not evidenced"

    if relative.anchor == "EFFECTIVE_DATE":
        anchor, anchor_label = effective_date, f"effective date {effective_date.isoformat()}"
    else:  # INITIAL_TERM_END
        if not initial_term_months:
            return None, "initial term length not evidenced"
        anchor = effective_date + relativedelta(months=initial_term_months) - timedelta(days=1)
        anchor_label = f"initial term end {anchor.isoformat()} ({initial_term_months} months)"

    forward = relative.direction == "AFTER"
    if relative.unit == "BUSINESS_DAYS":
        result = _add_business_days(anchor, relative.amount, forward)
    elif relative.unit == "MONTHS":
        result = anchor + relativedelta(months=relative.amount if forward else -relative.amount)
    else:
        result = anchor + timedelta(days=relative.amount if forward else -relative.amount)

    basis = f"{relative.amount} {relative.unit.lower().replace('_', ' ')} {relative.direction.lower()} {anchor_label}"
    return result, basis


class ObligationRecord(BaseModel):
    """Stored, citation-complete obligation."""

    model_config = ConfigDict(extra="forbid")

    clause_number: str
    clause_title: str = ""
    description: str
    party: str
    owner: str = NOT_EVIDENCED
    due_date: date | None = None
    due_date_text: str | None = None
    due_date_source: Literal["STATED", "COMPUTED", "NONE"] = "NONE"
    due_date_basis: str | None = None
    recurrence: Recurrence = "NOT_EVIDENCED"
    renewal_details: str | None = None
    notice_details: str | None = None
    is_uncertain: bool = False
    uncertainty_reason: str | None = None
    contract_quote: str = Field(min_length=1)
    contract_citation: Citation
    playbook_citations: list[Citation] = Field(default_factory=list)
    playbook_evidence_status: Literal["EVIDENCED", "NOT_EVIDENCED"] = "NOT_EVIDENCED"
    verified: bool = False
    verification_notes: list[str] = Field(default_factory=list)
    db_id: str | None = None

    @model_validator(mode="after")
    def _rules(self) -> "ObligationRecord":
        if self.contract_citation.source_type != "CONTRACT":
            raise ValueError("contract_citation must reference the CONTRACT.")
        if self.playbook_evidence_status == "EVIDENCED" and not self.playbook_citations:
            raise ValueError("EVIDENCED obligations need at least one playbook citation.")
        if self.playbook_evidence_status == "NOT_EVIDENCED" and self.playbook_citations:
            raise ValueError("NOT_EVIDENCED obligations must not carry playbook citations.")
        if self.due_date_source == "COMPUTED":
            note = "Due date computed from the contract wording; counsel to confirm the day-count convention."
            if note not in self.verification_notes:
                self.verification_notes.append(note)
        if self.is_uncertain and not self.uncertainty_reason:
            raise ValueError("Uncertain obligations need an uncertainty_reason.")
        return self


class ObligationSummary(BaseModel):
    total: int
    uncertain: int
    with_due_date: int
    computed_dates: int
    by_party: dict[str, int]

    @classmethod
    def from_records(cls, records: list[ObligationRecord]) -> "ObligationSummary":
        by_party: dict[str, int] = {}
        for r in records:
            by_party[r.party] = by_party.get(r.party, 0) + 1
        return cls(
            total=len(records),
            uncertain=sum(r.is_uncertain for r in records),
            with_due_date=sum(r.due_date is not None for r in records),
            computed_dates=sum(r.due_date_source == "COMPUTED" for r in records),
            by_party=by_party,
        )
