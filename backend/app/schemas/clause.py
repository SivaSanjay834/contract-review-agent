"""
Clause schemas used by the Clause Segmentation node.

* `SegmentedClause` - one numbered clause with its EXACT source text and location.
* Clause types are a fixed taxonomy. The first seven match PB-CSA-001 rules and
  are "reviewable" (they have a playbook benchmark); the rest are recognised so
  they can be reported as "Insufficient Evidence" or used for obligations.
* Classification is deterministic first (title keywords) and only falls back to
  the LLM (`ClauseClassificationBatch`) for titles no keyword matches.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.rag.chunker import normalize_clause_key

# Clause types that have an approved playbook rule (PB-CSA-001 v1.2).
REVIEWABLE_CLAUSE_TYPES: tuple[str, ...] = (
    "Limitation of Liability",
    "Indemnification",
    "Termination",
    "Renewal",
    "Payment Terms",
    "Confidentiality",
    "Governing Law and Dispute Resolution",
)
# Recognised but with no playbook rule -> deviation analysis returns Insufficient Evidence.
OTHER_CLAUSE_TYPES: tuple[str, ...] = (
    "Data Protection",
    "Insurance",
    "Services and Service Levels",
    "Definitions",
    "Notices",
    "Schedule",
    "Signatures",
    "Parties and Recitals",
    "Other",
)
ALL_CLAUSE_TYPES: tuple[str, ...] = REVIEWABLE_CLAUSE_TYPES + OTHER_CLAUSE_TYPES

ClauseTypeName = Literal[
    "Limitation of Liability", "Indemnification", "Termination", "Renewal", "Payment Terms",
    "Confidentiality", "Governing Law and Dispute Resolution", "Data Protection", "Insurance",
    "Services and Service Levels", "Definitions", "Notices", "Schedule", "Signatures",
    "Parties and Recitals", "Other",
]

# Deterministic title keywords (checked in order; first match wins).
CLAUSE_TYPE_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("Limitation of Liability", ("limitation of liability", "liability cap", "limitation on liability")),
    ("Indemnification", ("indemnif", "indemnity", "hold harmless")),
    ("Renewal", ("renewal", "term and renewal", "auto-renew", "automatic renewal")),
    ("Termination", ("termination", "terminate", "exit")),
    ("Payment Terms", ("payment", "fees and payment", "invoic", "charges")),
    ("Confidentiality", ("confidential", "non-disclosure")),
    ("Governing Law and Dispute Resolution", ("governing law", "dispute", "arbitration", "jurisdiction")),
    ("Data Protection", ("data protection", "privacy", "personal data")),
    ("Insurance", ("insurance",)),
    ("Services and Service Levels", ("service level", "services", "sla", "scope of work")),
    ("Definitions", ("definition", "interpretation")),
    ("Notices", ("notice",)),
    ("Schedule", ("schedule", "annex", "appendix", "exhibit")),
    ("Signatures", ("signature", "execution", "signed")),
]


def classify_by_title(title: str) -> tuple[str | None, float]:
    """Deterministic classification from a clause heading. Returns (type, confidence)."""
    t = (title or "").strip().lower()
    if not t:
        return None, 0.0
    for clause_type, keywords in CLAUSE_TYPE_KEYWORDS:
        if any(k in t for k in keywords):
            return clause_type, 0.95
    return None, 0.0


class SegmentedClause(BaseModel):
    """One clause exactly as it appears in the contract."""

    model_config = ConfigDict(extra="forbid")

    clause_number: str = Field(min_length=1, max_length=20, description="e.g. '8', 'Schedule A'")
    title: str = Field(default="", max_length=250)
    text: str = Field(min_length=1, description="Exact source text of the clause body")
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    clause_type: str | None = None
    clause_key: str | None = None
    classification_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    classification_method: Literal["TITLE_RULE", "LLM", "UNCLASSIFIED"] = "UNCLASSIFIED"
    injection_flagged: bool = False
    injection_risk: Literal["NONE", "LOW", "MEDIUM", "HIGH"] = "NONE"
    db_id: str | None = Field(default=None, description="Clause row id once persisted")

    @field_validator("clause_type")
    @classmethod
    def _known_type(cls, v: str | None) -> str | None:
        if v is not None and v not in ALL_CLAUSE_TYPES:
            raise ValueError(f"Unknown clause type '{v}'.")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> "SegmentedClause":
        if self.char_end < self.char_start:
            raise ValueError("char_end must be >= char_start.")
        if self.page_start and self.page_end and self.page_end < self.page_start:
            raise ValueError("page_end must be >= page_start.")
        self.clause_key = normalize_clause_key(self.clause_type) if self.clause_type else None
        return self

    @property
    def is_reviewable(self) -> bool:
        return self.clause_type in REVIEWABLE_CLAUSE_TYPES

    @property
    def label(self) -> str:
        return f"Clause {self.clause_number}" + (f" ({self.title})" if self.title else "")


# ----------------------------------------------------------------------
# LLM fallback classification
# ----------------------------------------------------------------------
class ClauseClassification(BaseModel):
    model_config = ConfigDict(extra="ignore")

    clause_number: str
    clause_type: ClauseTypeName
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=300)


class ClauseClassificationBatch(BaseModel):
    model_config = ConfigDict(extra="ignore")

    classifications: list[ClauseClassification]

    @field_validator("classifications")
    @classmethod
    def _unique_numbers(cls, v: list[ClauseClassification]) -> list[ClauseClassification]:
        numbers = [c.clause_number for c in v]
        if len(numbers) != len(set(numbers)):
            raise ValueError("Each clause_number must appear once.")
        return v


class SegmentationResult(BaseModel):
    contract_ref: str
    clause_count: int
    clauses: list[SegmentedClause]
    reviewable_count: int
    unclassified: list[str] = Field(default_factory=list, description="clause numbers with no type")
    warnings: list[str] = Field(default_factory=list)


_NUMBER_RE = re.compile(r"^\d+(\.\d+)*$")


def sort_key(clause_number: str) -> tuple:
    """Natural sort: 2 < 10, 'Schedule A' after numbered clauses."""
    if _NUMBER_RE.match(clause_number):
        return (0, tuple(int(p) for p in clause_number.split(".")), "")
    return (1, (), clause_number)
