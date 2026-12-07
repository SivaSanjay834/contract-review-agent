"""
ORM models for every BRD section 9 data entity, plus one access-control table.

BRD entities (13 rows in the BRD table):
    User, Matter, Contract, Clause, PlaybookRule, RetrievedEvidence, Deviation,
    Obligation, CounselDecision, KnowledgeDocument, WorkflowRun,
    ValidationResult, AuditLog
Supporting table:
    MatterAccess - which user may open which matter (least privilege, matter isolation).

Isolation rule: every matter-owned row carries `matter_id`, so every query can
be scoped with `WHERE matter_id = :matter` (see app/core/security.py).
"""

from __future__ import annotations

import enum
import uuid
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid.uuid4())


def _enum(enum_cls: type[enum.Enum], length: int = 32) -> Enum:
    """Store enums as plain VARCHAR values (portable across SQLite/Postgres)."""
    return Enum(
        enum_cls,
        native_enum=False,
        length=length,
        values_callable=lambda e: [m.value for m in e],
        validate_strings=True,
    )


# ----------------------------------------------------------------------
# Enumerations
# ----------------------------------------------------------------------
class UserRole(str, enum.Enum):
    REVIEWER = "REVIEWER"            # business user / reviewer
    COUNSEL = "COUNSEL"              # authorised legal counsel (only role that can approve)
    DOMAIN_EXPERT = "DOMAIN_EXPERT"  # approves playbooks
    ADMIN = "ADMIN"
    COMPLIANCE = "COMPLIANCE"


class MatterStatus(str, enum.Enum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"


class ParseStatus(str, enum.Enum):
    PARSED = "PARSED"
    FAILED = "FAILED"
    MANUAL_REVIEW = "MANUAL_REVIEW"


class WorkflowStatus(str, enum.Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    AWAITING_REVIEW = "AWAITING_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    COMPLETED = "COMPLETED"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    FAILED = "FAILED"


class DeviationStatus(str, enum.Enum):
    COMPLIANT = "COMPLIANT"
    ACCEPTABLE_FALLBACK = "ACCEPTABLE_FALLBACK"
    DEVIATION = "DEVIATION"
    ESCALATION = "ESCALATION"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class Severity(str, enum.Enum):
    NONE = "NONE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class RetrievalStatus(str, enum.Enum):
    EVIDENCED = "EVIDENCED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    ERROR = "ERROR"


class DecisionType(str, enum.Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class CheckType(str, enum.Enum):
    SCHEMA = "SCHEMA"
    SAFETY = "SAFETY"
    POLICY = "POLICY"


# ----------------------------------------------------------------------
# 1. User
# ----------------------------------------------------------------------
class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str | None] = mapped_column(String(160), unique=True)
    role: Mapped[UserRole] = mapped_column(_enum(UserRole), nullable=False, default=UserRole.REVIEWER)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    matter_access: Mapped[list["MatterAccess"]] = relationship(back_populates="user", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<User {self.username} ({self.role.value})>"


# ----------------------------------------------------------------------
# 2. Matter  (+ MatterAccess for isolation)
# ----------------------------------------------------------------------
class Matter(Base):
    __tablename__ = "matters"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)  # e.g. MTR-001
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    client_name: Mapped[str | None] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    status: Mapped[MatterStatus] = mapped_column(_enum(MatterStatus), nullable=False, default=MatterStatus.OPEN)
    created_by: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    contracts: Mapped[list["Contract"]] = relationship(back_populates="matter", cascade="all, delete-orphan")
    access: Mapped[list["MatterAccess"]] = relationship(back_populates="matter", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<Matter {self.id}>"


class MatterAccess(Base):
    __tablename__ = "matter_access"
    __table_args__ = (UniqueConstraint("user_id", "matter_id", name="uq_matter_access_user_matter"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    matter_id: Mapped[str] = mapped_column(ForeignKey("matters.id", ondelete="CASCADE"), nullable=False)
    granted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    user: Mapped[User] = relationship(back_populates="matter_access")
    matter: Mapped[Matter] = relationship(back_populates="access")


# ----------------------------------------------------------------------
# 3. Contract
# ----------------------------------------------------------------------
class Contract(Base):
    __tablename__ = "contracts"
    __table_args__ = (
        UniqueConstraint("matter_id", "file_sha256", name="uq_contract_matter_file"),
        Index("ix_contracts_matter", "matter_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    contract_ref: Mapped[str] = mapped_column(String(60), nullable=False)  # e.g. CTR-001
    matter_id: Mapped[str] = mapped_column(ForeignKey("matters.id", ondelete="CASCADE"), nullable=False)
    title: Mapped[str] = mapped_column(String(250), nullable=False)
    source_file: Mapped[str] = mapped_column(String(300), nullable=False)
    file_type: Mapped[str] = mapped_column(String(10), nullable=False)  # pdf / csv / json
    file_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    page_count: Mapped[int | None] = mapped_column(Integer)
    parties: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    effective_date: Mapped[date | None] = mapped_column(Date)
    effective_date_text: Mapped[str | None] = mapped_column(String(100))
    raw_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    parse_status: Mapped[ParseStatus] = mapped_column(_enum(ParseStatus), nullable=False, default=ParseStatus.PARSED)
    parse_warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    injection_flagged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    injection_risk: Mapped[str] = mapped_column(String(10), nullable=False, default="NONE")
    injection_findings: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    uploaded_by: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    matter: Mapped[Matter] = relationship(back_populates="contracts")
    clauses: Mapped[list["Clause"]] = relationship(back_populates="contract", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<Contract {self.contract_ref} matter={self.matter_id}>"


# ----------------------------------------------------------------------
# 4. Clause
# ----------------------------------------------------------------------
class Clause(Base):
    __tablename__ = "clauses"
    __table_args__ = (Index("ix_clauses_matter_contract", "matter_id", "contract_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    contract_id: Mapped[str] = mapped_column(ForeignKey("contracts.id", ondelete="CASCADE"), nullable=False)
    matter_id: Mapped[str] = mapped_column(ForeignKey("matters.id", ondelete="CASCADE"), nullable=False)
    workflow_run_id: Mapped[str | None] = mapped_column(ForeignKey("workflow_runs.id", ondelete="CASCADE"))
    clause_number: Mapped[str] = mapped_column(String(20), nullable=False)
    title: Mapped[str] = mapped_column(String(250), nullable=False, default="")
    clause_type: Mapped[str | None] = mapped_column(String(100))      # e.g. "Limitation of Liability"
    clause_key: Mapped[str | None] = mapped_column(String(100))       # e.g. "limitation_of_liability"
    text: Mapped[str] = mapped_column(Text, nullable=False)           # exact source text
    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)
    char_start: Mapped[int | None] = mapped_column(Integer)
    char_end: Mapped[int | None] = mapped_column(Integer)
    classification_confidence: Mapped[float | None] = mapped_column(Float)
    injection_flagged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    contract: Mapped[Contract] = relationship(back_populates="clauses")


# ----------------------------------------------------------------------
# 5. KnowledgeDocument  (approved playbook version + vector-index metadata)
# ----------------------------------------------------------------------
class KnowledgeDocument(Base):
    __tablename__ = "knowledge_documents"
    __table_args__ = (UniqueConstraint("playbook_id", "version", name="uq_knowledge_doc_version"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    playbook_id: Mapped[str] = mapped_column(String(60), nullable=False)
    title: Mapped[str] = mapped_column(String(250), nullable=False)
    version: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="APPROVED")
    approved_by: Mapped[str | None] = mapped_column(String(160))
    effective_date: Mapped[str | None] = mapped_column(String(20))
    matter_scope: Mapped[str] = mapped_column(String(40), nullable=False, default="GLOBAL")
    source_file: Mapped[str] = mapped_column(String(300), nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    embedding_model: Mapped[str] = mapped_column(String(160), nullable=False)
    embedding_dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_size: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_overlap: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_collection: Mapped[str] = mapped_column(String(100), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    indexed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    rules: Mapped[list["PlaybookRule"]] = relationship(back_populates="knowledge_document", cascade="all, delete-orphan")


# ----------------------------------------------------------------------
# 6. PlaybookRule
# ----------------------------------------------------------------------
class PlaybookRule(Base):
    __tablename__ = "playbook_rules"
    __table_args__ = (UniqueConstraint("knowledge_document_id", "rule_id", name="uq_rule_per_doc"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    knowledge_document_id: Mapped[str] = mapped_column(
        ForeignKey("knowledge_documents.id", ondelete="CASCADE"), nullable=False
    )
    rule_id: Mapped[str] = mapped_column(String(60), nullable=False)       # PB-CSA-001-LOL
    playbook_id: Mapped[str] = mapped_column(String(60), nullable=False)
    version: Mapped[str] = mapped_column(String(20), nullable=False)
    clause_type: Mapped[str] = mapped_column(String(100), nullable=False)
    clause_key: Mapped[str] = mapped_column(String(100), nullable=False)
    standard_position: Mapped[str] = mapped_column(Text, nullable=False, default="")
    acceptable_fallback: Mapped[str | None] = mapped_column(Text)
    escalation_triggers: Mapped[str | None] = mapped_column(Text)
    additional_notes: Mapped[dict[str, str]] = mapped_column(JSON, nullable=False, default=dict)
    full_text: Mapped[str] = mapped_column(Text, nullable=False)

    knowledge_document: Mapped[KnowledgeDocument] = relationship(back_populates="rules")


# ----------------------------------------------------------------------
# 7. WorkflowRun
# ----------------------------------------------------------------------
class WorkflowRun(Base):
    __tablename__ = "workflow_runs"
    __table_args__ = (Index("ix_runs_matter", "matter_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)  # = LangGraph thread_id
    matter_id: Mapped[str] = mapped_column(ForeignKey("matters.id", ondelete="CASCADE"), nullable=False)
    contract_id: Mapped[str] = mapped_column(ForeignKey("contracts.id", ondelete="CASCADE"), nullable=False)
    status: Mapped[WorkflowStatus] = mapped_column(_enum(WorkflowStatus), nullable=False, default=WorkflowStatus.PENDING)
    current_node: Mapped[str | None] = mapped_column(String(60))
    node_status: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    config_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text)
    final_report: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    started_by: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    report_generated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# ----------------------------------------------------------------------
# 8. RetrievedEvidence
# ----------------------------------------------------------------------
class RetrievedEvidence(Base):
    __tablename__ = "retrieved_evidence"
    __table_args__ = (Index("ix_evidence_run", "workflow_run_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workflow_run_id: Mapped[str] = mapped_column(ForeignKey("workflow_runs.id", ondelete="CASCADE"), nullable=False)
    matter_id: Mapped[str] = mapped_column(ForeignKey("matters.id", ondelete="CASCADE"), nullable=False)
    clause_id: Mapped[str | None] = mapped_column(ForeignKey("clauses.id", ondelete="CASCADE"))
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    clause_type_filter: Mapped[str | None] = mapped_column(String(100))
    retrieval_status: Mapped[RetrievalStatus] = mapped_column(_enum(RetrievalStatus), nullable=False)
    rank: Mapped[int | None] = mapped_column(Integer)
    label: Mapped[str | None] = mapped_column(String(10))
    chunk_id: Mapped[str | None] = mapped_column(String(120))
    playbook_id: Mapped[str | None] = mapped_column(String(60))
    playbook_version: Mapped[str | None] = mapped_column(String(20))
    rule_id: Mapped[str | None] = mapped_column(String(60))
    chunk_text: Mapped[str | None] = mapped_column(Text)
    similarity: Mapped[float | None] = mapped_column(Float)
    above_threshold: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    citation: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


# ----------------------------------------------------------------------
# 9. Deviation
# ----------------------------------------------------------------------
class Deviation(Base):
    __tablename__ = "deviations"
    __table_args__ = (Index("ix_deviations_run", "workflow_run_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workflow_run_id: Mapped[str] = mapped_column(ForeignKey("workflow_runs.id", ondelete="CASCADE"), nullable=False)
    matter_id: Mapped[str] = mapped_column(ForeignKey("matters.id", ondelete="CASCADE"), nullable=False)
    clause_id: Mapped[str] = mapped_column(ForeignKey("clauses.id", ondelete="CASCADE"), nullable=False)
    playbook_rule_id: Mapped[str | None] = mapped_column(ForeignKey("playbook_rules.id", ondelete="SET NULL"))
    clause_type: Mapped[str] = mapped_column(String(100), nullable=False)
    status: Mapped[DeviationStatus] = mapped_column(_enum(DeviationStatus), nullable=False)
    severity: Mapped[Severity] = mapped_column(_enum(Severity), nullable=False, default=Severity.NONE)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    rationale: Mapped[str | None] = mapped_column(Text)
    contract_quote: Mapped[str] = mapped_column(Text, nullable=False)
    playbook_quote: Mapped[str | None] = mapped_column(Text)
    contract_citation: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    playbook_citations: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    requires_counsel: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


# ----------------------------------------------------------------------
# 10. Obligation
# ----------------------------------------------------------------------
class Obligation(Base):
    __tablename__ = "obligations"
    __table_args__ = (Index("ix_obligations_run", "workflow_run_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workflow_run_id: Mapped[str] = mapped_column(ForeignKey("workflow_runs.id", ondelete="CASCADE"), nullable=False)
    matter_id: Mapped[str] = mapped_column(ForeignKey("matters.id", ondelete="CASCADE"), nullable=False)
    contract_id: Mapped[str] = mapped_column(ForeignKey("contracts.id", ondelete="CASCADE"), nullable=False)
    clause_id: Mapped[str | None] = mapped_column(ForeignKey("clauses.id", ondelete="CASCADE"))
    description: Mapped[str] = mapped_column(Text, nullable=False)
    party: Mapped[str] = mapped_column(String(200), nullable=False)          # obligated party
    owner: Mapped[str | None] = mapped_column(String(200))                   # internal owner / role
    due_date: Mapped[date | None] = mapped_column(Date)
    due_date_text: Mapped[str | None] = mapped_column(String(200))           # exact wording, e.g. "within 15 days"
    recurrence: Mapped[str | None] = mapped_column(String(100))              # monthly / quarterly / one-off
    renewal_details: Mapped[str | None] = mapped_column(Text)
    notice_details: Mapped[str | None] = mapped_column(Text)
    is_uncertain: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    uncertainty_reason: Mapped[str | None] = mapped_column(Text)
    contract_quote: Mapped[str] = mapped_column(Text, nullable=False)
    contract_citation: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    playbook_citations: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


# ----------------------------------------------------------------------
# 11. ValidationResult
# ----------------------------------------------------------------------
class ValidationResult(Base):
    __tablename__ = "validation_results"
    __table_args__ = (Index("ix_validation_run", "workflow_run_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workflow_run_id: Mapped[str] = mapped_column(ForeignKey("workflow_runs.id", ondelete="CASCADE"), nullable=False)
    matter_id: Mapped[str] = mapped_column(ForeignKey("matters.id", ondelete="CASCADE"), nullable=False)
    node_name: Mapped[str] = mapped_column(String(60), nullable=False)
    check_name: Mapped[str] = mapped_column(String(100), nullable=False)
    check_type: Mapped[CheckType] = mapped_column(_enum(CheckType), nullable=False)
    passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    severity: Mapped[Severity] = mapped_column(_enum(Severity), nullable=False, default=Severity.NONE)
    message: Mapped[str] = mapped_column(Text, nullable=False, default="")
    details: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


# ----------------------------------------------------------------------
# 12. CounselDecision
# ----------------------------------------------------------------------
class CounselDecision(Base):
    __tablename__ = "counsel_decisions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workflow_run_id: Mapped[str] = mapped_column(
        ForeignKey("workflow_runs.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    matter_id: Mapped[str] = mapped_column(ForeignKey("matters.id", ondelete="CASCADE"), nullable=False)
    reviewer_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"), nullable=False)
    decision: Mapped[DecisionType] = mapped_column(_enum(DecisionType), nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    item_notes: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)  # per-deviation notes
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


# ----------------------------------------------------------------------
# 13. AuditLog
# ----------------------------------------------------------------------
class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_run", "workflow_run_id"),
        Index("ix_audit_matter", "matter_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workflow_run_id: Mapped[str | None] = mapped_column(ForeignKey("workflow_runs.id", ondelete="CASCADE"))
    matter_id: Mapped[str | None] = mapped_column(ForeignKey("matters.id", ondelete="CASCADE"))
    actor: Mapped[str] = mapped_column(String(100), nullable=False)          # user id, node name or "system"
    event_type: Mapped[str] = mapped_column(String(60), nullable=False)      # NODE_ENTER, ROUTE, REVIEW_DECISION ...
    node_name: Mapped[str | None] = mapped_column(String(60))
    message: Mapped[str] = mapped_column(Text, nullable=False, default="")
    details: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


ALL_MODELS = [
    User, Matter, MatterAccess, Contract, Clause, KnowledgeDocument, PlaybookRule,
    WorkflowRun, RetrievedEvidence, Deviation, Obligation, ValidationResult,
    CounselDecision, AuditLog,
]
