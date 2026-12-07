"""
Evidence schemas used by the Legal Retrieval node and stored in shared state.

`ClauseEvidence` holds the top-3 retrieval result for ONE clause:
* `evidence`   - chunks above the relevance threshold (the only ones the LLM may use)
* `candidates` - all top-3 chunks, shown in the UI for transparency
* `status`     - EVIDENCED / INSUFFICIENT_EVIDENCE / ERROR
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.rag.citation import Citation
from app.rag.retriever import RetrievalResult

EvidenceStatus = Literal["EVIDENCED", "INSUFFICIENT_EVIDENCE", "ERROR"]


class EvidenceRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(pattern=r"^E\d+$")
    rank: int = Field(ge=1, le=3)
    chunk_id: str
    playbook_id: str
    playbook_version: str
    rule_id: str = ""
    section: str = ""
    text: str
    similarity: float = Field(ge=0.0, le=1.0)
    above_threshold: bool
    citation: Citation

    def prompt_item(self) -> dict[str, Any]:
        """Shape expected by app.rag.citation.format_evidence_block."""
        return {"citation": self.citation, "text": self.text}


class ClauseEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clause_number: str
    clause_type: str | None
    query: str
    status: EvidenceStatus
    message: str = ""
    evidence: list[EvidenceRef] = Field(default_factory=list, max_length=3)
    candidates: list[EvidenceRef] = Field(default_factory=list, max_length=3)
    relevance_threshold: float
    embedding_model: str
    retrieved_at: str

    @model_validator(mode="after")
    def _status_matches_evidence(self) -> "ClauseEvidence":
        if self.status == "EVIDENCED" and not self.evidence:
            raise ValueError("EVIDENCED status requires at least one evidence chunk.")
        if self.status != "EVIDENCED" and self.evidence:
            raise ValueError(f"{self.status} status must not carry usable evidence.")
        return self

    @property
    def labels(self) -> list[str]:
        return [e.label for e in self.evidence]

    def by_label(self, label: str) -> EvidenceRef | None:
        return next((e for e in self.evidence if e.label == label), None)

    def prompt_items(self) -> list[dict[str, Any]]:
        return [e.prompt_item() for e in self.evidence]

    @classmethod
    def from_retrieval(cls, clause_number: str, result: RetrievalResult) -> "ClauseEvidence":
        def convert(items) -> list[EvidenceRef]:  # noqa: ANN001
            return [
                EvidenceRef(
                    label=i.label,
                    rank=i.rank,
                    chunk_id=i.chunk_id,
                    playbook_id=str(i.metadata.get("playbook_id", "")),
                    playbook_version=str(i.metadata.get("version", "")),
                    rule_id=str(i.metadata.get("rule_id", "")),
                    section=str(i.metadata.get("section_heading", "")),
                    text=i.text,
                    similarity=i.similarity,
                    above_threshold=i.above_threshold,
                    citation=i.citation,
                )
                for i in items
            ]

        return cls(
            clause_number=clause_number,
            clause_type=result.clause_type,
            query=result.query,
            status=result.status,
            message=result.message,
            evidence=convert(result.evidence),
            candidates=convert(result.candidates),
            relevance_threshold=result.relevance_threshold,
            embedding_model=result.embedding_model,
            retrieved_at=result.retrieved_at,
        )


class RetrievalSummary(BaseModel):
    clauses_queried: int
    evidenced: int
    insufficient_evidence: int
    errors: int

    @classmethod
    def from_items(cls, items: list[ClauseEvidence]) -> "RetrievalSummary":
        return cls(
            clauses_queried=len(items),
            evidenced=sum(i.status == "EVIDENCED" for i in items),
            insufficient_evidence=sum(i.status == "INSUFFICIENT_EVIDENCE" for i in items),
            errors=sum(i.status == "ERROR" for i in items),
        )
