"""
Final report schema (Reporting node).

* Built ONLY after an APPROVED counsel decision - enforced by a validator, so a
  report object cannot even be constructed without approval (BRD 13).
* Fully deterministic: the executive summary is assembled from counts and
  findings, not written by the LLM, so the report cannot add unsupported claims.
* Every deviation/obligation keeps its contract citation and playbook citation(s);
  `sources` lists each cited source once.
"""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.rag.citation import Citation
from app.schemas.deviation import DeviationFinding, DeviationSummary
from app.schemas.obligation import ObligationRecord, ObligationSummary
from app.schemas.review import CounselDecisionRecord, InjectionSummary, ValidationSummary, utcnow_iso

REPORT_DISCLAIMER = (
    "Prepared by an AI-assisted review workflow using synthetic data and approved playbooks only. "
    "Findings were reviewed and approved by the counsel named below. Items marked 'Insufficient Evidence' "
    "or 'uncertain' were not benchmarked against an approved playbook and rely on counsel's own assessment."
)


class ContractInfo(BaseModel):
    contract_ref: str
    title: str
    source_file: str
    page_count: int | None = None
    parties: list[dict[str, Any]] = Field(default_factory=list)
    effective_date: str | None = None


class ExecutiveSummary(BaseModel):
    headline: str
    key_points: list[str]
    deviation_summary: DeviationSummary
    obligation_summary: ObligationSummary


class SourceEntry(BaseModel):
    display: str
    source_type: str
    source_id: str
    version: str = ""
    cited_by: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    run_id: str
    matter_id: str
    contract: ContractInfo
    approval: CounselDecisionRecord
    executive_summary: ExecutiveSummary
    deviations: list[DeviationFinding]
    obligations: list[ObligationRecord]
    validation: ValidationSummary
    injection: InjectionSummary
    sources: list[SourceEntry]
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    generated_at: str = Field(default_factory=utcnow_iso)
    disclaimer: str = REPORT_DISCLAIMER

    @model_validator(mode="after")
    def _publish_rules(self) -> "FinalReport":
        if self.approval.decision != "APPROVED":
            raise ValueError("A final report can only be generated after counsel APPROVAL.")
        if self.approval.run_id != self.run_id or self.approval.matter_id != self.matter_id:
            raise ValueError("Approval belongs to a different run or matter.")
        for d in self.deviations:
            if not d.contract_citation:
                raise ValueError(f"Deviation for clause {d.clause_number} has no contract citation.")
            if d.status != "INSUFFICIENT_EVIDENCE" and not d.playbook_citations:
                raise ValueError(f"Deviation for clause {d.clause_number} has no playbook citation.")
        return self


# ----------------------------------------------------------------------
# Deterministic builders
# ----------------------------------------------------------------------
_STATUS_LABEL = {
    "ESCALATION": "escalation",
    "DEVIATION": "deviation",
    "ACCEPTABLE_FALLBACK": "acceptable fallback",
    "COMPLIANT": "compliant",
    "INSUFFICIENT_EVIDENCE": "insufficient evidence",
}


def build_executive_summary(
    contract_ref: str,
    deviations: list[DeviationFinding],
    obligations: list[ObligationRecord],
) -> ExecutiveSummary:
    dev_sum = DeviationSummary.from_findings(deviations)
    obl_sum = ObligationSummary.from_records(obligations)

    counts = ", ".join(
        f"{dev_sum.by_status[s]} {_STATUS_LABEL[s]}"
        for s in ("ESCALATION", "DEVIATION", "ACCEPTABLE_FALLBACK", "COMPLIANT", "INSUFFICIENT_EVIDENCE")
        if dev_sum.by_status.get(s)
    )
    headline = (
        f"{contract_ref}: {dev_sum.total} clause(s) reviewed ({counts or 'none'}); "
        f"{obl_sum.total} obligation(s) extracted, {obl_sum.uncertain} flagged uncertain."
    )

    key_points: list[str] = []
    for d in sorted(deviations, key=lambda x: (x.severity != "HIGH", x.clause_number)):
        if d.status in ("ESCALATION", "DEVIATION"):
            cites = ", ".join(c.display for c in d.playbook_citations)
            key_points.append(f"Clause {d.clause_number} {d.clause_type} - {d.status} ({d.severity}): "
                              f"{d.summary} {cites}")
    for d in deviations:
        if d.status == "INSUFFICIENT_EVIDENCE":
            key_points.append(f"Clause {d.clause_number} {d.clause_type} - Insufficient Evidence: "
                              "no approved playbook rule; counsel assessed manually.")
    dated = sorted((o for o in obligations if o.due_date), key=lambda o: o.due_date)
    for o in dated[:5]:
        key_points.append(f"Deadline {o.due_date.isoformat()} ({o.due_date_source.lower()}): "
                          f"{o.party} - {o.description}")
    for o in obligations:
        if o.is_uncertain:
            key_points.append(f"Uncertain obligation (clause {o.clause_number}): {o.description} "
                              f"- {o.uncertainty_reason}")

    return ExecutiveSummary(
        headline=headline,
        key_points=key_points,
        deviation_summary=dev_sum,
        obligation_summary=obl_sum,
    )


def collect_sources(deviations: list[DeviationFinding], obligations: list[ObligationRecord]) -> list[SourceEntry]:
    entries: dict[str, SourceEntry] = {}

    def add(c: Citation, ref: str) -> None:
        key = c.display or f"{c.source_type}:{c.source_id}:{c.chunk_id}"
        entry = entries.setdefault(
            key, SourceEntry(display=key, source_type=c.source_type, source_id=c.source_id, version=c.version)
        )
        if ref not in entry.cited_by:
            entry.cited_by.append(ref)

    for d in deviations:
        ref = f"deviation:{d.clause_number}"
        add(d.contract_citation, ref)
        for c in d.playbook_citations:
            add(c, ref)
    for i, o in enumerate(obligations, start=1):
        ref = f"obligation:{i}"
        add(o.contract_citation, ref)
        for c in o.playbook_citations:
            add(c, ref)
    return sorted(entries.values(), key=lambda e: (e.source_type, e.display))
