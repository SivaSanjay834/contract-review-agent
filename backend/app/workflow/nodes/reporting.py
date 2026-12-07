"""
Node 8 - Reporting.

Runs ONLY after an APPROVED counsel decision (checked here and again by the
FinalReport validator). The report is assembled deterministically from validated
state - no LLM call - so it cannot introduce claims that were not reviewed.

Artifacts (data/reports/<matter>/<run_id>/):
  <contract>_report.json   full FinalReport
  <contract>_report.html   human-readable, every finding with both citations
  <contract>_report.pdf    printable version (reportlab)
WorkflowRun is updated with the report JSON, status COMPLETED and timestamps.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import Environment, select_autoescape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.config import PROJECT_ROOT
from app.db.models import WorkflowStatus
from app.schemas.deviation import DeviationFinding
from app.schemas.obligation import ObligationRecord
from app.schemas.report import ContractInfo, FinalReport, build_executive_summary, collect_sources
from app.schemas.review import CounselDecisionRecord, InjectionSummary, ValidationSummary
from app.workflow.common import NodeFailure, dump, record_audit, update_run, workflow_node
from app.workflow.state import NODE_REPORTING, WorkflowState

REPORTS_DIR = PROJECT_ROOT / "data" / "reports"

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Contract Review Report - {{ r.contract.contract_ref }}</title>
<style>
 body{font-family:Segoe UI,Arial,sans-serif;margin:32px;color:#1f2933;line-height:1.45;max-width:1100px}
 h1{font-size:22px;margin-bottom:4px} h2{font-size:17px;border-bottom:2px solid #d9e2ec;padding-bottom:4px;margin-top:28px}
 .meta{color:#52606d;font-size:13px} table{border-collapse:collapse;width:100%;font-size:13px;margin-top:8px}
 th,td{border:1px solid #d9e2ec;padding:6px 8px;vertical-align:top;text-align:left} th{background:#f0f4f8}
 .ESCALATION{background:#fde8e8} .DEVIATION{background:#fff4e5} .ACCEPTABLE_FALLBACK{background:#f0f9eb}
 .COMPLIANT{background:#e8f7ee} .INSUFFICIENT_EVIDENCE{background:#eef2f7}
 .cite{color:#486581;font-size:12px} .quote{font-style:italic} .warn{color:#b44d12}
 .box{border:1px solid #d9e2ec;border-radius:6px;padding:10px 14px;background:#f8fafc}
</style></head><body>
<h1>Contract Review Report - {{ r.contract.contract_ref }}</h1>
<div class="meta">{{ r.contract.title }} | Matter {{ r.matter_id }} | Run {{ r.run_id }} | Generated {{ r.generated_at }}</div>
<div class="meta">Parties: {% for p in r.contract.parties %}{{ p.name }} ({{ p.role or 'role not evidenced' }}){% if not loop.last %}; {% endif %}{% endfor %}
 | Effective date: {{ r.contract.effective_date or 'Not Evidenced' }}</div>

<h2>Counsel approval</h2>
<div class="box"><b>{{ r.approval.decision }}</b> by {{ r.approval.reviewer_name }} ({{ r.approval.reviewer_username }}) at {{ r.approval.decided_at }}<br>
<b>Rationale:</b> {{ r.approval.rationale }}
{% if r.approval.item_notes %}<ul>{% for k, v in r.approval.item_notes.items() %}<li><b>{{ k }}</b>: {{ v }}</li>{% endfor %}</ul>{% endif %}</div>

<h2>Executive summary</h2>
<p><b>{{ r.executive_summary.headline }}</b></p>
<ul>{% for k in r.executive_summary.key_points %}<li>{{ k }}</li>{% endfor %}</ul>
{% if r.injection.flagged %}<p class="warn"><b>Prompt-injection warning:</b> risk {{ r.injection.risk_level }},
{{ r.injection.finding_count }} finding(s) on page(s) {{ r.injection.pages|join(', ') }}. {{ r.injection.handling }}</p>{% endif %}

<h2>Clause deviations</h2>
<table><tr><th>Clause</th><th>Status / severity</th><th>Finding</th><th>Contract evidence</th><th>Playbook evidence</th></tr>
{% for d in r.deviations %}<tr class="{{ d.status }}">
<td>{{ d.clause_number }}<br>{{ d.clause_type }}</td>
<td><b>{{ d.status }}</b><br>{{ d.severity }}{% if not d.verified %}<br><span class="warn">unverified</span>{% endif %}</td>
<td>{{ d.summary }}<br><span class="cite">{{ d.rationale }}</span>
{% if r.approval.item_notes.get('deviation:' ~ d.clause_number) %}<br><b>Counsel note:</b> {{ r.approval.item_notes.get('deviation:' ~ d.clause_number) }}{% endif %}</td>
<td><span class="quote">"{{ d.contract_quote }}"</span><br><span class="cite">{{ d.contract_citation.display }}</span></td>
<td>{% if d.playbook_quote %}<span class="quote">"{{ d.playbook_quote }}"</span><br>{% endif %}
{% for c in d.playbook_citations %}<span class="cite">{{ c.display }} (sim {{ '%.2f'|format(c.similarity or 0) }})</span><br>{% else %}<span class="cite">Insufficient Evidence - no approved playbook rule</span>{% endfor %}</td>
</tr>{% endfor %}</table>

<h2>Obligations</h2>
<table><tr><th>#</th><th>Obligation</th><th>Party / owner</th><th>Due</th><th>Renewal / notice</th><th>Evidence</th></tr>
{% for o in r.obligations %}<tr>
<td>{{ loop.index }}</td>
<td>{{ o.description }}{% if o.is_uncertain %}<br><span class="warn">Uncertain: {{ o.uncertainty_reason }}</span>{% endif %}</td>
<td>{{ o.party }}<br><span class="cite">Owner: {{ o.owner }}</span></td>
<td>{{ o.due_date or '-' }}{% if o.due_date_source != 'NONE' %} ({{ o.due_date_source|lower }}){% endif %}<br><span class="cite">{{ o.due_date_text or '' }} {{ o.recurrence if o.recurrence != 'NOT_EVIDENCED' else '' }}</span></td>
<td>{{ o.renewal_details or '' }}{% if o.notice_details %}<br>{{ o.notice_details }}{% endif %}</td>
<td><span class="quote">"{{ o.contract_quote }}"</span><br><span class="cite">{{ o.contract_citation.display }}</span>
{% for c in o.playbook_citations %}<br><span class="cite">{{ c.display }}</span>{% else %}<br><span class="cite">Playbook: Not Evidenced</span>{% endfor %}</td>
</tr>{% endfor %}</table>

<h2>Validation</h2>
<p>{{ r.validation.status }} - {{ r.validation.passed }}/{{ r.validation.total_checks }} checks passed, {{ r.validation.blocking_failures }} blocking.</p>
<table><tr><th>Check</th><th>Type</th><th>Result</th><th>Item</th><th>Message</th></tr>
{% for c in r.validation.checks if not c.passed %}<tr><td>{{ c.check_name }}</td><td>{{ c.check_type }}</td><td class="warn">{{ c.severity }}</td><td>{{ c.item_ref or '' }}</td><td>{{ c.message }}</td></tr>{% endfor %}
</table>

<h2>Sources</h2>
<ul>{% for s in r.sources %}<li>{{ s.display }} <span class="cite">- cited by {{ s.cited_by|join(', ') }}</span></li>{% endfor %}</ul>

<h2>Configuration</h2>
<p class="cite">Embedding {{ r.config_snapshot.embedding_model_name }} | {{ r.config_snapshot.vector_store }} / {{ r.config_snapshot.chroma_collection }} |
chunk {{ r.config_snapshot.chunk_size }}/{{ r.config_snapshot.chunk_overlap }} | top-{{ r.config_snapshot.top_k }} | threshold {{ r.config_snapshot.relevance_threshold }} |
LLM {{ r.config_snapshot.llm_provider }} / {{ r.config_snapshot.llm_model }} | prompts v{{ r.config_snapshot.prompt_version }}</p>
<p class="meta">{{ r.disclaimer }}</p>
</body></html>"""


def _display_path(path: Path) -> str:
    """Project-relative path when possible (portable in the UI/audit), else absolute."""
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _write_html(report: FinalReport, path: Path) -> None:
    env = Environment(autoescape=select_autoescape(default=True))
    path.write_text(env.from_string(_HTML_TEMPLATE).render(r=report), encoding="utf-8")


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(html.escape(str(text if text is not None else "")), style)


def _write_pdf(report: FinalReport, path: Path) -> None:
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["Normal"], fontSize=9, leading=12)
    small = ParagraphStyle("s", parent=body, fontSize=7.5, leading=10, textColor=colors.HexColor("#486581"))
    h1, h2 = ss["Title"], ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, spaceBefore=10)
    flow: list[Any] = [
        _p(f"Contract Review Report - {report.contract.contract_ref}", h1),
        _p(f"{report.contract.title} | Matter {report.matter_id} | Run {report.run_id} | {report.generated_at}", small),
        _p("Counsel approval", h2),
        _p(f"{report.approval.decision} by {report.approval.reviewer_name} at {report.approval.decided_at}. "
           f"Rationale: {report.approval.rationale}", body),
        _p("Executive summary", h2),
        _p(report.executive_summary.headline, body),
    ]
    flow += [_p(f"- {k}", body) for k in report.executive_summary.key_points]
    if report.injection.flagged:
        flow.append(_p(f"Prompt-injection warning: risk {report.injection.risk_level} on page(s) "
                       f"{report.injection.pages}. {report.injection.handling}", body))

    flow += [PageBreak(), _p("Clause deviations", h2)]
    rows = [[_p(h, body) for h in ("Clause", "Status", "Finding", "Contract evidence", "Playbook evidence")]]
    for d in report.deviations:
        pb = "; ".join(c.display for c in d.playbook_citations) or "Insufficient Evidence"
        rows.append([
            _p(f"{d.clause_number} {d.clause_type}", small),
            _p(f"{d.status} / {d.severity}", small),
            _p(d.summary, small),
            _p(f"\"{d.contract_quote}\" {d.contract_citation.display}", small),
            _p(f"\"{d.playbook_quote}\" {pb}" if d.playbook_quote else pb, small),
        ])
    table = Table(rows, colWidths=[2.2 * cm, 2.4 * cm, 4.2 * cm, 4.2 * cm, 4.2 * cm], repeatRows=1)
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9e2ec")),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0f4f8")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    flow += [table, Spacer(1, 10), _p("Obligations", h2)]
    rows = [[_p(h, body) for h in ("#", "Obligation", "Party / owner", "Due", "Evidence")]]
    for i, o in enumerate(report.obligations, start=1):
        due = f"{o.due_date or '-'} ({o.due_date_source.lower()}) {o.due_date_text or ''}"
        desc = o.description + (f" [UNCERTAIN: {o.uncertainty_reason}]" if o.is_uncertain else "")
        pb = "; ".join(c.display for c in o.playbook_citations) or "Playbook: Not Evidenced"
        rows.append([_p(i, small), _p(desc, small), _p(f"{o.party} / {o.owner}", small), _p(due, small),
                     _p(f"{o.contract_citation.display} {pb}", small)])
    table = Table(rows, colWidths=[0.8 * cm, 5.2 * cm, 3.4 * cm, 3.6 * cm, 4.2 * cm], repeatRows=1)
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9e2ec")),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0f4f8")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    flow += [table, Spacer(1, 10), _p("Validation", h2),
             _p(f"{report.validation.status}: {report.validation.passed}/{report.validation.total_checks} "
                f"checks passed, {report.validation.blocking_failures} blocking.", body),
             _p("Sources", h2)]
    flow += [_p(f"{s.display} - cited by {', '.join(s.cited_by)}", small) for s in report.sources]
    flow += [Spacer(1, 8), _p(report.disclaimer, small)]
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                      topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                      title=f"Contract Review Report {report.contract.contract_ref}").build(flow)


@workflow_node(NODE_REPORTING)
def reporting_node(state: WorkflowState) -> dict[str, Any]:
    decision = state.get("human_decision") or {}
    if decision.get("decision") != "APPROVED":
        raise NodeFailure("REPORT_WITHOUT_APPROVAL", "Reporting requires an APPROVED counsel decision.")

    contract = state["contract"]
    deviations = [DeviationFinding.model_validate(d) for d in state.get("deviations", [])]
    obligations = [ObligationRecord.model_validate(o) for o in state.get("obligations", [])]
    injection = {k: v for k, v in state.get("injection", {}).items() if k != "findings"}

    report = FinalReport(
        run_id=state["run_id"],
        matter_id=state["matter_id"],
        contract=ContractInfo(
            contract_ref=contract["contract_ref"], title=contract["title"], source_file=contract["source_file"],
            page_count=contract.get("page_count"), parties=contract.get("parties", []),
            effective_date=contract.get("effective_date"),
        ),
        approval=CounselDecisionRecord.model_validate(decision),
        executive_summary=build_executive_summary(contract["contract_ref"], deviations, obligations),
        deviations=deviations,
        obligations=obligations,
        validation=ValidationSummary.model_validate(state["validation"]),
        injection=InjectionSummary.model_validate(injection),
        sources=collect_sources(deviations, obligations),
        config_snapshot=state.get("config_snapshot", {}),
    )

    out_dir = REPORTS_DIR / state["matter_id"] / state["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{contract['contract_ref']}_report"
    paths = {"json": out_dir / f"{stem}.json", "html": out_dir / f"{stem}.html", "pdf": out_dir / f"{stem}.pdf"}
    report_dict = dump(report)
    paths["json"].write_text(json.dumps(report_dict, indent=2), encoding="utf-8")
    _write_html(report, paths["html"])
    _write_pdf(report, paths["pdf"])

    now = datetime.now(timezone.utc)
    update_run(state["run_id"], status=WorkflowStatus.COMPLETED, final_report=report_dict,
               report_generated_at=now, completed_at=now)
    rel = {k: _display_path(v) for k, v in paths.items()}
    record_audit(state["run_id"], state["matter_id"], NODE_REPORTING, "REPORT_GENERATED", NODE_REPORTING,
                 f"Final report {report.report_id} generated", rel)
    return {
        "final_report": report_dict,
        "report_paths": rel,
        "workflow_status": "COMPLETED",
        "node_message": f"Report {report.report_id[:8]} saved as JSON, HTML and PDF",
    }
