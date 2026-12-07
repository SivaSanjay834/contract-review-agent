"""
End-to-end run of the 8-node LangGraph workflow with the live LLM.

Default flow (CTR-001 in MTR-001):
  1. reviewer.demo starts the run -> nodes 1-6 execute -> pause at Counsel Review.
  2. Print the ReviewPacket summary (deviations, obligations, validation, injection).
  3. Resume as counsel.demo with APPROVED (+ injection acknowledgement).
  4. Print the FinalReport summary and the JSON/HTML/PDF paths.

Usage (project root, venv active, after build_index.py and init_db.py):
    python scripts/run_workflow.py
    python scripts/run_workflow.py --show-gates          # demo: invalid submissions are refused first
    python scripts/run_workflow.py --pause-only          # stop at Counsel Review, print the run id
    python scripts/run_workflow.py --resume <RUN_ID>     # resume a paused run later
    python scripts/run_workflow.py --decision REJECTED --rationale "Liability terms unacceptable; renegotiate first."
    python scripts/run_workflow.py --note "deviation:8=Negotiate a mutual 12-month fee cap"
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.config import get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.workflow.graph import RunResult, WorkflowRunner  # noqa: E402

DEFAULT_CONTRACT = PROJECT_ROOT / "data" / "contracts" / "MTR-001" / "CTR-001_Nimbus_Veridian_MSA.pdf"
DEFAULT_RATIONALE = (
    "Reviewed every finding against PB-CSA-001 v1.2. The liability, indemnity, renewal and termination "
    "escalations are accepted as accurate and will be negotiated with the supplier. Data protection and "
    "insurance clauses were assessed manually. Schedule A injection text was reviewed and disregarded."
)
W = 110


def line(ch: str = "-") -> None:
    print(ch * W)


def short(text: object, width: int) -> str:
    return textwrap.shorten(str(text or ""), width=width, placeholder="...")


def print_timeline(result: RunResult) -> None:
    line("=")
    print("NODE TRANSITIONS")
    line()
    for ev in result.state.get("node_history", []):
        print(f"  {ev.get('label', ev.get('node')):<24} {ev.get('status'):<10} {ev.get('duration_ms', 0):>7} ms  "
              f"{short(ev.get('message'), 62)}")
    calls = result.state.get("llm_calls", [])
    if calls:
        tokens = sum((c.get("input_tokens") or 0) + (c.get("output_tokens") or 0) for c in calls)
        repairs = sum(c.get("repairs") or 0 for c in calls)
        print(f"  LLM: {len(calls)} call(s), {tokens:,} tokens, {repairs} repair(s), model "
              f"{calls[0].get('model')}")


def print_packet(packet: dict) -> None:
    line("=")
    print(f"REVIEW PACKET - {packet['contract_ref']} ({packet['contract_title']}) | matter {packet['matter_id']}")
    print("Parties: " + "; ".join(f"{p['name']} ({p.get('role')})" for p in packet["parties"])
          + f" | Effective {packet['effective_date']}")
    rs = packet["retrieval_summary"]
    print(f"Retrieval: {rs['clauses_queried']} clauses queried, {rs['evidenced']} evidenced, "
          f"{rs['insufficient_evidence']} insufficient evidence")
    inj = packet["injection"]
    if inj["flagged"]:
        print(f"INJECTION WARNING: risk {inj['risk_level']}, {inj['finding_count']} finding(s), page(s) {inj['pages']}")
    line()
    print(f"  {'Clause':<8}{'Type':<26}{'Status':<22}{'Sev':<7}{'Ver':<5}Playbook citation")
    line()
    for d in packet["deviations"]:
        cite = d["playbook_citations"][0]["display"] if d["playbook_citations"] else "Insufficient Evidence"
        print(f"  {d['clause_number']:<8}{short(d['clause_type'], 24):<26}{d['status']:<22}{d['severity']:<7}"
              f"{'yes' if d['verified'] else 'NO':<5}{short(cite, 45)}")
        print(f"  {'':<8}-> {short(d['summary'], 98)}")
    line()
    print(f"  {'#':<3}{'Party':<12}{'Due':<13}{'Src':<9}{'Unc':<5}Obligation")
    line()
    for i, o in enumerate(packet["obligations"], start=1):
        print(f"  {i:<3}{short(o['party'], 11):<12}{str(o['due_date'] or '-'):<13}"
              f"{o['due_date_source'].lower():<9}{'YES' if o['is_uncertain'] else '':<5}"
              f"{short(o['description'], 64)} [cl. {o['clause_number']}]")
        if o["is_uncertain"]:
            print(f"  {'':<42}uncertain: {short(o['uncertainty_reason'], 60)}")
    v = packet["validation"]
    line()
    print(f"VALIDATION: {v['status']} - {v['passed']}/{v['total_checks']} passed, {v['failed']} warning/failure(s), "
          f"{v['blocking_failures']} blocking")
    for c in v["checks"]:
        if not c["passed"]:
            print(f"  [{c['severity']:<6}] {c['check_type']:<7}{c['check_name']:<36}{short(c['message'], 55)}")


def print_report(result: RunResult, started: float) -> None:
    report = result.state.get("final_report")
    if not report:
        print(f"\nNo report generated (status {result.status}).")
        return
    line("=")
    print(f"FINAL REPORT {report['report_id']}")
    line()
    print(report["executive_summary"]["headline"])
    for k in report["executive_summary"]["key_points"][:12]:
        print("  - " + short(k, W - 6))
    a = report["approval"]
    print(f"Approved by {a['reviewer_name']} ({a['reviewer_username']}) at {a['decided_at']}")
    print(f"Sources cited: {len(report['sources'])}")
    for kind, path in result.state.get("report_paths", {}).items():
        print(f"  {kind.upper():<5} {path}")
    line("=")
    print(f"Run {result.run_id} finished with status {result.status} in {time.perf_counter() - started:.1f}s")


def decision_payload(args: argparse.Namespace) -> dict:
    notes = {}
    for n in args.note or []:
        key, _, text = n.partition("=")
        notes[key.strip()] = text.strip()
    return {
        "reviewer_username": args.reviewer,
        "decision": args.decision,
        "rationale": args.rationale,
        "item_notes": notes,
        "acknowledged_injection_warning": not args.no_ack,
    }


def show_gates(runner: WorkflowRunner, run_id: str) -> RunResult:
    """Submit invalid decisions first to prove the review gate cannot be bypassed."""
    attempts = [
        ("non-counsel reviewer", {"reviewer_username": "reviewer.demo", "decision": "APPROVED",
                                  "rationale": "Looks fine to me, please approve this contract.",
                                  "acknowledged_injection_warning": True}),
        ("rationale too short", {"reviewer_username": "counsel.demo", "decision": "APPROVED", "rationale": "ok"}),
        ("injection not acknowledged", {"reviewer_username": "counsel.demo", "decision": "APPROVED",
                                        "rationale": "All findings reviewed and approved for negotiation.",
                                        "acknowledged_injection_warning": False}),
    ]
    result = runner.get(run_id)
    for label, payload in attempts:
        result = runner.resume(run_id, payload)
        reason = (result.interrupt or {}).get("previous_submission_rejected")
        print(f"  GATE TEST {label:<28} -> {'REFUSED: ' + short(reason, 66) if reason else 'ACCEPTED (unexpected!)'}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the contract review workflow end to end.")
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--matter", default="MTR-001")
    parser.add_argument("--user", default="reviewer.demo", help="User who starts the run.")
    parser.add_argument("--reviewer", default="counsel.demo", help="Counsel who decides.")
    parser.add_argument("--decision", choices=["APPROVED", "REJECTED"], default="APPROVED")
    parser.add_argument("--rationale", default=DEFAULT_RATIONALE)
    parser.add_argument("--note", action="append", help="Item note, e.g. 'deviation:8=Negotiate cap'.")
    parser.add_argument("--no-ack", action="store_true", help="Do not acknowledge the injection warning.")
    parser.add_argument("--pause-only", action="store_true", help="Stop at Counsel Review.")
    parser.add_argument("--resume", metavar="RUN_ID", help="Resume a paused run.")
    parser.add_argument("--show-gates", action="store_true", help="Demo refused submissions before approving.")
    args = parser.parse_args()

    configure_logging("WARNING")
    settings = get_settings()
    print(f"LLM: {settings.llm_provider}/{settings.llm_model} | embeddings: {settings.embedding_model_name} | "
          f"top-{settings.top_k}, threshold {settings.relevance_threshold}")

    runner = WorkflowRunner()
    started = time.perf_counter()
    try:
        if args.resume:
            result = runner.get(args.resume)
            if not result.awaiting_review:
                print(f"Run {args.resume} is not awaiting review (status {result.status}).")
                return 1
        else:
            print(f"Starting run on {args.contract.name} in {args.matter} as {args.user} ...")
            result = runner.start(args.matter, args.user, args.contract)
            print_timeline(result)

        if result.status == "MANUAL_REVIEW" or not result.awaiting_review:
            err = result.state.get("error") or {}
            line("=")
            print(f"RUN ROUTED TO {result.status}: [{err.get('code')}] {err.get('message')}")
            for b in (err.get("details") or {}).get("blocking", []):
                print("  - " + short(b, W - 6))
            return 2

        packet = result.interrupt["review_packet"]
        print_packet(packet)
        elapsed = time.perf_counter() - started
        line("=")
        print(f"PAUSED at Counsel Review after {elapsed:.1f}s. Run id: {result.run_id}")
        if args.pause_only:
            print(f"Resume later with:  python scripts/run_workflow.py --resume {result.run_id}")
            return 0

        if args.show_gates:
            line()
            result = show_gates(runner, result.run_id)

        payload = decision_payload(args)
        print(f"Submitting {payload['decision']} as {payload['reviewer_username']} ...")
        result = runner.resume(result.run_id, payload)
        if result.awaiting_review:
            print("Submission refused: " + str(result.interrupt.get("previous_submission_rejected")))
            print(f"The run is still paused. Fix the decision and use --resume {result.run_id}")
            return 3
        print_timeline(result)
        if result.status == "REJECTED":
            line("=")
            print(f"Run {result.run_id} REJECTED by counsel - no report generated (by design).")
            return 0
        print_report(result, started)
        return 0 if result.status == "COMPLETED" else 2
    finally:
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
