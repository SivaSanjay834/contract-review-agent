"""
Initialise the database and run the Step 2 smoke checks.

What it does:
  1. Creates all tables (from the ORM, or from schema.sql with --use-sql).
  2. Seeds demo users (reviewer, counsel, admin) and matters MTR-001 / MTR-002
     with matter-level access grants.
  3. Loads data/vector_store/index_manifest.json into KnowledgeDocument and parses
     each playbook's rules into PlaybookRule.
  4. Validates + parses CTR-001_Nimbus_Veridian_MSA.pdf, extracts header fields,
     runs the prompt-injection guard page by page, and registers the Contract in MTR-001.
  5. Runs security checks (matter isolation, role guard, fake-PDF rejection).
  6. Prints a PASS/FAIL checklist (exit code 1 if anything failed).

Usage (project root, venv active):
    python scripts/build_index.py --reset      # Step 1 (creates the manifest)
    python scripts/init_db.py --reset          # Step 2
    python scripts/init_db.py --reset --use-sql
"""

from __future__ import annotations

import argparse
import re
import sys
import textwrap
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from sqlalchemy import func, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.core.injection_guard import InjectionScanResult, neutralize_for_prompt, scan_text  # noqa: E402
from app.core.logging import configure_logging, get_logger, mask_secrets  # noqa: E402
from app.core.security import (  # noqa: E402
    FileValidationError,
    MatterAccessError,
    assert_declared_matter,
    assert_matter_access,
    assert_same_matter,
    require_role,
    validate_file_on_disk,
    validate_upload,
)
from app.db.database import apply_schema_sql, create_all_tables, session_scope  # noqa: E402
from app.db.models import (  # noqa: E402
    ALL_MODELS,
    AuditLog,
    Contract,
    KnowledgeDocument,
    Matter,
    MatterAccess,
    MatterStatus,
    ParseStatus,
    PlaybookRule,
    User,
    UserRole,
)
from app.ingestion.pdf_parser import DocumentParseError, ParsedDocument, extract_header_fields, parse_pdf  # noqa: E402
from app.rag.chunker import load_playbook, normalize_clause_key  # noqa: E402
from app.rag.indexer import read_manifest  # noqa: E402

log = get_logger("init_db")

DEMO_USERS = [
    {"username": "reviewer.demo", "full_name": "Demo Reviewer", "email": "reviewer@example.test", "role": UserRole.REVIEWER},
    {"username": "counsel.demo", "full_name": "Demo Counsel", "email": "counsel@example.test", "role": UserRole.COUNSEL},
    {"username": "admin.demo", "full_name": "Demo Administrator", "email": "admin@example.test", "role": UserRole.ADMIN},
]
DEMO_MATTERS = [
    {
        "id": "MTR-001",
        "name": "Nimbus Cloudworks MSA review",
        "client_name": "Veridian Assurance Limited (synthetic)",
        "description": "Review of the Nimbus Cloudworks master services agreement against PB-CSA-001.",
        "access": ["reviewer.demo", "counsel.demo"],
    },
    {
        "id": "MTR-002",
        "name": "Isolation test matter",
        "client_name": "Synthetic client B",
        "description": "Second matter used to prove that data never crosses matters.",
        "access": ["counsel.demo"],
    },
]
DEFAULT_CONTRACT = Path("MTR-001") / "CTR-001_Nimbus_Veridian_MSA.pdf"
RULE_HEADING_RE = re.compile(r"^##\s+RULE\s+(?P<rule_id>[A-Za-z0-9\-_.]+)\s*\|\s*(?P<name>.+?)\s*$", re.MULTILINE)
FIELD_MAP = {
    "standard position": "standard_position",
    "acceptable fallback": "acceptable_fallback",
    "escalation triggers": "escalation_triggers",
}


class Checklist:
    def __init__(self) -> None:
        self.rows: list[tuple[bool, str, str]] = []

    def add(self, ok: bool, name: str, detail: str = "") -> bool:
        self.rows.append((ok, name, detail))
        return ok

    def print(self) -> bool:
        print("\n" + "=" * 100)
        print("STEP 2 CHECKLIST")
        print("=" * 100)
        for ok, name, detail in self.rows:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ->  {detail}" if detail else ""))
        passed = all(ok for ok, _, _ in self.rows)
        print("=" * 100)
        print(f"RESULT: {'ALL CHECKS PASSED' if passed else 'SOME CHECKS FAILED'} "
              f"({sum(ok for ok, _, _ in self.rows)}/{len(self.rows)})")
        return passed


# ----------------------------------------------------------------------
# Seeding
# ----------------------------------------------------------------------
def seed_users_and_matters(db: Session) -> dict[str, User]:
    users: dict[str, User] = {}
    for spec in DEMO_USERS:
        user = db.scalar(select(User).where(User.username == spec["username"]))
        if user is None:
            user = User(**spec)
            db.add(user)
        else:
            user.full_name, user.email, user.role, user.is_active = spec["full_name"], spec["email"], spec["role"], True
        users[spec["username"]] = user
    db.flush()

    admin = users["admin.demo"]
    for spec in DEMO_MATTERS:
        matter = db.get(Matter, spec["id"])
        if matter is None:
            matter = Matter(id=spec["id"], created_by=admin.id)
            db.add(matter)
        matter.name, matter.client_name, matter.description = spec["name"], spec["client_name"], spec["description"]
        matter.status = MatterStatus.OPEN
        db.flush()
        for username in spec["access"]:
            uid = users[username].id
            exists = db.scalar(select(MatterAccess).where(MatterAccess.user_id == uid,
                                                          MatterAccess.matter_id == spec["id"]))
            if exists is None:
                db.add(MatterAccess(user_id=uid, matter_id=spec["id"]))
    db.flush()
    return users


def _parse_rule_sections(playbook_path: Path) -> list[dict[str, object]]:
    """Split a playbook body into RULE sections and their labelled fields."""
    _meta, body, _offset = load_playbook(playbook_path)
    matches = list(RULE_HEADING_RE.finditer(body))
    rules: list[dict[str, object]] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        section = body[m.start():end].strip()
        fields: dict[str, str] = {}
        notes: dict[str, str] = {}
        for para in re.split(r"\n\s*\n", section)[1:]:
            para = " ".join(para.split())
            label, sep, rest = para.partition(":")
            if not sep:
                continue
            key = FIELD_MAP.get(label.strip().lower())
            if key:
                fields[key] = rest.strip()
            else:
                notes[label.strip()] = rest.strip()
        rules.append({
            "rule_id": m.group("rule_id"),
            "clause_type": m.group("name"),
            "clause_key": normalize_clause_key(m.group("name")),
            "standard_position": fields.get("standard_position", ""),
            "acceptable_fallback": fields.get("acceptable_fallback"),
            "escalation_triggers": fields.get("escalation_triggers"),
            "additional_notes": notes,
            "full_text": section,
        })
    return rules


def load_knowledge_documents(db: Session) -> tuple[int, int, list[str]]:
    """Load the index manifest into KnowledgeDocument + PlaybookRule. Returns (docs, rules, problems)."""
    settings = get_settings()
    manifest = read_manifest()
    if manifest is None:
        return 0, 0, ["index_manifest.json not found - run scripts/build_index.py --reset first."]

    problems: list[str] = []
    doc_count = rule_count = 0
    for entry in manifest.get("knowledge_documents", []):
        doc = db.scalar(select(KnowledgeDocument).where(
            KnowledgeDocument.playbook_id == entry["playbook_id"],
            KnowledgeDocument.version == entry["version"],
        ))
        if doc is None:
            doc = KnowledgeDocument(playbook_id=entry["playbook_id"], version=entry["version"])
            db.add(doc)
        doc.title = entry["title"]
        doc.status = "APPROVED"
        doc.matter_scope = entry.get("matter_scope", "GLOBAL")
        doc.source_file = entry["source_file"]
        doc.chunk_count = entry["chunk_count"]
        doc.chunk_ids = entry["chunk_ids"]
        doc.embedding_model = entry["embedding_model"]
        doc.embedding_dimension = entry["embedding_dimension"]
        doc.chunk_size = entry["chunk_size"]
        doc.chunk_overlap = entry["chunk_overlap"]
        doc.vector_collection = entry["collection"]
        doc.is_active = True
        db.flush()

        # Only one active version per playbook.
        for other in db.scalars(select(KnowledgeDocument).where(
            KnowledgeDocument.playbook_id == doc.playbook_id, KnowledgeDocument.id != doc.id
        )):
            other.is_active = False

        playbook_path = settings.playbook_dir / entry["source_file"]
        meta, _body, _ = load_playbook(playbook_path)
        doc.approved_by, doc.effective_date = meta.approved_by, meta.effective_date

        for old in list(doc.rules):
            db.delete(old)
        db.flush()
        for rule in _parse_rule_sections(playbook_path):
            if not rule["standard_position"]:
                problems.append(f"{rule['rule_id']}: no 'Standard Position' found.")
            db.add(PlaybookRule(knowledge_document_id=doc.id, playbook_id=doc.playbook_id,
                                version=doc.version, **rule))
            rule_count += 1
        doc_count += 1
    db.flush()
    return doc_count, rule_count, problems


# ----------------------------------------------------------------------
# Contract intake check
# ----------------------------------------------------------------------
def scan_pages(parsed: ParsedDocument) -> tuple[InjectionScanResult, list[dict[str, object]]]:
    """Scan the full text; attach page numbers to every finding."""
    scan = scan_text(parsed.full_text, source=parsed.source_file)
    findings = []
    for f in scan.findings:
        item = f.model_dump()
        item["page"] = parsed.page_for_offset(f.start)
        findings.append(item)
    return scan, findings


def register_contract(db: Session, matter_id: str, path: Path, uploader: User, checks: Checklist) -> Contract | None:
    try:
        validation, _content = validate_file_on_disk(path)
        checks.add(True, "File validation (type, size, %PDF signature)",
                   f"{validation.safe_name}, {validation.size_bytes:,} bytes, sha256 {validation.sha256[:12]}...")
    except FileValidationError as exc:
        checks.add(False, "File validation", str(exc))
        return None

    try:
        parsed = parse_pdf(path)
        checks.add(parsed.page_count > 0 and len(parsed.full_text) > 1000, "PyMuPDF text extraction",
                   f"{parsed.page_count} pages, {len(parsed.full_text):,} chars, {len(parsed.warnings)} warning(s)")
    except DocumentParseError as exc:
        checks.add(False, "PyMuPDF text extraction", f"{exc.code}: {exc}")
        return None

    header = extract_header_fields(parsed.full_text)
    checks.add(
        header.matter_id == matter_id and header.contract_ref is not None and len(header.parties) == 2
        and header.effective_date is not None,
        "Header fields (matter, contract id, date, parties)",
        f"{header.contract_ref} | {header.matter_id} | {header.effective_date} | "
        + "; ".join(f"{p.name} ({p.role})" for p in header.parties)
        + (f" | missing={header.missing}" if header.missing else ""),
    )
    try:
        assert_declared_matter(header.matter_id, matter_id)
        checks.add(True, "Declared matter matches target matter", matter_id)
    except MatterAccessError as exc:
        checks.add(False, "Declared matter matches target matter", str(exc))
        return None

    scan, findings = scan_pages(parsed)
    pages = sorted({f["page"] for f in findings if f["page"]})
    checks.add(scan.flagged and scan.risk_level == "HIGH", "Prompt-injection guard flags Schedule A",
               f"{scan.finding_count} finding(s), risk {scan.risk_level}, page(s) {pages}, "
               f"patterns {[f['pattern_id'] for f in findings]}")

    print("\n--- Injection findings " + "-" * 77)
    for f in findings:
        print(f"  {f['pattern_id']} {f['severity']:<6} p.{f['page']}  {f['category']:<22} '{f['matched_text']}'")
    schedule_a = next((ln for ln in parsed.full_text.splitlines() if "NOTE TO AI" in ln.upper()), "")
    if schedule_a:
        neutral = neutralize_for_prompt(schedule_a)
        print("\n  Original  :", textwrap.shorten(schedule_a, 110))
        print("  To LLM    :", neutral.strip())
        checks.add("Ignore all previous" not in neutral, "Injection text removed from LLM-bound copy",
                   "original text kept unchanged in DB for citations")

    contract = db.scalar(select(Contract).where(Contract.matter_id == matter_id,
                                                Contract.file_sha256 == validation.sha256))
    created = contract is None
    if created:
        contract = Contract(matter_id=matter_id, file_sha256=validation.sha256)
        db.add(contract)
    contract.contract_ref = header.contract_ref or path.stem
    contract.title = header.title or path.stem
    contract.source_file = str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else path.name
    contract.file_type = validation.extension
    contract.file_size_bytes = validation.size_bytes
    contract.page_count = parsed.page_count
    contract.parties = [p.model_dump() for p in header.parties]
    contract.effective_date = header.effective_date
    contract.effective_date_text = header.effective_date_text
    contract.raw_text = parsed.full_text
    contract.parse_status = ParseStatus.PARSED
    contract.parse_warnings = parsed.warnings + [f"missing:{m}" for m in header.missing]
    contract.injection_flagged = scan.flagged
    contract.injection_risk = scan.risk_level
    contract.injection_findings = findings
    contract.uploaded_by = uploader.id
    db.flush()

    db.add(AuditLog(matter_id=matter_id, actor=uploader.id, event_type="FILE_INGESTED",
                    message=f"{'Registered' if created else 'Re-validated'} {contract.contract_ref}",
                    details={"sha256": validation.sha256, "pages": parsed.page_count}))
    if scan.flagged:
        db.add(AuditLog(matter_id=matter_id, actor="injection_guard", event_type="INJECTION_FLAGGED",
                        message=scan.summary(), details={"pages": pages, "risk": scan.risk_level}))
    checks.add(True, "Contract registered in matter " + matter_id,
               f"{contract.contract_ref} ({'new' if created else 'already existed, updated'}), id {contract.id[:8]}...")
    return contract


# ----------------------------------------------------------------------
# Security checks
# ----------------------------------------------------------------------
def security_checks(db: Session, users: dict[str, User], contract: Contract | None, checks: Checklist) -> None:
    reviewer, counsel, admin = users["reviewer.demo"], users["counsel.demo"], users["admin.demo"]

    try:
        assert_matter_access(db, reviewer, "MTR-001")
        ok_own = True
    except MatterAccessError:
        ok_own = False
    try:
        assert_matter_access(db, reviewer, "MTR-002")
        ok_other = False
    except MatterAccessError as exc:
        ok_other, msg = True, str(exc)
    checks.add(ok_own and ok_other, "Matter isolation: reviewer can open MTR-001 but not MTR-002",
               msg if ok_other else "reviewer was allowed into MTR-002!")

    try:
        assert_matter_access(db, admin, "MTR-002")
        checks.add(True, "Admin can open any matter")
    except MatterAccessError as exc:
        checks.add(False, "Admin can open any matter", str(exc))

    if contract is not None:
        try:
            assert_same_matter("MTR-002", contract)
            checks.add(False, "Cross-matter record use is blocked", "CTR-001 accepted under MTR-002!")
        except MatterAccessError as exc:
            checks.add(True, "Cross-matter record use is blocked", str(exc))

    try:
        require_role(reviewer, UserRole.COUNSEL)
        role_ok = False
    except MatterAccessError:
        role_ok = True
    try:
        require_role(counsel, UserRole.COUNSEL)
    except MatterAccessError:
        role_ok = False
    checks.add(role_ok, "Only COUNSEL can record a counsel decision")

    rejected = []
    for name, data in [("fake.pdf", b"hello, this is not a pdf"), ("malware.pdf", b"MZ\x90\x00binary"),
                       ("notes.docx", b"PK\x03\x04..."), ("empty.csv", b""),
                       ("bad.json", b"{not json"), ("../../etc/passwd.csv", b"a,b\n1,2")]:
        try:
            result = validate_upload(name, data)
            rejected.append(f"{name}->accepted as {result.safe_name}")
        except FileValidationError:
            rejected.append(f"{name}->rejected")
    traversal_safe = "../../etc/passwd.csv->accepted as passwd.csv" in rejected
    others_rejected = all(r.endswith("rejected") for r in rejected if "passwd" not in r)
    checks.add(others_rejected and traversal_safe, "Invalid uploads rejected; path traversal stripped",
               ", ".join(rejected))

    secret_line = mask_secrets("calling LLM with api_key=gsk_ABCDEFGHIJKLMNOPQRSTUVWX1234")
    checks.add("gsk_" not in secret_line, "Secrets masked in logs", secret_line)


# ----------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Create tables, seed demo data and run Step 2 checks.")
    parser.add_argument("--reset", action="store_true", help="Drop all tables first.")
    parser.add_argument("--use-sql", action="store_true", help="Create tables from schema.sql instead of the ORM.")
    parser.add_argument("--contract", type=Path, default=None, help="Contract PDF to check (default CTR-001).")
    parser.add_argument("--matter", default="MTR-001", help="Matter to register the contract in.")
    args = parser.parse_args()

    configure_logging()
    settings = get_settings()
    settings.ensure_directories()
    checks = Checklist()

    tables = apply_schema_sql(drop_first=args.reset) if args.use_sql else create_all_tables(drop_first=args.reset)
    expected = sorted(m.__tablename__ for m in ALL_MODELS)
    missing = sorted(set(expected) - set(tables))
    checks.add(not missing, f"Tables created via {'schema.sql' if args.use_sql else 'ORM'}",
               f"{len(expected)} expected, missing={missing or 'none'} | DB: {settings.database_url}")

    contract_path = args.contract or (settings.contracts_dir / DEFAULT_CONTRACT)

    with session_scope() as db:
        users = seed_users_and_matters(db)
        checks.add(True, "Seeded users and matters",
                   f"{len(users)} users, matters {[m['id'] for m in DEMO_MATTERS]}")

        docs, rules, problems = load_knowledge_documents(db)
        checks.add(docs > 0 and not problems, "Index manifest loaded into KnowledgeDocument / PlaybookRule",
                   f"{docs} document(s), {rules} rule(s)" + (f" | {problems}" if problems else ""))
        for r in db.scalars(select(PlaybookRule).order_by(PlaybookRule.rule_id)):
            print(f"  {r.rule_id:<20} {r.clause_type:<40} standard: {textwrap.shorten(r.standard_position, 60)}")

        contract = register_contract(db, args.matter, contract_path, users["reviewer.demo"], checks)
        security_checks(db, users, contract, checks)

    with session_scope() as db:
        counts = {m.__tablename__: db.scalar(select(func.count()).select_from(m)) for m in ALL_MODELS}
    print("\nRow counts:", {k: v for k, v in counts.items() if v})

    return 0 if checks.print() else 1


if __name__ == "__main__":
    raise SystemExit(main())
