"""
Matter and contract-file endpoints.

GET  /api/me                                  current demo user and their matters
GET  /api/matters                             matters the caller can access
GET  /api/matters/{matter_id}                 one matter with counts
GET  /api/matters/{matter_id}/files           contract files available to run (samples + uploads)
POST /api/matters/{matter_id}/files           upload a PDF/CSV/JSON (validated, stored per matter)
GET  /api/matters/{matter_id}/contracts       contracts already ingested in the matter

Files are only ever resolved inside data/contracts/<matter>/ or data/uploads/<matter>/,
so one matter can never reference another matter's files (matter isolation).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_matter
from app.config import get_settings
from app.core.security import FileValidationError, ensure_path_within, sanitize_filename, store_upload, validate_upload
from app.db.database import get_db
from app.db.models import AuditLog, Contract, Matter, MatterAccess, User, UserRole, WorkflowRun

router = APIRouter(tags=["matters"])

READ_CHUNK = 1024 * 1024


# ----------------------------------------------------------------------
# File helpers (also used by routes_runs)
# ----------------------------------------------------------------------
def matter_file_dirs(matter_id: str) -> dict[str, Path]:
    settings = get_settings()
    return {
        "sample": settings.contracts_dir / matter_id,
        "upload": settings.upload_dir / matter_id,
    }


def list_matter_files(matter_id: str) -> list[dict[str, Any]]:
    allowed = get_settings().allowed_extension_set
    files: list[dict[str, Any]] = []
    for source, directory in matter_file_dirs(matter_id).items():
        if not directory.is_dir():
            continue
        for p in sorted(directory.iterdir()):
            if p.is_file() and p.suffix.lower().lstrip(".") in allowed:
                stat = p.stat()
                files.append({
                    "file_name": p.name,
                    "source": source,
                    "file_type": p.suffix.lower().lstrip("."),
                    "size_bytes": stat.st_size,
                    "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
                })
    return files


def resolve_matter_file(matter_id: str, file_name: str) -> Path:
    """Find `file_name` in the matter's sample or upload folder (never outside them)."""
    safe = sanitize_filename(file_name)
    for directory in matter_file_dirs(matter_id).values():
        candidate = directory / safe
        if candidate.is_file():
            return ensure_path_within(directory, candidate)
    raise HTTPException(status.HTTP_404_NOT_FOUND, f"File '{safe}' not found in matter {matter_id}.")


def _matter_dict(db: Session, matter: Matter) -> dict[str, Any]:
    return {
        "id": matter.id,
        "name": matter.name,
        "client_name": matter.client_name,
        "description": matter.description,
        "status": matter.status.value,
        "created_at": matter.created_at.isoformat() if matter.created_at else None,
        "contract_count": db.scalar(select(func.count()).select_from(Contract).where(Contract.matter_id == matter.id)),
        "run_count": db.scalar(select(func.count()).select_from(WorkflowRun).where(WorkflowRun.matter_id == matter.id)),
    }


# ----------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------
@router.get("/me")
def me(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    if user.role == UserRole.ADMIN:
        matters = [m.id for m in db.scalars(select(Matter).order_by(Matter.id))]
    else:
        matters = [a.matter_id for a in db.scalars(select(MatterAccess).where(MatterAccess.user_id == user.id))]
    return {"id": user.id, "username": user.username, "full_name": user.full_name,
            "role": user.role.value, "matters": sorted(matters)}


@router.get("/users")
def list_users(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    """Demo user picker for the UI (synthetic users only; no secrets)."""
    return [{"username": u.username, "full_name": u.full_name, "role": u.role.value}
            for u in db.scalars(select(User).where(User.is_active.is_(True)).order_by(User.username))]


@router.get("/matters")
def list_matters(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    if user.role == UserRole.ADMIN:
        matters = db.scalars(select(Matter).order_by(Matter.id)).all()
    else:
        matters = db.scalars(
            select(Matter).join(MatterAccess, MatterAccess.matter_id == Matter.id)
            .where(MatterAccess.user_id == user.id).order_by(Matter.id)
        ).all()
    return [_matter_dict(db, m) for m in matters]


@router.get("/matters/{matter_id}")
def get_matter_details(matter: Matter = Depends(get_matter), db: Session = Depends(get_db)) -> dict[str, Any]:
    return _matter_dict(db, matter)


@router.get("/matters/{matter_id}/files")
def get_matter_files(matter: Matter = Depends(get_matter)) -> list[dict[str, Any]]:
    return list_matter_files(matter.id)


@router.post("/matters/{matter_id}/files", status_code=status.HTTP_201_CREATED)
async def upload_contract_file(
    file: UploadFile = File(..., description="Text-based PDF, CSV or JSON contract"),
    matter: Matter = Depends(get_matter),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    settings = get_settings()
    # Read with a hard cap so an oversized upload never fills memory.
    chunks, total = [], 0
    while chunk := await file.read(READ_CHUNK):
        total += len(chunk)
        if total > settings.max_upload_bytes:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                f"File exceeds the {settings.max_upload_mb} MB limit.")
        chunks.append(chunk)
    content = b"".join(chunks)

    try:
        validation = validate_upload(file.filename or "", content)
    except FileValidationError as exc:
        db.add(AuditLog(matter_id=matter.id, actor=user.id, event_type="UPLOAD_REJECTED",
                        message=str(exc), details={"file": file.filename}))
        db.commit()
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    stored = store_upload(matter.id, validation, content)
    db.add(AuditLog(matter_id=matter.id, actor=user.id, event_type="FILE_UPLOADED",
                    message=f"Uploaded {stored.name}",
                    details={"sha256": validation.sha256, "size": validation.size_bytes}))
    db.commit()
    return {
        "file_name": stored.name,
        "source": "upload",
        "file_type": validation.extension,
        "size_bytes": validation.size_bytes,
        "sha256": validation.sha256,
        "matter_id": matter.id,
    }


@router.get("/matters/{matter_id}/contracts")
def list_contracts(matter: Matter = Depends(get_matter), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = db.scalars(select(Contract).where(Contract.matter_id == matter.id).order_by(Contract.uploaded_at.desc()))
    return [{
        "id": c.id,
        "contract_ref": c.contract_ref,
        "title": c.title,
        "source_file": c.source_file,
        "file_type": c.file_type,
        "page_count": c.page_count,
        "parties": c.parties,
        "effective_date": c.effective_date.isoformat() if c.effective_date else None,
        "parse_status": c.parse_status.value,
        "parse_warnings": c.parse_warnings,
        "injection_flagged": c.injection_flagged,
        "injection_risk": c.injection_risk,
        "injection_finding_count": len(c.injection_findings or []),
        "uploaded_at": c.uploaded_at.isoformat() if c.uploaded_at else None,
    } for c in rows]
