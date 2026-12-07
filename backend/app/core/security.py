"""
Security guards (BRD 7, 10, 13).

File validation:
  * extension allow-list (pdf, csv, json), size limits, empty-file check
  * content sniffing: a ".pdf" must start with %PDF-, CSV/JSON must be UTF-8 text,
    JSON must parse, binary/executable signatures are rejected
  * safe file names and path-traversal protection for stored uploads

Matter isolation / least privilege:
  * matter id format check
  * `assert_matter_access` - user must be active and granted the matter (ADMIN excepted)
  * `assert_same_matter` - every record used in a run must belong to that run's matter
  * `assert_declared_matter` - a structured file that declares another matter is rejected
  * `require_role` - e.g. only COUNSEL may record a counsel decision
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Matter, MatterAccess, MatterStatus, User, UserRole

_MATTER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,39}$")
_RESERVED_MATTER_IDS = {"GLOBAL"}

# Leading bytes of formats we never accept, even if renamed.
_FORBIDDEN_SIGNATURES: dict[bytes, str] = {
    b"MZ": "Windows executable",
    b"\x7fELF": "Linux executable",
    b"PK\x03\x04": "ZIP/Office archive",
    b"\xd0\xcf\x11\xe0": "legacy Office document",
    b"#!": "script",
}


class FileValidationError(ValueError):
    """Upload rejected. The message is safe to show to the user."""


class MatterAccessError(PermissionError):
    """Access to a matter (or a record of another matter) was denied."""


class FileValidationResult(BaseModel):
    original_name: str
    safe_name: str
    extension: str
    size_bytes: int
    sha256: str


# ----------------------------------------------------------------------
# File validation
# ----------------------------------------------------------------------
def sanitize_filename(name: str, max_length: int = 120) -> str:
    """Strip directories, control chars and unsafe characters from a file name."""
    name = unicodedata.normalize("NFKC", name or "")
    name = name.replace("\\", "/").split("/")[-1]           # drop any directory part
    name = re.sub(r"[^A-Za-z0-9._\- ]+", "_", name).strip(" .")
    name = re.sub(r"\s+", "_", name)
    if not name:
        raise FileValidationError("File name is empty or invalid.")
    stem, dot, ext = name.rpartition(".")
    if dot and len(name) > max_length:
        name = stem[: max_length - len(ext) - 1] + "." + ext
    return name[:max_length]


def _sniff_content(extension: str, content: bytes) -> None:
    for signature, label in _FORBIDDEN_SIGNATURES.items():
        if content.startswith(signature):
            raise FileValidationError(f"File content looks like a {label}; only PDF, CSV or JSON are accepted.")

    if extension == "pdf":
        if not content.lstrip()[:5] == b"%PDF-":
            raise FileValidationError("File has a .pdf extension but is not a PDF document.")
        return

    # CSV / JSON must be UTF-8 text without NUL bytes.
    if b"\x00" in content[:4096]:
        raise FileValidationError(f"The .{extension} file contains binary data.")
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise FileValidationError(f"The .{extension} file is not valid UTF-8 text.") from exc

    if extension == "json":
        try:
            json.loads(decoded)
        except json.JSONDecodeError as exc:
            raise FileValidationError(f"Invalid JSON: {exc.msg} (line {exc.lineno}).") from exc
    elif extension == "csv":
        if decoded.lstrip().startswith(("{", "[")):
            raise FileValidationError("File has a .csv extension but contains JSON.")
        lines = [ln for ln in decoded.splitlines() if ln.strip()]
        if not lines or "," not in lines[0]:
            raise FileValidationError("CSV header row must contain comma-separated column names.")


def validate_upload(filename: str, content: bytes) -> FileValidationResult:
    """Validate an uploaded file. Raises FileValidationError with a user-safe message."""
    settings = get_settings()
    if not filename:
        raise FileValidationError("No file name supplied.")

    safe_name = sanitize_filename(filename)
    extension = Path(safe_name).suffix.lower().lstrip(".")
    if extension not in settings.allowed_extension_set:
        allowed = ", ".join(sorted(settings.allowed_extension_set))
        raise FileValidationError(f"Unsupported file type '.{extension or '?'}'. Allowed: {allowed}.")

    size = len(content or b"")
    if size == 0:
        raise FileValidationError("The file is empty.")
    if size > settings.max_upload_bytes:
        raise FileValidationError(
            f"File is {size / 1_048_576:.1f} MB; the limit is {settings.max_upload_mb} MB."
        )

    _sniff_content(extension, content)

    return FileValidationResult(
        original_name=filename,
        safe_name=safe_name,
        extension=extension,
        size_bytes=size,
        sha256=hashlib.sha256(content).hexdigest(),
    )


def validate_file_on_disk(path: str | Path) -> tuple[FileValidationResult, bytes]:
    """Validate a file that is already on disk (seed data, demo contracts)."""
    path = Path(path)
    if not path.is_file():
        raise FileValidationError(f"File not found: {path.name}")
    content = path.read_bytes()
    return validate_upload(path.name, content), content


def ensure_path_within(base: Path, candidate: Path) -> Path:
    """Resolve `candidate` and make sure it stays inside `base` (no path traversal)."""
    base_resolved = base.resolve()
    resolved = candidate.resolve()
    if resolved != base_resolved and base_resolved not in resolved.parents:
        raise FileValidationError("Resolved file path escapes the allowed directory.")
    return resolved


def store_upload(matter_id: str, validation: FileValidationResult, content: bytes) -> Path:
    """Save a validated upload under UPLOAD_DIR/<matter_id>/<sha8>_<safe_name>."""
    validate_matter_id(matter_id)
    settings = get_settings()
    matter_dir = ensure_path_within(settings.upload_dir, settings.upload_dir / matter_id)
    matter_dir.mkdir(parents=True, exist_ok=True)
    target = ensure_path_within(matter_dir, matter_dir / f"{validation.sha256[:8]}_{validation.safe_name}")
    target.write_bytes(content)
    return target


# ----------------------------------------------------------------------
# Matter isolation and roles
# ----------------------------------------------------------------------
def validate_matter_id(matter_id: str) -> str:
    if not isinstance(matter_id, str) or not _MATTER_ID_RE.match(matter_id):
        raise MatterAccessError(f"Invalid matter id '{matter_id}'.")
    if matter_id.upper() in _RESERVED_MATTER_IDS:
        raise MatterAccessError(f"'{matter_id}' is a reserved scope, not a matter.")
    return matter_id


def assert_matter_access(db: Session, user: User | None, matter_id: str, allow_closed: bool = False) -> Matter:
    """
    Return the Matter if `user` may access it, otherwise raise MatterAccessError.
    ADMIN users may access every matter; everyone else needs a MatterAccess grant.
    """
    validate_matter_id(matter_id)
    if user is None or not user.is_active:
        raise MatterAccessError("User is unknown or inactive.")

    matter = db.get(Matter, matter_id)
    if matter is None:
        raise MatterAccessError(f"Matter {matter_id} does not exist.")
    if matter.status == MatterStatus.CLOSED and not allow_closed:
        raise MatterAccessError(f"Matter {matter_id} is closed.")

    if user.role == UserRole.ADMIN:
        return matter

    grant = db.scalar(
        select(MatterAccess).where(MatterAccess.user_id == user.id, MatterAccess.matter_id == matter_id)
    )
    if grant is None:
        raise MatterAccessError(f"User '{user.username}' has no access to matter {matter_id}.")
    return matter


def assert_same_matter(expected_matter_id: str, *records: Any) -> None:
    """Raise if any record (ORM object or dict with 'matter_id') belongs to another matter."""
    for record in records:
        if record is None:
            continue
        actual = record.get("matter_id") if isinstance(record, dict) else getattr(record, "matter_id", None)
        if actual is not None and actual != expected_matter_id:
            name = type(record).__name__
            raise MatterAccessError(
                f"Matter isolation violation: {name} belongs to {actual}, not {expected_matter_id}."
            )


def assert_declared_matter(declared_matter_id: str | None, expected_matter_id: str) -> None:
    """A structured file that declares a matter id must match the matter it is uploaded to."""
    if declared_matter_id and declared_matter_id.strip() and declared_matter_id.strip() != expected_matter_id:
        raise MatterAccessError(
            f"File declares matter {declared_matter_id.strip()} but was uploaded to {expected_matter_id}."
        )


def require_role(user: User | None, *roles: UserRole) -> User:
    """Raise unless `user` is active and has one of `roles`."""
    if user is None or not user.is_active:
        raise MatterAccessError("User is unknown or inactive.")
    if user.role not in roles:
        allowed = ", ".join(r.value for r in roles)
        raise MatterAccessError(f"Role {user.role.value} is not permitted; requires {allowed}.")
    return user


def scoped(stmt, model, matter_id: str):  # noqa: ANN001
    """Add `WHERE model.matter_id = :matter_id` to a select() statement."""
    validate_matter_id(matter_id)
    return stmt.where(model.matter_id == matter_id)
