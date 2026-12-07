"""
Shared FastAPI dependencies: identity, RBAC and matter isolation.

PROTOTYPE IDENTITY: the caller is identified by the `X-User` header (or a
`username` query parameter, handy for browser downloads). There are no passwords -
this MVP uses synthetic data and demo users only (see BRD 14: production RBAC is a
stretch feature). Every guard below is enforced server-side regardless of the UI.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from fastapi import Depends, Header, HTTPException, Path, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import MatterAccessError, assert_matter_access, validate_matter_id
from app.db.database import get_db
from app.db.models import Matter, User, UserRole, WorkflowRun
from app.workflow.graph import WorkflowRunner, get_runner


# ----------------------------------------------------------------------
# In-process job registry for background runs (start time -> first checkpoint gap)
# ----------------------------------------------------------------------
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


def set_job(run_id: str, **fields: Any) -> None:
    with _jobs_lock:
        _jobs.setdefault(run_id, {}).update(fields)


def get_job(run_id: str) -> dict[str, Any] | None:
    with _jobs_lock:
        job = _jobs.get(run_id)
        return dict(job) if job else None


def jobs_for_matter(matter_id: str) -> list[tuple[str, dict[str, Any]]]:
    with _jobs_lock:
        return [(rid, dict(j)) for rid, j in _jobs.items() if j.get("matter_id") == matter_id]


def get_current_user(
    x_user: str | None = Header(default=None, alias="X-User", description="Demo username, e.g. counsel.demo"),
    username: str | None = Query(default=None, description="Alternative to the X-User header"),
    db: Session = Depends(get_db),
) -> User:
    name = (x_user or username or "").strip()
    if not name:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing X-User header (e.g. 'reviewer.demo').")
    user = db.scalar(select(User).where(User.username == name))
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"Unknown or inactive user '{name}'.")
    return user


def require_roles(*roles: UserRole) -> Callable[[User], User]:
    """Dependency factory: `Depends(require_roles(UserRole.COUNSEL))`."""

    def checker(user: User = Depends(get_current_user)) -> User:
        if user.role not in roles:
            allowed = ", ".join(r.value for r in roles)
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Role {user.role.value} not permitted; requires {allowed}.")
        return user

    return checker


def matter_access(db: Session, user: User, matter_id: str) -> Matter:
    """Raise 403/404 unless `user` may open `matter_id`."""
    try:
        validate_matter_id(matter_id)
    except MatterAccessError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    if db.get(Matter, matter_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Matter {matter_id} not found.")
    try:
        return assert_matter_access(db, user, matter_id)
    except MatterAccessError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc


def get_matter(
    matter_id: str = Path(..., description="Matter id, e.g. MTR-001"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Matter:
    return matter_access(db, user, matter_id)


def resolve_run_matter(db: Session, runner: WorkflowRunner, run_id: str) -> str:
    """Matter of a run: from the WorkflowRun row, else from the checkpointed state."""
    run = db.get(WorkflowRun, run_id)
    if run is not None:
        return run.matter_id
    try:
        state = runner.get(run_id).state
    except Exception:  # noqa: BLE001 - unknown thread id
        state = {}
    matter_id = state.get("matter_id") or (get_job(run_id) or {}).get("matter_id")
    if not matter_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Run {run_id} not found.")
    return matter_id


def get_run_matter_checked(
    run_id: str = Path(..., min_length=8, max_length=64),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    runner: WorkflowRunner = Depends(get_runner),
) -> str:
    """Return the run's matter id after checking the caller may open that matter."""
    matter_id = resolve_run_matter(db, runner, run_id)
    matter_access(db, user, matter_id)
    return matter_id
