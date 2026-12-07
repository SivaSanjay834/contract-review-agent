"""
FastAPI application entry point.

Run from the project root (venv active):
    uvicorn app.main:app --app-dir backend --reload --port 8000

Then open:
    http://127.0.0.1:8000/docs        interactive API (Swagger) - send header  X-User: counsel.demo
    http://127.0.0.1:8000/            frontend (Step 5), served from ./frontend if present
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_matters import router as matters_router
from app.api.routes_playbooks import router as playbooks_router
from app.api.routes_playbooks import system_health
from app.api.routes_runs import router as runs_router
from app.config import PROJECT_ROOT, get_settings
from app.core.logging import configure_logging, mask_secrets
from app.core.security import FileValidationError, MatterAccessError
from app.db.database import create_all_tables, session_scope
from app.db.models import AuditLog, WorkflowRun, WorkflowStatus

logger = logging.getLogger(__name__)

FRONTEND_DIR = PROJECT_ROOT / "frontend"
API_PREFIX = "/api"
ALLOWED_ORIGINS = [
    "http://localhost:8000", "http://127.0.0.1:8000",
    "http://localhost:5173", "http://127.0.0.1:5173",   # Vite dev server, if a React UI is used
    "http://localhost:5500", "http://127.0.0.1:5500",   # VS Code Live Server
]


def recover_interrupted_runs() -> int:
    """
    A run whose worker thread died with a previous server process would stay RUNNING
    forever. Mark such runs MANUAL_REVIEW (BRD 10 reliability). Runs paused at
    Counsel Review (AWAITING_REVIEW) are checkpointed and stay resumable.
    """
    from sqlalchemy import select

    count = 0
    with session_scope() as db:
        stale = db.scalars(select(WorkflowRun).where(
            WorkflowRun.status.in_([WorkflowStatus.RUNNING, WorkflowStatus.PENDING]))).all()
        for run in stale:
            run.status = WorkflowStatus.MANUAL_REVIEW
            run.error_message = (f"[SERVER_RESTART] Processing was interrupted at node "
                                 f"'{run.current_node or 'unknown'}' by a server restart. Start a new run.")
            db.add(AuditLog(workflow_run_id=run.id, matter_id=run.matter_id, actor="system",
                            event_type="MANUAL_REVIEW_REQUIRED", node_name=run.current_node,
                            message=run.error_message))
            count += 1
    return count


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_logging()
    settings = get_settings()
    settings.ensure_directories()
    create_all_tables(drop_first=False)  # idempotent; never drops data
    recovered = recover_interrupted_runs()
    if recovered:
        logger.warning("Marked %d interrupted run(s) as MANUAL_REVIEW after restart.", recovered)
    logger.info("API ready | LLM %s/%s | embeddings %s", settings.llm_provider, settings.llm_model,
                settings.embedding_model_name)
    yield
    from app.workflow import graph as graph_module
    if graph_module._runner is not None:  # close the checkpoint DB connection cleanly
        graph_module._runner.close()


app = FastAPI(
    title="Contract Review & Obligation Management Agent",
    version="1.0.0",
    description=(
        "Evidence-grounded, human-controlled contract review (RAG + 8-node LangGraph). "
        "Identify yourself with the `X-User` header: `reviewer.demo`, `counsel.demo` or `admin.demo`. "
        "Synthetic data only."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-User"],
)


# ----------------------------------------------------------------------
# Error handlers: user-safe messages, secrets masked, never a raw traceback
# ----------------------------------------------------------------------
@app.exception_handler(FileValidationError)
async def _file_error(_req: Request, exc: FileValidationError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(MatterAccessError)
async def _access_error(_req: Request, exc: MatterAccessError) -> JSONResponse:
    return JSONResponse(status_code=403, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def _unexpected(_req: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled API error")
    return JSONResponse(status_code=500, content={"detail": mask_secrets(f"Internal error: {type(exc).__name__}")})


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------
@app.get(f"{API_PREFIX}/health", tags=["knowledge & system"])
def health() -> dict[str, Any]:
    return system_health()


app.include_router(matters_router, prefix=API_PREFIX)
app.include_router(runs_router, prefix=API_PREFIX)
app.include_router(playbooks_router, prefix=API_PREFIX)

# Static frontend LAST so /api/* always wins.
if FRONTEND_DIR.is_dir() and (FRONTEND_DIR / "index.html").is_file():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
else:
    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {"message": "Contract Review Agent API is running. Frontend not built yet - see /docs.",
                "docs": "/docs", "health": f"{API_PREFIX}/health"}
