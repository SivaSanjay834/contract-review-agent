"""
Database engine, session factory and helpers (SQLAlchemy 2.x).

* SQLite by default (BRD 8); set DATABASE_URL to a postgresql+psycopg URL to switch.
* SQLite foreign keys are switched ON for every connection (they are off by default).
* `get_db()` is the FastAPI dependency; `session_scope()` is for scripts/nodes.
* Tables can be created from the ORM (`create_all_tables`) or from the
  documented DDL script (`apply_schema_sql`, BRD 11 "database script").
"""

from __future__ import annotations

import logging
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings

logger = logging.getLogger(__name__)

SCHEMA_SQL_PATH = Path(__file__).resolve().parent / "schema.sql"


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


def _make_engine(url: str) -> Engine:
    is_sqlite = url.startswith("sqlite")
    if is_sqlite and not url.endswith(":memory:"):
        db_file = Path(url.replace("sqlite:///", "", 1))
        db_file.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        url,
        echo=False,
        future=True,
        pool_pre_ping=not is_sqlite,
        connect_args={"check_same_thread": False} if is_sqlite else {},
    )

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_connection, _record) -> None:  # noqa: ANN001
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return engine


engine: Engine = _make_engine(get_settings().database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, class_=Session)


# ----------------------------------------------------------------------
# Session helpers
# ----------------------------------------------------------------------
def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency: one session per request, always closed."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope for scripts and graph nodes: commit on success, rollback on error."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


# ----------------------------------------------------------------------
# Schema management
# ----------------------------------------------------------------------
def create_all_tables(drop_first: bool = False) -> list[str]:
    """Create every table from the ORM models. Returns the table names."""
    from app.db import models  # noqa: F401  (registers all models on Base.metadata)

    if drop_first:
        Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    return table_names()


def apply_schema_sql(drop_first: bool = False, path: Path = SCHEMA_SQL_PATH) -> list[str]:
    """Create the tables by executing schema.sql (SQLite). Returns the table names."""
    if not get_settings().database_url.startswith("sqlite"):
        raise RuntimeError("schema.sql is written for SQLite. Use create_all_tables() for PostgreSQL.")
    if drop_first:
        from app.db import models  # noqa: F401
        Base.metadata.drop_all(bind=engine)

    script = path.read_text(encoding="utf-8")
    raw = engine.raw_connection()
    try:
        raw.executescript(script)  # sqlite3 connection API
        raw.commit()
    finally:
        raw.close()
    return table_names()


def table_names() -> list[str]:
    return sorted(inspect(engine).get_table_names())


def ping() -> bool:
    """True if the database answers a trivial query."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:  # pragma: no cover - diagnostic helper
        logger.error("Database ping failed: %s", exc)
        return False
