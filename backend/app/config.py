"""
Central, typed configuration for the Contract Review & Obligation Management Agent.

* Values come from environment variables / the project-root ``.env`` file.
* Secrets use ``SecretStr`` so they never appear in repr(), logs or API output (BRD 7).
* BRD implementation boundaries (chunk size, overlap, top-3, max 3 playbooks)
  are enforced by validators, so a bad .env fails fast at startup.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/app/config.py -> parents[0]=app, [1]=backend, [2]=project root
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- Application -------------------------------------------------
    app_env: Literal["local", "test", "demo"] = "local"
    log_level: str = "INFO"

    # ---- Database ----------------------------------------------------
    database_url: str = "sqlite:///./data/contract_review.db"

    # ---- Data folders ------------------------------------------------
    playbook_dir: Path = Path("data/playbooks")
    contracts_dir: Path = Path("data/contracts")
    upload_dir: Path = Path("data/uploads")
    vector_store_dir: Path = Path("data/vector_store")

    # ---- RAG ---------------------------------------------------------
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    chroma_collection: str = "approved_playbooks"

    chunk_size: int = Field(default=700, ge=500, le=800)
    chunk_overlap: int = Field(default=80, ge=50, le=100)

    top_k: int = 3
    relevance_threshold: float = Field(default=0.40, ge=0.0, le=1.0)
    max_playbooks: int = Field(default=3, ge=1, le=3)

    # ---- LLM ---------------------------------------------------------
    llm_provider: Literal["groq", "ollama"] = "groq"
    llm_model: str = "llama-3.3-70b-versatile"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    llm_timeout_seconds: int = Field(default=30, ge=5, le=120)
    groq_api_key: SecretStr | None = None

    # ---- Upload security ---------------------------------------------
    max_upload_mb: int = Field(default=10, ge=1, le=50)
    allowed_extensions: str = "pdf,csv,json"

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------
    @field_validator("top_k")
    @classmethod
    def _top_k_fixed(cls, v: int) -> int:
        if v != 3:
            raise ValueError("TOP_K is fixed at 3 by the BRD (section 15).")
        return v

    @field_validator("playbook_dir", "contracts_dir", "upload_dir", "vector_store_dir")
    @classmethod
    def _resolve_path(cls, v: Path) -> Path:
        p = Path(v)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @field_validator("database_url")
    @classmethod
    def _resolve_sqlite_path(cls, v: str) -> str:
        prefix = "sqlite:///"
        if v.startswith(prefix) and not v.startswith("sqlite:////"):
            rel = v[len(prefix):]
            if rel and rel != ":memory:":
                return prefix + str((PROJECT_ROOT / rel).resolve())
        return v

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        return self

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @property
    def allowed_extension_set(self) -> set[str]:
        return {e.strip().lower().lstrip(".") for e in self.allowed_extensions.split(",") if e.strip()}

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create the data folders if they do not exist yet."""
        for d in (self.playbook_dir, self.contracts_dir, self.upload_dir, self.vector_store_dir):
            d.mkdir(parents=True, exist_ok=True)

    def safe_snapshot(self) -> dict[str, Any]:
        """
        Model / embedding / RAG configuration that is safe to persist with a
        WorkflowRun and show in the UI. Contains NO secrets (BRD 5, 7).
        """
        return {
            "embedding_model_name": self.embedding_model_name,
            "vector_store": "chromadb",
            "chroma_collection": self.chroma_collection,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "relevance_threshold": self.relevance_threshold,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "llm_temperature": self.llm_temperature,
            "llm_api_key_configured": bool(
                self.groq_api_key and self.groq_api_key.get_secret_value().strip()
                and self.groq_api_key.get_secret_value() != "replace-with-your-key"
            ),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings instance. Call ``get_settings.cache_clear()`` in tests."""
    return Settings()
