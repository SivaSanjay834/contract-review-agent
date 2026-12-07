"""
ChromaDB vector store (BRD 15: "one vector store").

* Persistent local client under VECTOR_STORE_DIR.
* Cosine space; embeddings are supplied by our own fixed Embedder (Chroma's
  default embedding function is never used).
* The collection records which embedding model built it. Querying with a
  different model raises an error instead of returning meaningless results.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import get_settings

logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Raised for any vector-store read/write failure."""


class VectorStore:
    def __init__(self, persist_dir: str, collection_name: str, embedding_model: str) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        try:
            self._client = chromadb.PersistentClient(
                path=persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
            )
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine", "embedding_model": embedding_model},
                embedding_function=None,
            )
        except Exception as exc:
            raise VectorStoreError(f"Could not open ChromaDB at '{persist_dir}': {exc}") from exc
        self._check_model_consistency()

    # ------------------------------------------------------------------
    def _check_model_consistency(self) -> None:
        stored = (self._collection.metadata or {}).get("embedding_model")
        if stored and stored != self.embedding_model:
            raise VectorStoreError(
                f"Collection '{self.collection_name}' was built with '{stored}' but the configured "
                f"model is '{self.embedding_model}'. Rebuild the index with --reset."
            )

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------
    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not (len(ids) == len(embeddings) == len(documents) == len(metadatas)):
            raise VectorStoreError("ids, embeddings, documents and metadatas must have equal length.")
        if not ids:
            return
        try:
            self._collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
        except Exception as exc:
            raise VectorStoreError(f"Upsert failed: {exc}") from exc

    def delete_playbook(self, playbook_id: str) -> int:
        """Remove every chunk (all versions) of one playbook. Returns the number removed."""
        try:
            existing = self._collection.get(where={"playbook_id": playbook_id}, include=[])
            ids = existing.get("ids", []) or []
            if ids:
                self._collection.delete(ids=ids)
            return len(ids)
        except Exception as exc:
            raise VectorStoreError(f"Delete failed for {playbook_id}: {exc}") from exc

    def reset(self) -> None:
        """Drop and recreate the collection (used by build_index.py --reset)."""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass  # collection did not exist
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": self.embedding_model},
            embedding_function=None,
        )

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------
    def count(self) -> int:
        return self._collection.count()

    def list_playbooks(self) -> list[dict[str, Any]]:
        """Distinct playbooks in the index with their version and chunk counts."""
        data = self._collection.get(include=["metadatas"])
        summary: dict[str, dict[str, Any]] = {}
        for meta in data.get("metadatas", []) or []:
            key = f"{meta.get('playbook_id')}::{meta.get('version')}"
            entry = summary.setdefault(
                key,
                {
                    "playbook_id": meta.get("playbook_id"),
                    "version": meta.get("version"),
                    "title": meta.get("playbook_title"),
                    "matter_id": meta.get("matter_id"),
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1
        return sorted(summary.values(), key=lambda e: (e["playbook_id"], e["version"]))

    def query(
        self,
        query_embedding: list[float],
        n_results: int,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return up to n_results hits as dicts:
        {chunk_id, text, metadata, distance, similarity}
        similarity = 1 - cosine distance (embeddings are normalised).
        """
        total = self.count()
        if total == 0:
            return []
        try:
            result = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(n_results, total),
                where=where or None,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Query failed: {exc}") from exc

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "text": doc,
                    "metadata": dict(meta or {}),
                    "distance": float(dist),
                    "similarity": round(similarity, 4),
                }
            )
        return hits


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    settings = get_settings()
    settings.vector_store_dir.mkdir(parents=True, exist_ok=True)
    return VectorStore(
        persist_dir=str(settings.vector_store_dir),
        collection_name=settings.chroma_collection,
        embedding_model=settings.embedding_model_name,
    )
