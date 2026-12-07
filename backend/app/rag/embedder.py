"""
Fixed embedding model wrapper (BRD 15: "Use one fixed embedding model").

* Model: sentence-transformers/all-MiniLM-L6-v2 (384-dim) by default.
* Embeddings are L2-normalised, so cosine similarity = dot product and
  Chroma cosine distance maps cleanly to similarity = 1 - distance.
* The model is loaded once per process (lazy singleton).
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache

from app.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when the embedding model cannot be loaded or fails to encode."""


class Embedder:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer

                        logger.info("Loading embedding model %s on %s", self.model_name, self.device)
                        self._model = SentenceTransformer(self.model_name, device=self.device)
                    except Exception as exc:  # network, missing weights, bad name ...
                        raise EmbeddingError(
                            f"Could not load embedding model '{self.model_name}': {exc}"
                        ) from exc
        return self._model

    @property
    def dimension(self) -> int:
        model = self._load()
        getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        return int(getter())

    # ------------------------------------------------------------------
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise EmbeddingError("Cannot embed empty text.")
        model = self._load()
        try:
            vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"Embedding failed: {exc}") from exc
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingError("Query text is empty.")
        return self.embed_documents([text])[0]

    def info(self) -> dict[str, str | int]:
        return {"model_name": self.model_name, "dimension": self.dimension, "device": self.device}


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    settings = get_settings()
    return Embedder(model_name=settings.embedding_model_name, device=settings.embedding_device)
