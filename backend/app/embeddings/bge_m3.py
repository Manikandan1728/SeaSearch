"""
backend/app/embeddings/bge_m3.py — BGE-M3 Production Embedding Provider Boundary.

Strictly guarded fail-closed boundary for FlagEmbedding / BGE-M3.
Must NEVER load model weights, download from HuggingFace, or execute real inference
unless `real_embedding_enabled` is explicitly set to True in application settings.
In offline test environments, attempts to run this provider will immediately fail closed.
Uses a process-wide thread-safe singleton (BGEModelManager) so model weights are
instantiated exactly once and reused across query embeddings and document indexing.

Includes InferenceScheduler:
- Concurrency limit = 1 on CPU inference forward pass.
- Priority scheduling: Interactive queries preempt pending background indexing batches.
- Chunked document processing so background indexing yields to incoming queries.
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import math
import threading
from typing import Any
import numpy as np

from backend.app.core.config import Settings
from backend.app.embeddings.base import EmbeddingProfile, IEmbeddingProvider
from backend.app.embeddings.model import BGE_M3_DIMENSION, BGEModelManager, resolve_model_path

logger = logging.getLogger(__name__)


class InferenceScheduler:
    """
    Coordinates CPU inference concurrency between interactive queries and background indexing.
    Enforces concurrency = 1 on PyTorch forward pass, prioritizing interactive queries over
    background document batches to maintain sub-second search response times.
    """

    _instance: InferenceScheduler | None = None
    _init_lock = threading.Lock()

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._active_inference = False
        self._waiting_queries = 0

    @classmethod
    def get_instance(cls) -> InferenceScheduler:
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @contextmanager
    def query_scope(self):
        """High-priority inference scope for interactive user search queries."""
        with self._cond:
            self._waiting_queries += 1
            while self._active_inference:
                self._cond.wait()
            self._waiting_queries -= 1
            self._active_inference = True
        try:
            yield
        finally:
            with self._cond:
                self._active_inference = False
                self._cond.notify_all()

    @contextmanager
    def document_batch_scope(self):
        """Normal priority inference scope for background indexing batches."""
        with self._cond:
            while self._active_inference or self._waiting_queries > 0:
                self._cond.wait()
            self._active_inference = True
        try:
            yield
        finally:
            with self._cond:
                self._active_inference = False
                self._cond.notify_all()


class BgeM3EmbeddingProvider(IEmbeddingProvider):
    """
    Production BGE-M3 embedding provider wrapper.
    Guarded by explicit runtime settings to prevent accidental model downloads or weight loads.
    Reuses singleton model instance from BGEModelManager across query embedding and indexing.
    Enforces priority concurrency through InferenceScheduler.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._dimension = BGE_M3_DIMENSION  # 1024
        self._model_version = "bge_m3"
        self._profile = EmbeddingProfile(
            name="bge-m3",
            model_version=self._model_version,
            dimension=self._dimension,
            metric="cosine",
        )
        self._model: Any = None
        self._manager = BGEModelManager.get_instance()
        self._scheduler = InferenceScheduler.get_instance()

        # Fail-closed guard: check if real embedding inference is authorized
        self._real_enabled = getattr(settings, "real_embedding_enabled", False)

    def _ensure_model_loaded(self) -> None:
        if not self._real_enabled:
            raise RuntimeError(
                "Real BGE-M3 embedding inference is disabled in this environment. "
                "Set REAL_EMBEDDING_ENABLED=true and ensure network/weights are available to proceed."
            )
        if self._model is None:
            # Enforce CPU thread budgeting to avoid CPU thrashing / event-loop starvation
            if self._settings.embedding_device == "cpu":
                try:
                    import torch
                    if torch.get_num_threads() > 4:
                        torch.set_num_threads(4)
                except Exception:
                    pass

            target_path_or_id = self._settings.embedding_model or "BAAI/bge-m3"
            logger.info("Accessing shared BGE-M3 model for target '%s' on device '%s'...", target_path_or_id, self._settings.embedding_device)
            self._model = self._manager.get_model(
                model_name_or_path=target_path_or_id,
                device=self._settings.embedding_device,
                use_fp16=self._settings.embedding_device == "cuda",
            )

    def profile_info(self) -> EmbeddingProfile:
        return self._profile

    def is_ready(self) -> bool:
        """Check if the shared model weights are already loaded into memory."""
        return self._manager.is_loaded

    def ensure_ready_async(self) -> None:
        """Asynchronously trigger model loading in background thread if not already loaded."""
        if not self._real_enabled:
            return
        if not self._manager.is_loaded:
            t = threading.Thread(
                target=self._ensure_model_loaded,
                name="BGE-M3-Warmup",
                daemon=True,
            )
            t.start()

    def _encode_internal(self, texts: list[str]) -> list[list[float]]:
        """Execute internal model forward pass on pre-sanitized texts with normalization."""
        output = self._model.encode(
            texts,
            batch_size=len(texts),
            max_length=self._settings.embedding_max_length,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )

        dense = output["dense_vecs"]
        results: list[list[float]] = []

        for vec in dense:
            arr = np.asarray(vec, dtype=np.float32)
            if len(arr) != self._dimension:
                raise ValueError(
                    f"Vector dimension mismatch: expected {self._dimension}, got {len(arr)}"
                )

            # L2 normalize
            norm = np.linalg.norm(arr)
            if norm > 0:
                arr = arr / norm
            else:
                arr = np.zeros(self._dimension, dtype=np.float32)

            # Check for NaN / Inf
            if np.isnan(arr).any() or np.isinf(arr).any():
                raise ValueError("Embedding vector contains NaN or Inf values")

            results.append(arr.tolist())

        return results

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        self._ensure_model_loaded()

        # Sanitize whitespace / empty strings
        cleaned_texts = [t.strip() if t and t.strip() else " " for t in texts]

        # Chunk documents into small batches, acquiring document_batch_scope per chunk
        # to allow waiting interactive search queries to interleave with high priority
        batch_size = max(1, min(self._settings.embedding_batch_size, 16))
        results: list[list[float]] = []

        for i in range(0, len(cleaned_texts), batch_size):
            chunk = cleaned_texts[i : i + batch_size]
            with self._scheduler.document_batch_scope():
                chunk_embeddings = self._encode_internal(chunk)
                results.extend(chunk_embeddings)

        return results

    def embed_query(self, text: str) -> list[float]:
        if not text or not text.strip():
            return [0.0] * self._dimension

        self._ensure_model_loaded()

        # Interactive query scope: jumps ahead of pending background indexing chunks
        with self._scheduler.query_scope():
            docs = self._encode_internal([text.strip()])
            return docs[0] if docs else [0.0] * self._dimension
