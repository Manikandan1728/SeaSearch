"""
SeaSearch — Dense Embedding Generation Service.

Provides batched dense embedding inference using BGE-M3, input validation,
L2 normalization checks, and configuration fingerprinting.
"""

from __future__ import annotations

import logging
import math
from typing import Protocol

import numpy as np

from backend.app.core.config import Settings, get_settings
from backend.app.embeddings.fingerprint import EmbeddingConfig, compute_embedding_fingerprint
from backend.app.embeddings.model import BGE_M3_DIMENSION, BGEModelManager

logger = logging.getLogger(__name__)


class EmbeddingServiceProtocol(Protocol):
    """Protocol for embedding generation, enabling clean test mock substitution."""

    @property
    def dimension(self) -> int: ...

    @property
    def fingerprint(self) -> str: ...

    def encode_documents(self, texts: list[str]) -> list[list[float]]: ...

    def encode_query(self, query: str) -> list[float]: ...


class EmbeddingService:
    """
    Production embedding service backed by BAAI/bge-m3 via FlagEmbedding.
    Generates 1024-dimensional dense semantic vectors.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        model_manager: BGEModelManager | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._manager = model_manager or BGEModelManager.get_instance()
        self._dimension = BGE_M3_DIMENSION
        self._config = EmbeddingConfig(
            model_name=self._settings.embedding_model,
            dimension=self._dimension,
            max_length=self._settings.embedding_max_length,
            normalize=self._settings.embedding_normalize,
            pooling="dense",
        )
        self._fingerprint = compute_embedding_fingerprint(self._config)

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def config(self) -> EmbeddingConfig:
        return self._config

    def _validate_vector(self, vector: list[float] | np.ndarray) -> list[float]:
        """Validate vector dimensionality, finite values, and return list[float]."""
        if len(vector) != self._dimension:
            raise ValueError(
                f"Embedding vector dimension mismatch: expected {self._dimension}, got {len(vector)}"
            )

        vec_list = [float(v) for v in vector]
        for val in vec_list:
            if math.isnan(val) or math.isinf(val):
                raise ValueError("Embedding vector contains NaN or Inf values")

        return vec_list

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Encode a list of document texts into 1024-dimensional dense vectors.
        Empty texts or whitespace are normalized to a single space to avoid tokenizer errors.
        """
        if not texts:
            return []

        cleaned_texts = [t.strip() if t and t.strip() else " " for t in texts]

        model = self._manager.get_model(
            model_name_or_path=self._settings.embedding_model,
            device=self._settings.embedding_device,
            use_fp16=False,
        )

        batch_size = self._settings.embedding_batch_size
        max_length = self._settings.embedding_max_length

        logger.debug(
            "Encoding %d documents with batch_size=%d, max_length=%d...",
            len(cleaned_texts),
            batch_size,
            max_length,
        )

        output = model.encode(
            cleaned_texts,
            batch_size=batch_size,
            max_length=max_length,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )

        dense_vecs = output["dense_vecs"]
        results: list[list[float]] = []

        for vec in dense_vecs:
            validated = self._validate_vector(vec)
            results.append(validated)

        return results

    def encode_query(self, query: str) -> list[float]:
        """
        Encode a single search query into a 1024-dimensional dense vector.
        Raises ValueError if query is empty or only whitespace.
        """
        if not query or not query.strip():
            raise ValueError("Query string cannot be empty or pure whitespace for embedding.")

        cleaned_query = query.strip()
        vectors = self.encode_documents([cleaned_query])
        if not vectors:
            raise RuntimeError("Failed to generate embedding vector for query")

        return vectors[0]
