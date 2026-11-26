"""
Tests for EmbeddingService logic, validation, and error handling.
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.app.core.config import Settings
from backend.app.embeddings.model import BGE_M3_DIMENSION
from backend.app.embeddings.service import EmbeddingService


class FakeModelManager:
    """Mock manager that returns deterministic vectors without loading PyTorch weights."""

    def __init__(self, output_dimension: int = BGE_M3_DIMENSION, inject_nan: bool = False):
        self.dimension = output_dimension
        self.inject_nan = inject_nan

    def get_model(self, *args, **kwargs):
        class _FakeModel:
            dimension = self.dimension
            inject_nan = self.inject_nan

            def encode(self, texts, **kwargs):
                vecs = []
                for idx, t in enumerate(texts):
                    # Deterministic normalized vector based on string hash
                    seed = hash(t) % 10000 + idx
                    rng = np.random.RandomState(abs(seed))
                    v = rng.randn(self.dimension).astype(np.float32)
                    norm = np.linalg.norm(v)
                    if norm > 0:
                        v = v / norm
                    if self.inject_nan:
                        v[0] = float("nan")
                    vecs.append(v)
                return {"dense_vecs": np.array(vecs)}

        return _FakeModel()


def test_embedding_service_empty_documents():
    service = EmbeddingService(settings=Settings(), model_manager=FakeModelManager())
    assert service.encode_documents([]) == []


def test_embedding_service_dimension_and_norm():
    service = EmbeddingService(settings=Settings(), model_manager=FakeModelManager())
    vectors = service.encode_documents(["First document", "Second document"])
    assert len(vectors) == 2
    for vec in vectors:
        assert len(vec) == 1024
        norm = sum(x * x for x in vec) ** 0.5
        assert abs(norm - 1.0) < 1e-4


def test_embedding_service_encode_query():
    service = EmbeddingService(settings=Settings(), model_manager=FakeModelManager())
    vec = service.encode_query("search query")
    assert len(vec) == 1024
    assert abs(sum(x * x for x in vec) ** 0.5 - 1.0) < 1e-4


def test_embedding_service_empty_query_rejected():
    service = EmbeddingService(settings=Settings(), model_manager=FakeModelManager())
    with pytest.raises(ValueError, match="empty or pure whitespace"):
        service.encode_query("")
    with pytest.raises(ValueError, match="empty or pure whitespace"):
        service.encode_query("   \n\t  ")


def test_embedding_service_nan_detection():
    service = EmbeddingService(settings=Settings(), model_manager=FakeModelManager(inject_nan=True))
    with pytest.raises(ValueError, match="NaN or Inf"):
        service.encode_documents(["Some text"])


def test_embedding_service_dimension_mismatch_detection():
    service = EmbeddingService(settings=Settings(), model_manager=FakeModelManager(output_dimension=512))
    with pytest.raises(ValueError, match="dimension mismatch"):
        service.encode_documents(["Some text"])
