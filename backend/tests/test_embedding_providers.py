"""
backend/tests/test_embedding_providers.py — Tests for Embedding Provider Boundaries.

Verifies:
1. DeterministicFakeEmbeddingProvider generates deterministic, normalized, repeatable vectors.
2. Distinct texts produce pseudo-orthogonal vectors.
3. BgeM3EmbeddingProvider fails closed when real embedding is disabled (zero weights, zero network).
"""

from __future__ import annotations

import math
import pytest

from backend.app.core.config import Settings
from backend.app.embeddings.base import EmbeddingProfile, IEmbeddingProvider
from backend.app.embeddings.bge_m3 import BgeM3EmbeddingProvider
from backend.app.embeddings.fake import DeterministicFakeEmbeddingProvider


def _cosine(v1: list[float], v2: list[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    return dot / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0.0


def test_deterministic_fake_embedding_properties():
    provider = DeterministicFakeEmbeddingProvider(dimension=1024)
    profile = provider.profile_info()

    assert profile.dimension == 1024
    assert profile.metric == "cosine"
    assert profile.name == "fake"

    # 1. Determinism: same input produces identical vector
    text = "SeaSearch offline hybrid search testing"
    vec1 = provider.embed_query(text)
    vec2 = provider.embed_query(text)
    assert len(vec1) == 1024
    assert vec1 == vec2

    # 2. L2 Normalization
    norm = math.sqrt(sum(v * v for v in vec1))
    assert pytest.approx(norm, abs=1e-5) == 1.0

    # 3. Batch documents embedding matches individual query
    batch = provider.embed_documents([text, "Different second message"])
    assert len(batch) == 2
    assert batch[0] == vec1

    # 4. Discrimination: distinct texts have cosine similarity < 1.0
    sim = _cosine(batch[0], batch[1])
    assert sim < 0.95

    # 5. Empty text handling
    empty_vec = provider.embed_query("")
    assert len(empty_vec) == 1024
    empty_norm = math.sqrt(sum(v * v for v in empty_vec))
    assert pytest.approx(empty_norm, abs=1e-5) == 1.0


def test_bge_m3_provider_fails_closed_when_disabled():
    settings = Settings(
        real_embedding_enabled=False,
        embedding_provider="fake",
    )
    provider = BgeM3EmbeddingProvider(settings)
    profile = provider.profile_info()
    assert profile.name == "bge-m3"

    with pytest.raises(RuntimeError, match="Real BGE-M3 embedding inference is disabled"):
        provider.embed_documents(["Test text"])

    with pytest.raises(RuntimeError, match="Real BGE-M3 embedding inference is disabled"):
        provider.embed_query("Test query")


def test_bge_m3_provider_empty_inputs():
    settings = Settings(
        real_embedding_enabled=False,
        embedding_provider="fake",
    )
    provider = BgeM3EmbeddingProvider(settings)
    # Empty query should return 1024 zeros safely
    zeros = provider.embed_query("")
    assert len(zeros) == 1024
    assert all(v == 0.0 for v in zeros)

    zeros_ws = provider.embed_query("   ")
    assert len(zeros_ws) == 1024
    assert all(v == 0.0 for v in zeros_ws)
