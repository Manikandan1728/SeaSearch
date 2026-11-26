"""
Tests for ChromaVectorStore: persistence, querying, cosine distance, metadata, and fingerprinting.
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.app.core.config import Settings
from backend.app.embeddings.vector_store import (
    ChromaVectorStore,
    IncompatibleIndexError,
)


@pytest.fixture
def temp_store(tmp_path):
    chroma_dir = tmp_path / "chroma"
    settings = Settings(
        chroma_persist_dir=str(chroma_dir),
        chroma_collection="test_collection",
    )
    store = ChromaVectorStore(settings=settings)
    return store


def _make_unit_vector(dim: int = 1024, seed: int = 42) -> list[float]:
    rng = np.random.RandomState(seed)
    v = rng.randn(dim).astype(np.float32)
    v /= np.linalg.norm(v)
    return [float(x) for x in v]


def test_init_and_count_empty(temp_store):
    assert temp_store.count_vectors() == 0
    assert temp_store.collection_name == "test_collection"


def test_upsert_and_count(temp_store):
    v1 = _make_unit_vector(seed=1)
    v2 = _make_unit_vector(seed=2)
    doc_ids = ["doc_1", "doc_2"]
    metas = [
        {"content_hash": "hash1", "channel_id": "chan1"},
        {"content_hash": "hash2", "channel_id": "chan2"},
    ]

    count = temp_store.upsert_vectors(doc_ids, [v1, v2], metas)
    assert count == 2
    assert temp_store.count_vectors() == 2


def test_query_vectors_cosine_similarity(temp_store):
    v1 = _make_unit_vector(seed=10)
    v2 = _make_unit_vector(seed=20)
    temp_store.upsert_vectors(
        ["doc_10", "doc_20"],
        [v1, v2],
        [{"content_hash": "h10"}, {"content_hash": "h20"}],
    )

    # Query with exact vector v1 -> similarity should be ~1.0
    results = temp_store.query_vectors(v1, top_k=2)
    assert len(results) == 2
    assert results[0].document_id == "doc_10"
    assert abs(results[0].similarity - 1.0) < 1e-3
    assert abs(results[0].distance - 0.0) < 1e-3


def test_query_with_where_filter(temp_store):
    v1 = _make_unit_vector(seed=1)
    v2 = _make_unit_vector(seed=2)
    temp_store.upsert_vectors(
        ["doc_1", "doc_2"],
        [v1, v2],
        [{"channel_id": "alpha"}, {"channel_id": "beta"}],
    )

    results = temp_store.query_vectors(v1, top_k=2, where_filter={"channel_id": "beta"})
    assert len(results) == 1
    assert results[0].document_id == "doc_2"


def test_delete_vectors(temp_store):
    v1 = _make_unit_vector(seed=1)
    v2 = _make_unit_vector(seed=2)
    temp_store.upsert_vectors(["doc_1", "doc_2"], [v1, v2], [{"tag": "1"}, {"tag": "2"}])
    assert temp_store.count_vectors() == 2

    deleted = temp_store.delete_vectors(["doc_1"])
    assert deleted == 1
    assert temp_store.count_vectors() == 1
    assert temp_store.list_vector_ids() == ["doc_2"]


def test_get_all_id_and_hash_map(temp_store):
    v1 = _make_unit_vector(seed=1)
    v2 = _make_unit_vector(seed=2)
    temp_store.upsert_vectors(
        ["doc_1", "doc_2"],
        [v1, v2],
        [{"content_hash": "hash_a"}, {"content_hash": "hash_b"}],
    )

    id_map = temp_store.get_all_id_and_hash_map()
    assert id_map == {"doc_1": "hash_a", "doc_2": "hash_b"}


def test_incompatible_fingerprint_check(tmp_path):
    chroma_dir = tmp_path / "chroma"
    settings = Settings(chroma_persist_dir=str(chroma_dir), chroma_collection="test_fp")

    # Initialize store with fingerprint "fp_original"
    _ = ChromaVectorStore(settings=settings, expected_fingerprint="fp_original")

    # Connect with mismatched expected fingerprint
    with pytest.raises(IncompatibleIndexError, match="incompatible fingerprint"):
        _ = ChromaVectorStore(settings=settings, expected_fingerprint="fp_different")
