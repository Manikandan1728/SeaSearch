"""
Tests for embedding configuration and fingerprinting.
"""

from __future__ import annotations

from backend.app.core.config import Settings
from backend.app.embeddings.fingerprint import (
    EmbeddingConfig,
    compute_embedding_fingerprint,
)


def test_embedding_config_default_fields():
    settings = Settings()
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.embedding_device == "cpu"
    assert settings.embedding_batch_size == 8
    assert settings.embedding_max_length == 512
    assert settings.embedding_normalize is True
    assert settings.chroma_collection == "seasearch_bge_m3_dense_v1"
    assert settings.index_batch_size == 100
    assert settings.index_checkpoint_interval == 100


def test_fingerprint_deterministic():
    config1 = EmbeddingConfig(
        model_name="BAAI/bge-m3",
        dimension=1024,
        max_length=512,
        normalize=True,
        pooling="dense",
    )
    config2 = EmbeddingConfig(
        model_name="BAAI/bge-m3",
        dimension=1024,
        max_length=512,
        normalize=True,
        pooling="dense",
    )
    fp1 = compute_embedding_fingerprint(config1)
    fp2 = compute_embedding_fingerprint(config2)
    assert fp1 == fp2
    assert len(fp1) == 16


def test_fingerprint_changes_with_model():
    config1 = EmbeddingConfig(model_name="BAAI/bge-m3", dimension=1024)
    config2 = EmbeddingConfig(model_name="BAAI/bge-small-en-v1.5", dimension=1024)
    assert compute_embedding_fingerprint(config1) != compute_embedding_fingerprint(config2)


def test_fingerprint_changes_with_dimension():
    config1 = EmbeddingConfig(model_name="BAAI/bge-m3", dimension=1024)
    config2 = EmbeddingConfig(model_name="BAAI/bge-m3", dimension=768)
    assert compute_embedding_fingerprint(config1) != compute_embedding_fingerprint(config2)


def test_fingerprint_changes_with_max_length():
    config1 = EmbeddingConfig(model_name="BAAI/bge-m3", max_length=512)
    config2 = EmbeddingConfig(model_name="BAAI/bge-m3", max_length=1024)
    assert compute_embedding_fingerprint(config1) != compute_embedding_fingerprint(config2)


def test_fingerprint_from_dict():
    d = {
        "model_name": "BAAI/bge-m3",
        "dimension": 1024,
        "max_length": 512,
        "normalize": True,
        "pooling": "dense",
    }
    config = EmbeddingConfig(**d)
    assert compute_embedding_fingerprint(d) == compute_embedding_fingerprint(config)
