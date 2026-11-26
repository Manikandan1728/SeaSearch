"""
SeaSearch — Embedding Configuration Fingerprinting.

Provides cryptographic verification of embedding consistency between the
generator (model configuration) and the stored vector index (ChromaDB collection).
If the model, dimension, normalization, or pooling changes, the index is incompatible.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, Field


class EmbeddingConfig(BaseModel):
    """Configuration descriptor for embedding generation."""

    model_name: str = Field(..., description="Embedding model identifier or name.")
    dimension: int = Field(default=1024, description="Embedding vector dimensionality.")
    max_length: int = Field(default=512, description="Maximum token sequence length.")
    normalize: bool = Field(default=True, description="Whether vectors are L2-normalized.")
    pooling: str = Field(default="dense", description="Pooling method (dense/cls).")


def compute_embedding_fingerprint(config: EmbeddingConfig | dict[str, Any]) -> str:
    """
    Compute a deterministic SHA-256 fingerprint from an embedding configuration.

    The returned 16-character hex string acts as a version tag for vector indexes.
    """
    if isinstance(config, EmbeddingConfig):
        data = config.model_dump()
    else:
        data = dict(config)

    # Pick only invariant semantic retrieval properties
    canonical_dict = {
        "dimension": int(data.get("dimension", 1024)),
        "max_length": int(data.get("max_length", 512)),
        "model_name": str(data.get("model_name", "")),
        "normalize": bool(data.get("normalize", True)),
        "pooling": str(data.get("pooling", "dense")),
    }

    serialized = json.dumps(canonical_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
