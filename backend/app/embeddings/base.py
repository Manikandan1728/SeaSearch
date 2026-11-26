"""
backend/app/embeddings/base.py — Abstract Embedding Provider Interface and Profile.

Defines the contract for embedding providers in SeaSearch.
Both deterministic fake providers (for testing) and real providers (BGE-M3)
conform to this interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class EmbeddingProfile:
    """Metadata describing an embedding model's properties."""

    name: str
    model_version: str
    dimension: int
    metric: str = "cosine"


@runtime_checkable
class IEmbeddingProvider(Protocol):
    """Protocol for embedding providers producing dense float vectors."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Compute dense vector embeddings for a list of document texts."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Compute dense vector embedding for a single query text."""
        ...

    def profile_info(self) -> EmbeddingProfile:
        """Return the profile metadata for this provider."""
        ...
