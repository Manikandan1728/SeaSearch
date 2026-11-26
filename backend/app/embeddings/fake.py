"""
backend/app/embeddings/fake.py — Deterministic Fake Embedding Provider.

Generates 100% repeatable, normalized dense float vectors for offline testing
and development. Uses SHA-256 and linear congruential generation to synthesize
fixed-dimension (default 1024) vectors with L2 norm = 1.0.

Zero external dependencies, zero model weights, zero PyTorch/transformers imports.
"""

from __future__ import annotations

import hashlib
import math
import struct

from backend.app.embeddings.base import EmbeddingProfile, IEmbeddingProvider


class DeterministicFakeEmbeddingProvider(IEmbeddingProvider):
    """
    Deterministic offline embedding provider.

    Produces normalized float vectors based on SHA-256 hash seeds derived from input text.
    Identical texts produce identical vectors. Different texts produce pseudo-orthogonal vectors.
    """

    def __init__(
        self,
        dimension: int = 1024,
        model_version: str = "deterministic-fake-1024",
    ) -> None:
        self._dimension = dimension
        self._model_version = model_version
        self._profile = EmbeddingProfile(
            name="fake",
            model_version=model_version,
            dimension=dimension,
            metric="cosine",
        )

    def profile_info(self) -> EmbeddingProfile:
        return self._profile

    def _generate_vector(self, text: str) -> list[float]:
        """Generate a deterministic normalized float vector for the input text."""
        if not text:
            # Consistent vector for empty text
            seed_bytes = hashlib.sha256(b"__empty__").digest()
        else:
            seed_bytes = hashlib.sha256(text.encode("utf-8")).digest()

        # Unpack first 8 bytes as a 64-bit integer seed
        state = struct.unpack(">Q", seed_bytes[:8])[0]

        # 64-bit LCG constants (Knuth MMIX)
        a = 6364136223846793005
        c = 1442695040888963407
        mask = 0xFFFFFFFFFFFFFFFF

        vector: list[float] = []
        for _ in range(self._dimension):
            state = (a * state + c) & mask
            # Convert upper 32 bits to a float in [-1.0, 1.0]
            val = ((state >> 32) & 0xFFFFFFFF) / 2147483648.0 - 1.0
            vector.append(val)

        # L2 Normalize
        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0.0:
            vector = [v / norm for v in vector]
        else:
            vector[0] = 1.0

        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._generate_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._generate_vector(text)
