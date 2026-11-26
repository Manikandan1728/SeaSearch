"""
SeaSearch — Dense Semantic Search Subsystem.

Executes standalone vector similarity retrieval using BGE-M3 embeddings,
queries ChromaDB using cosine distance, and hydrates matched vectors
into complete CanonicalMessage models from SQLite.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from backend.app.embeddings.service import EmbeddingServiceProtocol
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.ingestion.schemas import CanonicalMessage
from backend.app.retrieval.schemas import RetrievalCandidate
from backend.app.storage.repository import MessageRepository

logger = logging.getLogger(__name__)


class SemanticSearchResult(BaseModel):
    """A semantic search retrieval match with hydrated message details and similarity score."""

    message: CanonicalMessage = Field(..., description="Hydrated canonical message from SQLite.")
    similarity: float = Field(..., description="Cosine similarity score (1 - distance), in [-1.0, 1.0].")
    distance: float = Field(..., description="Raw ChromaDB cosine distance metric.")
    rank: int = Field(..., description="1-indexed rank position in retrieval results.")


class SemanticSearchService:
    """
    Orchestrates dense semantic search:
    Query -> Vector -> ChromaDB -> SQLite Hydration -> Ranked Results.
    """

    def __init__(
        self,
        embedding_service: EmbeddingServiceProtocol,
        vector_store: ChromaVectorStore,
        message_repo: MessageRepository,
    ) -> None:
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._repo = message_repo

    def count_vectors(self) -> int:
        """Return the total number of vectors in the underlying ChromaDB collection."""
        return self._vector_store.count_vectors()

    def search(
        self,
        query: str,
        top_k: int = 10,
        channel_id: str | None = None,
    ) -> list[SemanticSearchResult]:
        """
        Execute dense semantic search for a user natural-language query.

        Args:
            query: Natural language query string.
            top_k: Maximum number of hydrated results to return.
            channel_id: Optional Telegram channel ID filter.

        Returns:
            Ranked list of SemanticSearchResult ordered by similarity descending.
        """
        if not query or not query.strip():
            raise ValueError("Query string cannot be empty or pure whitespace.")

        cleaned_query = query.strip()
        query_vector = self._embedding_service.encode_query(cleaned_query)

        where_filter: dict[str, Any] | None = None
        if channel_id:
            where_filter = {"channel_id": channel_id}

        vector_matches = self._vector_store.query_vectors(
            query_embedding=query_vector,
            top_k=top_k,
            where_filter=where_filter,
        )

        results: list[SemanticSearchResult] = []
        rank = 1

        for match in vector_matches:
            canonical_msg = self._repo.get_by_document_id(match.document_id)
            if canonical_msg is None:
                logger.warning(
                    "Vector ID '%s' found in ChromaDB but missing from SQLite corpus; omitting.",
                    match.document_id,
                )
                continue

            results.append(
                SemanticSearchResult(
                    message=canonical_msg,
                    similarity=match.similarity,
                    distance=match.distance,
                    rank=rank,
                )
            )
            rank += 1

        return results

    def retrieve_candidates(
        self,
        query: str,
        limit: int = 50,
        channel_id: str | None = None,
    ) -> list[RetrievalCandidate]:
        """
        Retrieve semantic candidate IDs and raw distances for hybrid fusion.
        Does not perform full SQLite hydration, saving I/O.
        """
        if not query or not query.strip():
            return []

        cleaned_query = query.strip()
        query_vector = self._embedding_service.encode_query(cleaned_query)

        where_filter: dict[str, Any] | None = None
        if channel_id:
            where_filter = {"channel_id": channel_id}

        vector_matches = self._vector_store.query_vectors(
            query_embedding=query_vector,
            top_k=limit,
            where_filter=where_filter,
        )

        candidates: list[RetrievalCandidate] = []
        for rank, match in enumerate(vector_matches, start=1):
            candidates.append(
                RetrievalCandidate(
                    document_id=match.document_id,
                    retrieval_source="semantic",
                    rank=rank,
                    raw_score=match.distance,
                    score_semantics="cosine_distance_ascending_best",
                )
            )

        return candidates


class SemanticRetrievalAdapter:
    """
    Adapter executing dense semantic retrieval using BGE-M3 and ChromaDB.
    """

    def __init__(
        self,
        embedding_service: EmbeddingServiceProtocol,
        vector_store: ChromaVectorStore,
    ) -> None:
        self._embedding_service = embedding_service
        self._vector_store = vector_store

    def retrieve(
        self,
        query: str,
        limit: int = 50,
        channel_id: str | None = None,
    ) -> list[RetrievalCandidate]:
        if not query or not query.strip():
            return []

        cleaned_query = query.strip()
        query_vector = self._embedding_service.encode_query(cleaned_query)

        where_filter: dict[str, Any] | None = None
        if channel_id:
            where_filter = {"channel_id": channel_id}

        vector_matches = self._vector_store.query_vectors(
            query_embedding=query_vector,
            top_k=limit,
            where_filter=where_filter,
        )

        candidates: list[RetrievalCandidate] = []
        for rank, match in enumerate(vector_matches, start=1):
            candidates.append(
                RetrievalCandidate(
                    document_id=match.document_id,
                    retrieval_source="semantic",
                    rank=rank,
                    raw_score=match.distance,
                    score_semantics="cosine_distance_ascending_best",
                )
            )

        return candidates
