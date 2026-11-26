"""
SeaSearch — FastAPI Search Route Handler.

Exposes GET /api/v1/search for executing BM25, Semantic, or Hybrid RRF queries.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.app.core.config import Settings, get_settings
from backend.app.embeddings.service import EmbeddingService
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.retrieval.bm25 import BM25RetrievalAdapter
from backend.app.retrieval.hybrid import HybridSearchService, ServiceUnavailableError
from backend.app.retrieval.reranking.service import CrossEncoderReranker
from backend.app.retrieval.schemas import HybridSearchResponse, SearchMode
from backend.app.retrieval.semantic import SemanticSearchService
from backend.app.storage.database import get_connection
from backend.app.storage.repository import MessageRepository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["search"])


def get_search_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> HybridSearchService:
    """Dependency provider for HybridSearchService."""
    conn = get_connection(settings.sqlite_db_path)
    message_repo = MessageRepository(conn)
    bm25_adapter = BM25RetrievalAdapter(conn)

    embedding_service = EmbeddingService(settings=settings)
    vector_store = ChromaVectorStore(settings=settings)
    semantic_service = SemanticSearchService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        message_repo=message_repo,
    )

    reranker = CrossEncoderReranker(settings=settings)

    return HybridSearchService(
        bm25_adapter=bm25_adapter,
        semantic_service=semantic_service,
        message_repo=message_repo,
        reranker=reranker,
    )


@router.get(
    "/search",
    response_model=HybridSearchResponse,
    summary="Execute hybrid, lexical, or semantic message search",
    response_description="Ranked search results with RRF scores and source metadata",
)
def search_messages(
    q: Annotated[str, Query(min_length=1, max_length=500, description="Search query string.")],
    mode: Annotated[SearchMode, Query(description="Retrieval mode ('bm25', 'semantic', 'hybrid').")] = SearchMode.HYBRID,
    top_k: Annotated[int, Query(ge=1, le=100, description="Maximum results to return.")] = 10,
    allow_degraded: Annotated[bool, Query(description="Fallback to single branch if hybrid branch fails.")] = False,
    collapse_duplicates: Annotated[bool, Query(description="Group exact duplicate content hashes.")] = True,
    quality_adjustment: Annotated[bool, Query(description="Apply conservative quality score adjustments.")] = False,
    rerank: Annotated[bool | None, Query(description="Apply cross-encoder reranking to hybrid candidates.")] = None,
    rerank_pool_size: Annotated[int | None, Query(ge=1, le=500, description="Number of candidates to rerank.")] = None,
    channel_id: Annotated[str | None, Query(description="Optional Telegram channel ID filter.")] = None,
    service: Annotated[HybridSearchService, Depends(get_search_service)] = None,
) -> HybridSearchResponse:
    """
    Search indexed Telegram messages using hybrid Reciprocal Rank Fusion, BM25, or dense embeddings.
    """
    if not q or not q.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query string cannot be empty or pure whitespace.",
        )

    try:
        response = service.search(
            query=q,
            mode=mode,
            top_k=top_k,
            allow_degraded=allow_degraded,
            collapse_duplicates=collapse_duplicates,
            quality_adjustment=quality_adjustment,
            rerank=rerank,
            rerank_pool_size=rerank_pool_size,
            channel_id=channel_id,
        )
        return response
    except ServiceUnavailableError as exc:
        logger.warning("Search service unavailable: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during search execution: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while executing the search query.",
        ) from exc
