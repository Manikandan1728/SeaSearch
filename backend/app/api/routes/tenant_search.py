"""
backend/app/api/routes/tenant_search.py — Tenant-Isolated Hybrid Search Endpoint.

Exposes POST /api/search for authenticated users to execute hybrid, lexical,
or semantic queries over their own synchronized messages.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.contracts import SearchQueryRequest, SearchQueryResponse
from backend.app.embeddings.base import IEmbeddingProvider
from backend.app.indexing.dependencies import get_embedding_provider, get_tenant_vector_store
from backend.app.tenants.context import TenantContext
from backend.app.tenants.dependencies import get_current_tenant_context, get_tenant_repository
from backend.app.tenants.repository import SQLiteTenantRepository
from backend.app.tenants.search_adapter import TenantSearchService
from backend.app.tenants.vector_store import ITenantVectorStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["search"])


def get_tenant_search_service(
    repo: Annotated[SQLiteTenantRepository, Depends(get_tenant_repository)],
    vector_store: Annotated[ITenantVectorStore, Depends(get_tenant_vector_store)],
) -> TenantSearchService:
    """Dependency provider for TenantSearchService."""
    return TenantSearchService(tenant_repo=repo, vector_store=vector_store)


@router.post(
    "/search",
    response_model=SearchQueryResponse,
    summary="Execute tenant-scoped hybrid, lexical, or semantic search",
    response_description="Ranked search results strictly filtered to authenticated tenant's authorized messages",
)
def search_tenant_messages(
    request: SearchQueryRequest,
    context: Annotated[TenantContext, Depends(get_current_tenant_context)],
    service: Annotated[TenantSearchService, Depends(get_tenant_search_service)],
    embedding_provider: Annotated[IEmbeddingProvider, Depends(get_embedding_provider)],
) -> SearchQueryResponse:
    """
    Search authenticated user's synchronized messages using Reciprocal Rank Fusion
    over SQLite FTS5 BM25 and dense vector embeddings.
    """
    query = request.query.strip()
    if not query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query string cannot be empty or pure whitespace.",
        )

    if request.start_date and request.end_date and request.start_date > request.end_date:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Start date cannot be after end date.",
        )

    mode = request.mode.lower()
    if mode not in ("hybrid", "lexical", "semantic"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid search mode '{request.mode}'. Must be 'hybrid', 'lexical', or 'semantic'.",
        )

    query_embedding: list[float] | None = None
    if mode in ("hybrid", "semantic"):
        # Check model readiness prompt response if real BGE-M3 model is currently loading
        if hasattr(embedding_provider, "is_ready") and not embedding_provider.is_ready():
            if hasattr(embedding_provider, "ensure_ready_async"):
                embedding_provider.ensure_ready_async()
            if mode == "semantic":
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Preparing semantic search model. Keyword search is available immediately.",
                )
        try:
            query_embedding = embedding_provider.embed_query(query)
        except Exception as exc:
            logger.warning("Failed to generate query embedding: %s", exc)
            if mode == "semantic":
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Preparing semantic search model. Keyword search is available immediately.",
                )

    if mode == "lexical":
        candidates = service.search_lexical(
            context,
            query=query,
            limit=request.limit,
            chat_id=request.chat_id,
            start_date=request.start_date,
            end_date=request.end_date,
        )
        hydrated_items = []
        seen_hashes = set()
        chat_cache = {}
        for c in candidates:
            msg = service._repo.get_message(context, c.document_id)
            if not msg:
                continue
            if msg.chat_id not in chat_cache:
                chat = service._repo.get_chat(context, msg.chat_id)
                chat_cache[msg.chat_id] = chat
            else:
                chat = chat_cache[msg.chat_id]
            if chat and chat.consent_revoked_at is not None:
                continue

            if request.collapse_duplicates and msg.content_hash:
                if msg.content_hash in seen_hashes:
                    continue
                seen_hashes.add(msg.content_hash)

            hydrated_items.append((msg, chat, c.raw_score))
            if len(hydrated_items) >= request.limit:
                break

        content_hashes = [item[0].content_hash for item in hydrated_items if item[0].content_hash]
        dup_counts = service._repo.get_authoritative_duplicate_counts(
            context=context,
            content_hashes=content_hashes,
            chat_id=request.chat_id,
            start_date=request.start_date,
            end_date=request.end_date,
        )

        from backend.app.api.contracts import TenantSearchResultDTO
        results = [
            TenantSearchResultDTO(
                message_id=msg.id,
                telegram_message_id=msg.telegram_message_id,
                chat_id=msg.chat_id,
                chat_title=chat.title if chat else "Telegram Chat",
                message_preview=msg.text[:200],
                message_date=msg.message_date,
                original_telegram_link=msg.original_link,
                retrieval_score=raw_score,
                retrieval_source="bm25",
                duplicate_count=max(1, dup_counts.get(msg.content_hash, 1) if msg.content_hash else 1),
            )
            for msg, chat, raw_score in hydrated_items
        ]
    elif mode == "semantic":
        assert query_embedding is not None
        candidates = service.search_semantic(
            context,
            query_embedding=query_embedding,
            limit=request.limit,
            query=query,
            chat_id=request.chat_id,
            start_date=request.start_date,
            end_date=request.end_date,
        )
        hydrated_items = []
        seen_hashes = set()
        chat_cache = {}
        for c in candidates:
            msg = service._repo.get_message(context, c.document_id)
            if not msg:
                continue
            if msg.chat_id not in chat_cache:
                chat = service._repo.get_chat(context, msg.chat_id)
                chat_cache[msg.chat_id] = chat
            else:
                chat = chat_cache[msg.chat_id]
            if chat and chat.consent_revoked_at is not None:
                continue

            if request.collapse_duplicates and msg.content_hash:
                if msg.content_hash in seen_hashes:
                    continue
                seen_hashes.add(msg.content_hash)

            hydrated_items.append((msg, chat, max(0.0, 1.0 - c.raw_score)))
            if len(hydrated_items) >= request.limit:
                break

        content_hashes = [item[0].content_hash for item in hydrated_items if item[0].content_hash]
        dup_counts = service._repo.get_authoritative_duplicate_counts(
            context=context,
            content_hashes=content_hashes,
            chat_id=request.chat_id,
            start_date=request.start_date,
            end_date=request.end_date,
        )

        from backend.app.api.contracts import TenantSearchResultDTO
        results = [
            TenantSearchResultDTO(
                message_id=msg.id,
                telegram_message_id=msg.telegram_message_id,
                chat_id=msg.chat_id,
                chat_title=chat.title if chat else "Telegram Chat",
                message_preview=msg.text[:200],
                message_date=msg.message_date,
                original_telegram_link=msg.original_link,
                retrieval_score=raw_score,
                retrieval_source="semantic",
                duplicate_count=max(1, dup_counts.get(msg.content_hash, 1) if msg.content_hash else 1),
            )
            for msg, chat, raw_score in hydrated_items
        ]
    else:
        results = service.search_hybrid(
            context=context,
            query=query,
            query_embedding=query_embedding,
            limit=request.limit,
            collapse_duplicates=request.collapse_duplicates,
            quality_adjustments=request.quality_adjustments,
            chat_id=request.chat_id,
            start_date=request.start_date,
            end_date=request.end_date,
        )

    return SearchQueryResponse(
        query=query,
        total_results=len(results),
        results=results,
    )
