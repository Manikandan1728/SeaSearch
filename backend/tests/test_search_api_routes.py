"""
backend/tests/test_search_api_routes.py — Pure Synchronous Unit Tests for Tenant Search & Indexing Routes.

Invokes route handler functions directly without TestClient, socketpair, or asyncio
to guarantee safe, deterministic, sub-second execution in restricted sandboxes.

Verifies:
1. search_tenant_messages executes hybrid search and returns SearchQueryResponse.
2. search_tenant_messages rejects empty query strings with HTTPException 400.
3. search_tenant_messages rejects invalid modes with HTTPException 400.
4. get_tenant_indexing_status returns accurate aggregate indexing metrics.
"""

from __future__ import annotations

from datetime import UTC, datetime
import sqlite3
import pytest
from fastapi import HTTPException

from backend.app.api.contracts import SearchQueryRequest, SearchQueryResponse
from backend.app.api.routes.indexing import get_tenant_indexing_status
from backend.app.api.routes.tenant_search import search_tenant_messages
from backend.app.embeddings.fake import DeterministicFakeEmbeddingProvider
from backend.app.tenants.context import TenantContext
from backend.app.tenants.models import ChatType, TelegramChat, TelegramMessage
from backend.app.tenants.repository import SQLiteTenantRepository
from backend.app.tenants.search_adapter import TenantSearchService
from backend.app.tenants.vector_store import InMemoryTenantVectorStore


@pytest.fixture
def repo():
    conn = sqlite3.connect(":memory:")
    return SQLiteTenantRepository(conn)


@pytest.fixture
def test_setup(repo: SQLiteTenantRepository):
    user, tenant = repo.get_or_create_user_and_tenant(
        telegram_user_id=777000,
        username="searcher",
        display_name="Search User",
    )
    ctx = TenantContext(tenant_id=tenant.id, user_id=user.id, telegram_user_id=user.telegram_user_id)

    chat = TelegramChat.create(
        tenant_id=tenant.id,
        telegram_chat_id=-100999,
        title="API Test Chat",
        chat_type=ChatType.CHANNEL,
        selected_for_sync=True,
    )
    repo.upsert_chat(ctx, chat)

    msg = TelegramMessage.create(
        tenant_id=tenant.id,
        chat_id=chat.id,
        telegram_message_id=50,
        text="FastAPI HTTP tenant search verification message",
        normalized_text="fastapi http tenant search verification message",
        message_date=datetime.now(UTC),
        content_hash="ch_50",
    )
    repo.upsert_messages(ctx, [msg])

    vector_store = InMemoryTenantVectorStore()
    embedding_provider = DeterministicFakeEmbeddingProvider(dimension=1024)
    service = TenantSearchService(tenant_repo=repo, vector_store=vector_store)

    return ctx, repo, service, embedding_provider, msg


def test_post_search_api_contract(test_setup):
    ctx, repo, service, embedding_provider, msg = test_setup

    req = SearchQueryRequest(
        query="FastAPI HTTP tenant search",
        mode="hybrid",
        limit=10,
    )
    resp = search_tenant_messages(
        request=req,
        context=ctx,
        service=service,
        embedding_provider=embedding_provider,
    )
    assert isinstance(resp, SearchQueryResponse)
    assert resp.query == "FastAPI HTTP tenant search"
    assert resp.total_results >= 1
    assert resp.results[0].message_id == msg.id
    assert "FastAPI" in resp.results[0].message_preview


def test_post_search_empty_query_rejected(test_setup):
    ctx, repo, service, embedding_provider, _ = test_setup

    # We can create request with valid string, then test empty or whitespace
    # Pydantic validates min_length=1 on instantiation; whitespace-only passes Pydantic but caught by handler
    req = SearchQueryRequest(query="   ", mode="hybrid")
    with pytest.raises(HTTPException) as exc_info:
        search_tenant_messages(
            request=req,
            context=ctx,
            service=service,
            embedding_provider=embedding_provider,
        )
    assert exc_info.value.status_code == 400


def test_post_search_invalid_mode_rejected(test_setup):
    ctx, repo, service, embedding_provider, _ = test_setup

    req = SearchQueryRequest(query="test", mode="invalid_mode")
    with pytest.raises(HTTPException) as exc_info:
        search_tenant_messages(
            request=req,
            context=ctx,
            service=service,
            embedding_provider=embedding_provider,
        )
    assert exc_info.value.status_code == 400


def test_get_indexing_status_route(test_setup):
    ctx, repo, _, _, _ = test_setup

    status_resp = get_tenant_indexing_status(context=ctx, repo=repo)
    assert status_resp.total_messages >= 1
    assert status_resp.keyword_indexed >= 1
    assert status_resp.is_indexing is False
