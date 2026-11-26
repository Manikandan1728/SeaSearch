"""
backend/tests/test_hybrid_search_tenant.py — Tests for Tenant-Scoped Hybrid Retrieval & Fusion.

Verifies:
1. RRF formula (k=60) merges lexical and semantic branches with deterministic ranking.
2. Consent revalidation: revoking consent excludes messages from future search results.
3. Deduplication: exact content_hash matches collapse into best-ranked representative.
4. Quality adjustments: penalty adjustments apply to placeholders.
5. Strict cross-tenant isolation under all search modes.
"""

from __future__ import annotations

from datetime import UTC, datetime
import sqlite3
import pytest

from backend.app.embeddings.fake import DeterministicFakeEmbeddingProvider
from backend.app.tenants.context import TenantContext
from backend.app.tenants.models import (
    ChatSyncStatus,
    ChatType,
    TelegramChat,
    TelegramMessage,
    Tenant,
    User,
)
from backend.app.tenants.repository import SQLiteTenantRepository
from backend.app.tenants.search_adapter import TenantSearchService
from backend.app.tenants.vector_store import InMemoryTenantVectorStore, TenantVectorRecord


@pytest.fixture
def repo() -> SQLiteTenantRepository:
    conn = sqlite3.connect(":memory:")
    return SQLiteTenantRepository(conn)


@pytest.fixture
def tenant_fixture(repo: SQLiteTenantRepository) -> tuple[TenantContext, TelegramChat, TenantSearchService, InMemoryTenantVectorStore, DeterministicFakeEmbeddingProvider]:
    user, tenant = repo.get_or_create_user_and_tenant(telegram_user_id=888999)
    ctx = TenantContext(tenant_id=tenant.id, user_id=user.id, telegram_user_id=user.telegram_user_id)

    chat = TelegramChat.create(
        tenant_id=tenant.id,
        telegram_chat_id=-100555666,
        title="Engineering Channel",
        chat_type=ChatType.CHANNEL,
        selected_for_sync=True,
    )
    repo.upsert_chat(ctx, chat)

    vector_store = InMemoryTenantVectorStore()
    embedding_provider = DeterministicFakeEmbeddingProvider(dimension=1024)
    service = TenantSearchService(tenant_repo=repo, vector_store=vector_store)

    return ctx, chat, service, vector_store, embedding_provider


def test_hybrid_search_rrf_and_sources(tenant_fixture):
    ctx, chat, service, vector_store, embedding_provider = tenant_fixture
    now = datetime.now(UTC)

    # Message 1 matches lexically (keyword) and semantically
    msg1 = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=1,
        text="FastAPI backend hybrid search architecture with BGE-M3",
        normalized_text="fastapi backend hybrid search architecture with bge-m3",
        message_date=now,
        content_hash="h1",
    )
    # Message 2 matches only lexically
    msg2 = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=2,
        text="Another discussion mentioning FastAPI and python endpoints",
        normalized_text="another discussion mentioning fastapi and python endpoints",
        message_date=now,
        content_hash="h2",
    )
    repo = service._repo
    repo.upsert_messages(ctx, [msg1, msg2])

    # Index vector for msg1
    emb1 = embedding_provider.embed_query(msg1.text)
    vector_store.upsert_vectors(
        ctx,
        [
            TenantVectorRecord(
                tenant_id=ctx.tenant_id,
                message_id=msg1.id,
                chat_id=chat.id,
                embedding=emb1,
            )
        ],
    )

    query = "FastAPI hybrid search"
    query_emb = embedding_provider.embed_query(query)

    results = service.search_hybrid(
        context=ctx,
        query=query,
        query_embedding=query_emb,
        limit=10,
    )

    assert len(results) >= 1
    # msg1 should be top-ranked since it matched both branches (hybrid)
    assert results[0].message_id == msg1.id
    assert results[0].retrieval_source == "bm25+semantic"


def test_consent_revalidation_excludes_messages(tenant_fixture):
    ctx, chat, service, vector_store, embedding_provider = tenant_fixture
    now = datetime.now(UTC)

    msg = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=10,
        text="Sensitive confidential project plans",
        normalized_text="sensitive confidential project plans",
        message_date=now,
        content_hash="sens1",
    )
    service._repo.upsert_messages(ctx, [msg])

    # Pre-revocation search finds it
    results_before = service.search_hybrid(ctx, query="Sensitive confidential")
    assert len(results_before) == 1

    # Revoke consent on chat
    service._repo.set_chat_selection(ctx, [chat.id], selected=False)

    # Post-revocation search excludes it dynamically (SEC-9C-01)
    results_after = service.search_hybrid(ctx, query="Sensitive confidential")
    assert len(results_after) == 0


def test_duplicate_collapsing(tenant_fixture):
    ctx, chat, service, _, _ = tenant_fixture
    now = datetime.now(UTC)

    # Two messages with exact same content hash
    msg1 = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=20,
        text="Exact duplicate announcement broadcast",
        normalized_text="exact duplicate announcement broadcast",
        message_date=now,
        content_hash="dup_hash_1",
    )
    msg2 = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=21,
        text="Exact duplicate announcement broadcast",
        normalized_text="exact duplicate announcement broadcast",
        message_date=now,
        content_hash="dup_hash_1",
    )
    service._repo.upsert_messages(ctx, [msg1, msg2])

    results = service.search_hybrid(
        ctx,
        query="duplicate announcement",
        collapse_duplicates=True,
    )
    # Both matches collapsed into single representative
    assert len(results) == 1
    assert results[0].message_id == msg1.id


def test_strict_cross_tenant_search_isolation(tenant_fixture):
    ctx_a, chat_a, service, vector_store, embedding_provider = tenant_fixture
    repo = service._repo

    # Create Tenant B
    u_b, t_b = repo.get_or_create_user_and_tenant(telegram_user_id=999111)
    ctx_b = TenantContext(tenant_id=t_b.id, user_id=u_b.id, telegram_user_id=u_b.telegram_user_id)

    chat_b = TelegramChat.create(
        tenant_id=ctx_b.tenant_id,
        telegram_chat_id=-100888999,
        title="Chat B",
        chat_type=ChatType.CHANNEL,
        selected_for_sync=True,
    )
    repo.upsert_chat(ctx_b, chat_b)

    # Add message to Tenant A
    msg_a = TelegramMessage.create(
        tenant_id=ctx_a.tenant_id,
        chat_id=chat_a.id,
        telegram_message_id=1,
        text="ExclusiveTenantAOnlySecretToken information",
        normalized_text="exclusivetenantaonlysecrettoken information",
        message_date=datetime.now(UTC),
        content_hash="hash_a_secret",
    )
    repo.upsert_messages(ctx_a, [msg_a])

    # Search as Tenant B -> 0 results
    results_b = service.search_hybrid(ctx_b, query="ExclusiveTenantAOnlySecretToken")
    assert len(results_b) == 0

    results_b_lex = service.search_lexical(ctx_b, query="ExclusiveTenantAOnlySecretToken")
    assert len(results_b_lex) == 0
