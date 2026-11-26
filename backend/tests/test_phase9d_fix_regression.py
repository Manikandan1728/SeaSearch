"""
backend/tests/test_phase9d_fix_regression.py — Regression Test Suite for Phase 9D-Fix.

Verifies:
1. CONS-9D-01: Vector deletion ID reconciliation in ChromaTenantVectorStore.
   - Canonical vector identity format vec_{tenant_id}_{message_id}_r{revision}.
   - delete_vectors([message_id]) purges all revisions matching message_id.
   - delete_exact_vector_ids([vector_id]) purges exact revision.
   - In-memory store and ChromaDB store both enforce this behavior.
2. ARCH-9D-02: SQLite FTS5 per-tenant dedicated corpora and 100% BM25 statistical isolation.
   - Tenant A and Tenant B use separate physical virtual tables.
   - Adding 200 documents to Tenant B produces exactly 0.00000000 score delta in Tenant A BM25.
   - delete_tenant_data drops the tenant FTS5 virtual table and cleans tenant_fts_registry.
   - get_indexing_status counts accurately from the dedicated virtual table.
"""

from __future__ import annotations

from datetime import UTC, datetime
import os
import shutil
import sqlite3
import tempfile
import pytest

from backend.app.tenants.context import TenantContext
from backend.app.tenants.models import (
    ChatSyncStatus,
    ChatType,
    TelegramChat,
    TelegramMessage,
)
from backend.app.tenants.repository import SQLiteTenantRepository
from backend.app.tenants.search_adapter import TenantSearchService
from backend.app.tenants.vector_identity import (
    VectorIdentityFactory,
    build_vector_id,
    parse_vector_id,
)
from backend.app.tenants.vector_store import (
    ChromaTenantVectorStore,
    InMemoryTenantVectorStore,
    TenantVectorRecord,
)


@pytest.fixture
def temp_chroma_dir():
    d = tempfile.mkdtemp(prefix="test_chroma_fix_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def repo_conn():
    conn = sqlite3.connect(":memory:")
    yield conn
    conn.close()


@pytest.fixture
def repo(repo_conn):
    return SQLiteTenantRepository(repo_conn)


@pytest.fixture
def tenant_pair(repo: SQLiteTenantRepository) -> tuple[TenantContext, TenantContext]:
    u_a, t_a = repo.get_or_create_user_and_tenant(telegram_user_id=101)
    u_b, t_b = repo.get_or_create_user_and_tenant(telegram_user_id=102)
    return (
        TenantContext(tenant_id=t_a.id, user_id=u_a.id, telegram_user_id=u_a.telegram_user_id),
        TenantContext(tenant_id=t_b.id, user_id=u_b.id, telegram_user_id=u_b.telegram_user_id),
    )


def test_vector_identity_format_and_parsing():
    tenant_id = "tenant-abc"
    message_id = "msg-12345"
    rev = 3
    vec_id = build_vector_id(tenant_id, message_id, rev)
    assert vec_id == "vec_tenant_abc__msg_12345_r3"

    parsed = parse_vector_id(vec_id)
    assert parsed["tenant_token"] == "tenant_abc"
    assert parsed["message_token"] == "msg_12345"
    assert parsed["revision"] == 3

    factory = VectorIdentityFactory("tenant-xyz")
    v_id = factory.make_id("m999", 1)
    assert v_id == "vec_tenant_xyz__m999_r1"
    assert factory.matches_tenant(v_id) is True
    assert factory.matches_tenant("vec_other__m999_r1") is False


def test_cons_9d_01_in_memory_vector_store_deletion():
    store = InMemoryTenantVectorStore()
    ctx = TenantContext(tenant_id="tenant_1", user_id="u1", telegram_user_id=101)

    rec = TenantVectorRecord(
        tenant_id="tenant_1",
        message_id="msg_001",
        chat_id="chat_1",
        embedding=[0.1, 0.2, 0.3],
        revision=1,
    )
    store.upsert_vectors(ctx, [rec])
    assert len(store.query_vectors(ctx, [0.1, 0.2, 0.3])) == 1

    # Delete by message_id
    deleted = store.delete_vectors(ctx, ["msg_001"])
    assert deleted == 1
    assert len(store.query_vectors(ctx, [0.1, 0.2, 0.3])) == 0

    # Test exact ID deletion
    rec2 = TenantVectorRecord(
        tenant_id="tenant_1",
        message_id="msg_002",
        chat_id="chat_1",
        embedding=[0.4, 0.5, 0.6],
        revision=2,
    )
    store.upsert_vectors(ctx, [rec2])
    exact_id = build_vector_id("tenant_1", "msg_002", 2)
    deleted_exact = store.delete_exact_vector_ids(ctx, [exact_id])
    assert deleted_exact == 1
    assert len(store.query_vectors(ctx, [0.4, 0.5, 0.6])) == 0


def test_cons_9d_01_chroma_vector_store_deletion(temp_chroma_dir):
    import chromadb

    client = chromadb.PersistentClient(path=temp_chroma_dir)
    store = ChromaTenantVectorStore(chroma_client=client)
    ctx = TenantContext(tenant_id="tenant_alpha", user_id="u_a", telegram_user_id=101)

    rec = TenantVectorRecord(
        tenant_id="tenant_alpha",
        message_id="msg_test_100",
        chat_id="c1",
        embedding=[0.05] * 64,
        revision=1,
    )
    store.upsert_vectors(ctx, [rec])
    results = store.query_vectors(ctx, [0.05] * 64, limit=5)
    assert len(results) == 1
    assert results[0].message_id == "msg_test_100"

    # Delete by internal message_id (CONS-9D-01 fix verification)
    deleted = store.delete_vectors(ctx, ["msg_test_100"])
    assert deleted == 1
    results_after = store.query_vectors(ctx, [0.05] * 64, limit=5)
    assert len(results_after) == 0

    # Upsert revision 2 and delete by exact vector ID
    rec_r2 = TenantVectorRecord(
        tenant_id="tenant_alpha",
        message_id="msg_test_200",
        chat_id="c1",
        embedding=[0.08] * 64,
        revision=2,
    )
    store.upsert_vectors(ctx, [rec_r2])
    exact_id = build_vector_id("tenant_alpha", "msg_test_200", 2)
    deleted_exact = store.delete_exact_vector_ids(ctx, [exact_id])
    assert deleted_exact == 1
    assert len(store.query_vectors(ctx, [0.08] * 64, limit=5)) == 0


def test_arch_9d_02_bm25_corpus_statistical_isolation(
    repo: SQLiteTenantRepository,
    tenant_pair: tuple[TenantContext, TenantContext],
):
    ctx_a, ctx_b = tenant_pair
    now = datetime.now(UTC)

    # Setup chats
    chat_a = TelegramChat.create(ctx_a.tenant_id, 1001, "Chat A", selected_for_sync=True)
    chat_b = TelegramChat.create(ctx_b.tenant_id, 2001, "Chat B", selected_for_sync=True)
    repo.upsert_chat(ctx_a, chat_a)
    repo.upsert_chat(ctx_b, chat_b)

    # Tenant A documents
    m1 = TelegramMessage.create(
        tenant_id=ctx_a.tenant_id,
        chat_id=chat_a.id,
        telegram_message_id=1,
        text="General database architecture overview",
        normalized_text="general database architecture overview",
        message_date=now,
        content_hash="h1",
    )
    m2 = TelegramMessage.create(
        tenant_id=ctx_a.tenant_id,
        chat_id=chat_a.id,
        telegram_message_id=2,
        text="SQLite database locking and transaction concurrency issues",
        normalized_text="sqlite database locking and transaction concurrency issues",
        message_date=now,
        content_hash="h2",
    )
    repo.upsert_messages(ctx_a, [m1, m2])

    table_a = repo._get_or_create_tenant_fts_table(ctx_a.tenant_id)
    assert "tenant_fts_" in table_a

    # Measure Tenant A BM25 score
    sql = f"""
        SELECT fts.message_id, bm25({table_a}) AS rank_score
        FROM {table_a} fts
        WHERE {table_a} MATCH '\"database\"* OR \"locking\"*'
        ORDER BY rank_score ASC
    """
    rows_before = repo._conn.execute(sql).fetchall()
    scores_before = {r[0]: r[1] for r in rows_before}
    assert len(scores_before) == 2

    # Insert 200 documents into Tenant B with high frequency of 'database'
    b_messages = []
    for i in range(200):
        b_messages.append(
            TelegramMessage.create(
                tenant_id=ctx_b.tenant_id,
                chat_id=chat_b.id,
                telegram_message_id=100 + i,
                text=f"Database entry number {i} for tenant B with database keyword",
                normalized_text=f"database entry number {i} for tenant b with database keyword",
                message_date=now,
                content_hash=f"hb_{i}",
            )
        )
    repo.upsert_messages(ctx_b, b_messages)

    table_b = repo._get_or_create_tenant_fts_table(ctx_b.tenant_id)
    assert table_a != table_b  # Dedicated table per tenant

    # Re-measure Tenant A BM25 score
    rows_after = repo._conn.execute(sql).fetchall()
    scores_after = {r[0]: r[1] for r in rows_after}

    diff_1 = abs(scores_before[m1.id] - scores_after[m1.id])
    diff_2 = abs(scores_before[m2.id] - scores_after[m2.id])

    # Exactly 0.00000000 delta guaranteed (ARCH-9D-02)
    assert diff_1 == 0.0, f"Expected 0.0 delta, got {diff_1}"
    assert diff_2 == 0.0, f"Expected 0.0 delta, got {diff_2}"

    # Verify search service integration
    search_service = TenantSearchService(repo, InMemoryTenantVectorStore())
    candidates = search_service.search_lexical(ctx_a, "database", limit=5)
    assert len(candidates) == 2


def test_arch_9d_02_tenant_lifecycle_cleanup(
    repo: SQLiteTenantRepository,
    tenant_pair: tuple[TenantContext, TenantContext],
):
    ctx_a, _ = tenant_pair
    now = datetime.now(UTC)

    chat_a = TelegramChat.create(ctx_a.tenant_id, 1001, "Chat A", selected_for_sync=True)
    repo.upsert_chat(ctx_a, chat_a)
    msg = TelegramMessage.create(
        tenant_id=ctx_a.tenant_id,
        chat_id=chat_a.id,
        telegram_message_id=1,
        text="Indexing metrics test message",
        normalized_text="indexing metrics test message",
        message_date=now,
        content_hash="h_metrics",
    )
    repo.upsert_messages(ctx_a, [msg])

    # Check indexing status counts from dedicated table
    status = repo.get_indexing_status(ctx_a)
    assert status.total_messages == 1
    assert status.keyword_indexed == 1

    # Verify registry entry exists
    tbl_name = repo._get_or_create_tenant_fts_table(ctx_a.tenant_id)
    cur = repo._conn.execute(
        "SELECT COUNT(*) FROM tenant_fts_registry WHERE tenant_id = ?",
        (ctx_a.tenant_id,),
    )
    assert cur.fetchone()[0] == 1

    # Cascade delete tenant data
    counts = repo.delete_tenant_data(ctx_a)
    assert counts.get("tenant_fts_table_dropped") == 1

    # Registry entry must be removed
    cur = repo._conn.execute(
        "SELECT COUNT(*) FROM tenant_fts_registry WHERE tenant_id = ?",
        (ctx_a.tenant_id,),
    )
    assert cur.fetchone()[0] == 0

    # Table must be dropped from SQLite
    cur = repo._conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?",
        (tbl_name,),
    )
    assert cur.fetchone()[0] == 0
