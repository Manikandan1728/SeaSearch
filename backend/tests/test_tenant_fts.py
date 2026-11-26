"""
backend/tests/test_tenant_fts.py — Tests for Tenant-Scoped SQLite FTS5 Keyword Indexing.

Verifies:
1. Message text is indexed into telegram_messages_fts on upsert.
2. Query sanitization prevents FTS5 syntax errors.
3. Strict tenant isolation: Tenant A cannot search Tenant B's FTS5 index.
4. Message deletion cleans up FTS5 entries.
"""

from __future__ import annotations

from datetime import UTC, datetime
import sqlite3
import pytest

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
from backend.app.tenants.search_adapter import sanitize_fts_query


@pytest.fixture
def repo() -> SQLiteTenantRepository:
    conn = sqlite3.connect(":memory:")
    return SQLiteTenantRepository(conn)


@pytest.fixture
def tenant_pair(repo: SQLiteTenantRepository) -> tuple[TenantContext, TenantContext]:
    u_a, t_a = repo.get_or_create_user_and_tenant(telegram_user_id=101)
    u_b, t_b = repo.get_or_create_user_and_tenant(telegram_user_id=102)
    return (
        TenantContext(tenant_id=t_a.id, user_id=u_a.id, telegram_user_id=u_a.telegram_user_id),
        TenantContext(tenant_id=t_b.id, user_id=u_b.id, telegram_user_id=u_b.telegram_user_id),
    )


def test_fts_query_sanitization():
    # Various special characters that would crash raw FTS5 MATCH
    raw1 = 'fastapi "search" AND OR NOT * - ^ [test]'
    sanitized1 = sanitize_fts_query(raw1)
    assert "fastapi" in sanitized1
    assert "search" in sanitized1
    assert "test" in sanitized1
    assert "[" not in sanitized1

    # Empty and whitespace
    assert sanitize_fts_query("") == ""
    assert sanitize_fts_query("   !@#$%   ") == ""


def test_fts_indexing_and_tenant_isolation(
    repo: SQLiteTenantRepository,
    tenant_pair: tuple[TenantContext, TenantContext],
):
    ctx_a, ctx_b = tenant_pair
    now = datetime.now(UTC)

    # Setup chats
    chat_a = TelegramChat.create(ctx_a.tenant_id, 1, "Chat A", selected_for_sync=True)
    chat_b = TelegramChat.create(ctx_b.tenant_id, 2, "Chat B", selected_for_sync=True)
    repo.upsert_chat(ctx_a, chat_a)
    repo.upsert_chat(ctx_b, chat_b)

    # Insert message for Tenant A containing unique token
    msg_a = TelegramMessage.create(
        tenant_id=ctx_a.tenant_id,
        chat_id=chat_a.id,
        telegram_message_id=1,
        text="SpecialSecretKeyword release announcement for SeaSearch",
        normalized_text="specialsecretkeyword release announcement for seasearch",
        message_date=now,
        content_hash="h_a",
    )
    repo.upsert_messages(ctx_a, [msg_a])

    # Insert message for Tenant B containing another token
    msg_b = TelegramMessage.create(
        tenant_id=ctx_b.tenant_id,
        chat_id=chat_b.id,
        telegram_message_id=2,
        text="Normal message for tenant B without secrets",
        normalized_text="normal message for tenant b without secrets",
        message_date=now,
        content_hash="h_b",
    )
    repo.upsert_messages(ctx_b, [msg_b])

    # 1. Search for SpecialSecretKeyword as Tenant A -> matches
    q_sanitized = sanitize_fts_query("SpecialSecretKeyword")
    cursor = repo._conn.execute(
        """
        SELECT m.id, fts.tenant_id
        FROM telegram_messages_fts fts
        JOIN telegram_messages m ON fts.message_id = m.id AND fts.tenant_id = m.tenant_id
        WHERE telegram_messages_fts MATCH ? AND fts.tenant_id = ?
        """,
        (q_sanitized, ctx_a.tenant_id),
    )
    results_a = cursor.fetchall()
    assert len(results_a) == 1
    assert results_a[0]["id"] == msg_a.id

    # 2. Search for SpecialSecretKeyword as Tenant B -> 0 matches (strict isolation)
    cursor = repo._conn.execute(
        """
        SELECT m.id, fts.tenant_id
        FROM telegram_messages_fts fts
        JOIN telegram_messages m ON fts.message_id = m.id AND fts.tenant_id = m.tenant_id
        WHERE telegram_messages_fts MATCH ? AND fts.tenant_id = ?
        """,
        (q_sanitized, ctx_b.tenant_id),
    )
    results_b = cursor.fetchall()
    assert len(results_b) == 0

    # 3. Delete message for Tenant A -> FTS5 cleaned up
    repo.delete_messages(ctx_a, [msg_a.id])
    cursor = repo._conn.execute(
        "SELECT * FROM telegram_messages_fts WHERE tenant_id = ? AND message_id = ?",
        (ctx_a.tenant_id, msg_a.id),
    )
    assert len(cursor.fetchall()) == 0
