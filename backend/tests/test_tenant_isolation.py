"""
backend/tests/test_tenant_isolation.py — Pure Synchronous Offline Tenant Isolation Tests.

Validates the implementation of Phase 9A:
1. Multi-User Identity and Tenant Creation
2. Server-Side Tenant Context Resolution and Forgery Prevention
3. SQLite Relational Tenant Isolation (Chats, Messages, Sync Jobs)
4. Cross-Tenant Leakage and Overwrite Prevention
5. Cascade Purge of Tenant Data Without Cross-Tenant Impact
6. Tenant-Isolated Vector Storage (InMemory and Chroma partitions)
7. Tenant-Scoped Hybrid Search (RRF) Isolation
8. API Contract Serialization and Strict Validation
9. Benchmark / Production Separation Guards
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import sqlite3
import pytest
from unittest.mock import MagicMock

from backend.app.api.contracts import (
    AccountDisconnectResponse,
    ChatListResponse,
    ChatSelectionRequest,
    ChatSelectionResponse,
    DataDeletionRequest,
    DataDeletionResponse,
    SearchQueryRequest,
    SearchQueryResponse,
    SyncCancelRequest,
    SyncJobDTO,
    SyncJobResponse,
    SyncStartRequest,
    SyncStatusResponse,
    TelegramChatDTO,
    TenantSearchResultDTO,
    UserProfileResponse,
    UserSettingsResponse,
)
from backend.app.auth.schemas import AuthenticatedUser
from backend.app.auth.session import WebSession
from backend.app.tenants.context import (
    TenantContext,
    TenantContextError,
    TenantMismatchError,
    TenantUnauthenticatedError,
)
from backend.app.tenants.models import (
    ChatSyncStatus,
    ChatType,
    IndexStatus,
    MessageIndexState,
    SyncJob,
    SyncJobStatus,
    TelegramChat,
    TelegramMessage,
    Tenant,
    TenantStatus,
    User,
    UserStatus,
)
from backend.app.tenants.repository import SQLiteTenantRepository
from backend.app.tenants.search_adapter import TenantSearchService
from backend.app.tenants.vector_store import (
    ChromaTenantVectorStore,
    InMemoryTenantVectorStore,
    TenantVectorQueryResult,
    TenantVectorRecord,
)


@pytest.fixture
def memory_repo() -> SQLiteTenantRepository:
    """Fixture providing an isolated in-memory SQLite tenant repository."""
    conn = sqlite3.connect(":memory:")
    repo = SQLiteTenantRepository(conn)
    return repo


@pytest.fixture
def tenant_fixture_pair(memory_repo: SQLiteTenantRepository) -> tuple[TenantContext, TenantContext]:
    """Fixture creating two distinct users and tenants (Tenant A and Tenant B)."""
    user_a, tenant_a = memory_repo.get_or_create_user_and_tenant(
        telegram_user_id=11111111,
        username="alice_telegram",
        display_name="Alice",
    )
    user_b, tenant_b = memory_repo.get_or_create_user_and_tenant(
        telegram_user_id=22222222,
        username="bob_telegram",
        display_name="Bob",
    )

    ctx_a = TenantContext(
        tenant_id=tenant_a.id,
        user_id=user_a.id,
        telegram_user_id=user_a.telegram_user_id,
        is_authenticated=True,
    )
    ctx_b = TenantContext(
        tenant_id=tenant_b.id,
        user_id=user_b.id,
        telegram_user_id=user_b.telegram_user_id,
        is_authenticated=True,
    )
    return ctx_a, ctx_b


# ============================================================================== #
# Part 1: Identity and Tenant Context Resolution
# ============================================================================== #

class TestIdentityAndTenantContext:
    def test_get_or_create_user_and_tenant_is_idempotent(self, memory_repo: SQLiteTenantRepository):
        user1, tenant1 = memory_repo.get_or_create_user_and_tenant(
            telegram_user_id=987654321,
            username="test_owner",
            display_name="Test Owner",
        )
        assert user1.telegram_user_id == 987654321
        assert tenant1.owner_user_id == user1.id

        # Re-fetching returns exact same records
        user2, tenant2 = memory_repo.get_or_create_user_and_tenant(telegram_user_id=987654321)
        assert user2.id == user1.id
        assert tenant2.id == tenant1.id

    def test_tenant_context_assert_ownership_enforcement(self, tenant_fixture_pair):
        ctx_a, ctx_b = tenant_fixture_pair
        # Matching tenant succeeds
        ctx_a.assert_ownership(ctx_a.tenant_id)

        # Mismatched tenant raises TenantMismatchError
        with pytest.raises(TenantMismatchError, match="Tenant isolation breach prevented"):
            ctx_a.assert_ownership(ctx_b.tenant_id)

    def test_tenant_context_resolution_from_active_session(self):
        now = datetime.now(UTC)
        session = WebSession(
            session_id="sess_12345",
            token_hash="hash_abc",
            user_id="user_uuid_001",
            telegram_user_id=55667788,
            created_at=now,
            expires_at=now + timedelta(hours=1),
            last_accessed_at=now,
            is_revoked=False,
        )
        ctx = TenantContext.from_session(session=session, tenant_id="tenant_uuid_999")
        assert ctx.user_id == "user_uuid_001"
        assert ctx.tenant_id == "tenant_uuid_999"
        assert ctx.telegram_user_id == 55667788
        assert ctx.is_authenticated is True

    def test_tenant_context_resolution_rejects_revoked_session(self):
        now = datetime.now(UTC)
        session = WebSession(
            session_id="sess_revoked",
            token_hash="hash_rev",
            user_id="user_uuid_001",
            telegram_user_id=55667788,
            created_at=now,
            expires_at=now + timedelta(hours=1),
            last_accessed_at=now,
            is_revoked=True,
        )
        with pytest.raises(TenantUnauthenticatedError, match="revoked session"):
            TenantContext.from_session(session=session, tenant_id="tenant_uuid_999")

    def test_tenant_context_resolution_rejects_empty_tenant_id(self):
        now = datetime.now(UTC)
        session = WebSession(
            session_id="sess_valid",
            token_hash="hash_val",
            user_id="user_uuid_001",
            telegram_user_id=55667788,
            created_at=now,
            expires_at=now + timedelta(hours=1),
            last_accessed_at=now,
            is_revoked=False,
        )
        with pytest.raises(TenantContextError, match="cannot be empty"):
            TenantContext.from_session(session=session, tenant_id="   ")


# ============================================================================== #
# Part 2: SQLite Relational Tenant Isolation
# ============================================================================== #

class TestSqliteTenantIsolation:
    def test_chats_isolation(self, memory_repo: SQLiteTenantRepository, tenant_fixture_pair):
        ctx_a, ctx_b = tenant_fixture_pair

        # Create Chat for Tenant A
        chat_a = TelegramChat.create(
            tenant_id=ctx_a.tenant_id,
            telegram_chat_id=-100111222,
            title="Alice Private Channel",
            selected_for_sync=True,
        )
        memory_repo.upsert_chat(ctx_a, chat_a)

        # Create Chat for Tenant B
        chat_b = TelegramChat.create(
            tenant_id=ctx_b.tenant_id,
            telegram_chat_id=-100333444,
            title="Bob Tech News",
            selected_for_sync=False,
        )
        memory_repo.upsert_chat(ctx_b, chat_b)

        # Tenant A can only see Alice's chat
        a_chats = memory_repo.list_chats(ctx_a)
        assert len(a_chats) == 1
        assert a_chats[0].title == "Alice Private Channel"
        assert a_chats[0].tenant_id == ctx_a.tenant_id

        # Tenant B can only see Bob's chat
        b_chats = memory_repo.list_chats(ctx_b)
        assert len(b_chats) == 1
        assert b_chats[0].title == "Bob Tech News"
        assert b_chats[0].tenant_id == ctx_b.tenant_id

        # Cross-tenant upsert attempt fails closed
        with pytest.raises(TenantMismatchError):
            memory_repo.upsert_chat(ctx_a, chat_b)

    def test_messages_isolation_and_foreign_keys(
        self, memory_repo: SQLiteTenantRepository, tenant_fixture_pair
    ):
        ctx_a, ctx_b = tenant_fixture_pair

        # Register chats
        chat_a = TelegramChat.create(tenant_id=ctx_a.tenant_id, telegram_chat_id=101, title="Chat A")
        chat_b = TelegramChat.create(tenant_id=ctx_b.tenant_id, telegram_chat_id=202, title="Chat B")
        memory_repo.upsert_chat(ctx_a, chat_a)
        memory_repo.upsert_chat(ctx_b, chat_b)

        now = datetime.now(UTC)
        msg_a = TelegramMessage.create(
            tenant_id=ctx_a.tenant_id,
            chat_id=chat_a.id,
            telegram_message_id=1,
            text="Alice secret financial message",
            normalized_text="alice secret financial message",
            message_date=now,
        )
        msg_b = TelegramMessage.create(
            tenant_id=ctx_b.tenant_id,
            chat_id=chat_b.id,
            telegram_message_id=1,  # Same Telegram message ID allowed because of tenant scoping
            text="Bob general discussion",
            normalized_text="bob general discussion",
            message_date=now,
        )

        memory_repo.upsert_messages(ctx_a, [msg_a])
        memory_repo.upsert_messages(ctx_b, [msg_b])

        # Tenant A cannot read Tenant B's message
        assert memory_repo.get_message(ctx_a, msg_b.id) is None
        assert memory_repo.get_message(ctx_b, msg_a.id) is None

        # Tenant A's listing only returns Tenant A's message
        a_msgs = memory_repo.list_messages(ctx_a)
        assert len(a_msgs) == 1
        assert a_msgs[0].id == msg_a.id

        # Cross-tenant overwrite attempt raises TenantMismatchError
        with pytest.raises(TenantMismatchError):
            memory_repo.upsert_messages(ctx_a, [msg_b])

    def test_sync_jobs_isolation(self, memory_repo: SQLiteTenantRepository, tenant_fixture_pair):
        ctx_a, ctx_b = tenant_fixture_pair

        job_a = memory_repo.create_sync_job(ctx_a, checkpoint_json='{"last_id": 100}')
        job_b = memory_repo.create_sync_job(ctx_b, checkpoint_json='{"last_id": 500}')

        assert memory_repo.get_sync_job(ctx_a, job_a.id) is not None
        assert memory_repo.get_sync_job(ctx_a, job_b.id) is None

        a_jobs = memory_repo.list_sync_jobs(ctx_a)
        assert len(a_jobs) == 1
        assert a_jobs[0].id == job_a.id

    def test_tenant_data_cascade_deletion(
        self, memory_repo: SQLiteTenantRepository, tenant_fixture_pair
    ):
        ctx_a, ctx_b = tenant_fixture_pair

        # Setup data for both tenants
        chat_a = memory_repo.upsert_chat(
            ctx_a, TelegramChat.create(ctx_a.tenant_id, 10, "Chat A")
        )
        chat_b = memory_repo.upsert_chat(
            ctx_b, TelegramChat.create(ctx_b.tenant_id, 20, "Chat B")
        )

        msg_a = TelegramMessage.create(ctx_a.tenant_id, chat_a.id, 1, "Msg A", "msg a", datetime.now(UTC))
        msg_b = TelegramMessage.create(ctx_b.tenant_id, chat_b.id, 1, "Msg B", "msg b", datetime.now(UTC))
        memory_repo.upsert_messages(ctx_a, [msg_a])
        memory_repo.upsert_messages(ctx_b, [msg_b])

        memory_repo.create_sync_job(ctx_a)
        memory_repo.create_sync_job(ctx_b)

        # Delete all data for Tenant A
        counts = memory_repo.delete_tenant_data(ctx_a)
        assert counts["telegram_messages"] == 1
        assert counts["telegram_chats"] == 1
        assert counts["sync_jobs"] == 1

        # Tenant A has 0 records left
        assert len(memory_repo.list_chats(ctx_a)) == 0
        assert len(memory_repo.list_messages(ctx_a)) == 0
        assert len(memory_repo.list_sync_jobs(ctx_a)) == 0

        # Tenant B remains completely intact
        assert len(memory_repo.list_chats(ctx_b)) == 1
        assert len(memory_repo.list_messages(ctx_b)) == 1
        assert len(memory_repo.list_sync_jobs(ctx_b)) == 1


# ============================================================================== #
# Part 3: Tenant-Isolated Vector Storage
# ============================================================================== #

class TestVectorStorageIsolation:
    def test_in_memory_vector_store_isolation(self, tenant_fixture_pair):
        ctx_a, ctx_b = tenant_fixture_pair
        store = InMemoryTenantVectorStore()

        # Insert vector for Tenant A
        store.upsert_vectors(
            ctx_a,
            [
                TenantVectorRecord(
                    tenant_id=ctx_a.tenant_id,
                    message_id="msg_a_1",
                    chat_id="chat_a",
                    embedding=[1.0, 0.0, 0.0],
                )
            ],
        )

        # Insert vector for Tenant B
        store.upsert_vectors(
            ctx_b,
            [
                TenantVectorRecord(
                    tenant_id=ctx_b.tenant_id,
                    message_id="msg_b_1",
                    chat_id="chat_b",
                    embedding=[1.0, 0.0, 0.0],
                )
            ],
        )

        # Query Tenant A: matches msg_a_1, NEVER returns msg_b_1
        results_a = store.query_vectors(ctx_a, query_embedding=[1.0, 0.0, 0.0], limit=5)
        assert len(results_a) == 1
        assert results_a[0].message_id == "msg_a_1"

        # Query Tenant B: matches msg_b_1, NEVER returns msg_a_1
        results_b = store.query_vectors(ctx_b, query_embedding=[1.0, 0.0, 0.0], limit=5)
        assert len(results_b) == 1
        assert results_b[0].message_id == "msg_b_1"

        # Deleting Tenant A's partition leaves Tenant B unaffected
        store.delete_tenant_vectors(ctx_a)
        assert len(store.query_vectors(ctx_a, query_embedding=[1.0, 0.0, 0.0])) == 0
        assert len(store.query_vectors(ctx_b, query_embedding=[1.0, 0.0, 0.0])) == 1

    def test_chroma_vector_store_double_isolation(self, tenant_fixture_pair):
        ctx_a, ctx_b = tenant_fixture_pair

        # Mock Chroma client verifying tenant partition isolation
        mock_client = MagicMock()
        mock_col_a = MagicMock()
        mock_col_b = MagicMock()

        def get_or_create(name, metadata):
            if ctx_a.tenant_id in metadata["tenant_id"]:
                return mock_col_a
            return mock_col_b

        mock_client.get_or_create_collection.side_effect = get_or_create
        mock_client.get_collection.side_effect = lambda name: mock_col_a if "tenant_" in name else mock_col_b

        # Configure query return on collection A
        mock_col_a.query.return_value = {
            "ids": [["msg_a_1"]],
            "distances": [[0.05]],
            "metadatas": [[{"chat_id": "chat_a", "tenant_id": ctx_a.tenant_id}]],
        }

        store = ChromaTenantVectorStore(mock_client)
        results = store.query_vectors(ctx_a, query_embedding=[0.1, 0.2, 0.3])

        assert len(results) == 1
        assert results[0].message_id == "msg_a_1"
        # Assert where-clause filtered strictly by tenant_id
        _, kwargs = mock_col_a.query.call_args
        assert kwargs["where"] == {"tenant_id": ctx_a.tenant_id}


# ============================================================================== #
# Part 4: Tenant-Scoped Hybrid Search (RRF)
# ============================================================================== #

class TestTenantHybridSearch:
    def test_tenant_search_service_fuses_and_isolates(
        self, memory_repo: SQLiteTenantRepository, tenant_fixture_pair
    ):
        ctx_a, ctx_b = tenant_fixture_pair
        vector_store = InMemoryTenantVectorStore()
        search_service = TenantSearchService(memory_repo, vector_store)

        # Setup data for Tenant A
        chat_a = memory_repo.upsert_chat(ctx_a, TelegramChat.create(ctx_a.tenant_id, 1, "Chat A"))
        msg_a = TelegramMessage.create(
            ctx_a.tenant_id,
            chat_a.id,
            1,
            "Urgent project deadline next Friday",
            "urgent project deadline next friday",
            datetime.now(UTC),
            original_link="https://t.me/c/1/1",
        )
        memory_repo.upsert_messages(ctx_a, [msg_a])
        vector_store.upsert_vectors(
            ctx_a,
            [
                TenantVectorRecord(
                    tenant_id=ctx_a.tenant_id,
                    message_id=msg_a.id,
                    chat_id=chat_a.id,
                    embedding=[0.9, 0.1, 0.0],
                )
            ],
        )

        # Setup identical keyword data for Tenant B
        chat_b = memory_repo.upsert_chat(ctx_b, TelegramChat.create(ctx_b.tenant_id, 2, "Chat B"))
        msg_b = TelegramMessage.create(
            ctx_b.tenant_id,
            chat_b.id,
            2,
            "Urgent Bob secret conversation",
            "urgent bob secret conversation",
            datetime.now(UTC),
            original_link="https://t.me/c/2/2",
        )
        memory_repo.upsert_messages(ctx_b, [msg_b])
        vector_store.upsert_vectors(
            ctx_b,
            [
                TenantVectorRecord(
                    tenant_id=ctx_b.tenant_id,
                    message_id=msg_b.id,
                    chat_id=chat_b.id,
                    embedding=[0.9, 0.1, 0.0],
                )
            ],
        )

        # Execute hybrid search under Tenant A
        results_a = search_service.search_hybrid(
            context=ctx_a,
            query="urgent deadline",
            query_embedding=[0.9, 0.1, 0.0],
        )

        assert len(results_a) == 1
        assert results_a[0].message_id == msg_a.id
        assert "Urgent project deadline" in results_a[0].message_preview
        assert results_a[0].original_telegram_link == "https://t.me/c/1/1"
        # Verify Tenant B's message was NEVER included
        assert all(r.message_id != msg_b.id for r in results_a)


# ============================================================================== #
# Part 5: API Contracts Validation
# ============================================================================== #

class TestApiContracts:
    def test_user_profile_response(self):
        resp = UserProfileResponse(
            user_id="user_123",
            telegram_user_id=888888,
            username="test_user",
            display_name="Tester",
            tenant_id="tenant_456",
            is_authenticated=True,
            total_indexed_chats=3,
            total_indexed_messages=120,
        )
        data = resp.model_dump()
        assert data["user_id"] == "user_123"
        assert data["tenant_id"] == "tenant_456"
        assert "password" not in data
        assert "token" not in data

    def test_search_contracts(self):
        req = SearchQueryRequest(query="telegram search", limit=10)
        assert req.limit == 10
        assert req.mode == "hybrid"

        with pytest.raises(ValueError):
            # Exceeding limit range fails validation
            SearchQueryRequest(query="test", limit=500)

    def test_data_deletion_contracts(self):
        req = DataDeletionRequest(confirm_deletion=True)
        assert req.confirm_deletion is True

        resp = DataDeletionResponse(
            tenant_id="t_001",
            messages_deleted=50,
            vectors_deleted=50,
            chats_deleted=2,
            status="purged",
        )
        assert resp.messages_deleted == 50
        assert resp.status == "purged"


# ============================================================================== #
# Part 6: Benchmark & Production Separation Guards
# ============================================================================== #

class TestBenchmarkProductionSeparation:
    def test_protected_paths_are_not_default_production_destinations(self, monkeypatch):
        from backend.app.core.config import Settings

        # Clean settings without active .env live overrides
        monkeypatch.delenv("TELEGRAM_AUTH_PROVIDER", raising=False)
        monkeypatch.delenv("TELEGRAM_LIVE_AUTH_ENABLED", raising=False)
        s = Settings(_env_file=None)
        assert "seasearch.db" not in s.sqlite_db_path or "pilot" not in s.sqlite_db_path
        # Vector store defaults
        assert s.chroma_collection != "seasearch_benchmark_v1"
        assert s.telegram_auth_provider == "mock"
        assert s.telegram_live_auth_enabled is False
