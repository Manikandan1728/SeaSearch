"""
backend/tests/test_tenant_backend_integration.py — Offline Tenant Backend Integration Tests.

Validates the Phase 9B server-side tenant integration:
1. WebSession to TenantContext resolution via get_current_tenant_context.
2. Stable and idempotent User and Tenant resolution.
3. Rejection of unauthenticated or revoked sessions.
4. GET /api/me response structure and secret exclusion.
5. Strict cross-tenant isolation and ownership enforcement.
6. Mock provider defaults and protected dataset safety.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import sqlite3
import pytest
from fastapi import HTTPException

from backend.app.api.contracts import UserProfileResponse
from backend.app.api.routes.me import get_current_user_profile
from backend.app.auth.schemas import AuthenticatedUser
from backend.app.auth.session import WebSession
from backend.app.core.config import Settings
from backend.app.tenants.context import TenantContext, TenantMismatchError
from backend.app.tenants.dependencies import get_current_tenant_context
from backend.app.tenants.models import TelegramChat
from backend.app.tenants.repository import SQLiteTenantRepository


@pytest.fixture
def memory_repo() -> SQLiteTenantRepository:
    """Fixture providing an isolated in-memory SQLite tenant repository."""
    conn = sqlite3.connect(":memory:")
    return SQLiteTenantRepository(conn)


@pytest.fixture
def mock_session_alice() -> WebSession:
    """Fixture representing an authenticated session for Alice."""
    now = datetime.now(UTC)
    user = AuthenticatedUser(
        user_id="usr_1001",
        telegram_user_id=1001,
        phone_number_masked="+1202***0123",
        username="alice_dev",
        first_name="Alice",
    )
    return WebSession(
        session_id="ss_alice_12345",
        token_hash="hash_alice",
        user_id="usr_1001",
        telegram_user_id=1001,
        created_at=now,
        expires_at=now + timedelta(hours=24),
        last_accessed_at=now,
        is_revoked=False,
        csrf_token="csrf_token_alice_xyz",
        user=user,
    )


@pytest.fixture
def mock_session_bob() -> WebSession:
    """Fixture representing an authenticated session for Bob."""
    now = datetime.now(UTC)
    user = AuthenticatedUser(
        user_id="usr_2002",
        telegram_user_id=2002,
        phone_number_masked="+1202***9999",
        username="bob_sec",
        first_name="Bob",
    )
    return WebSession(
        session_id="ss_bob_67890",
        token_hash="hash_bob",
        user_id="usr_2002",
        telegram_user_id=2002,
        created_at=now,
        expires_at=now + timedelta(hours=24),
        last_accessed_at=now,
        is_revoked=False,
        csrf_token="csrf_token_bob_abc",
        user=user,
    )


class TestTenantContextResolution:
    def test_authenticated_session_resolves_tenant_context(
        self, memory_repo: SQLiteTenantRepository, mock_session_alice: WebSession
    ):
        ctx = get_current_tenant_context(
            session=mock_session_alice,
            tenant_repo=memory_repo,
        )
        assert isinstance(ctx, TenantContext)
        assert ctx.user_id == mock_session_alice.user_id
        assert ctx.telegram_user_id == 1001
        assert ctx.is_authenticated is True
        assert ctx.tenant_id is not None
        assert len(ctx.tenant_id) > 10

    def test_tenant_context_resolution_is_stable_and_idempotent(
        self, memory_repo: SQLiteTenantRepository, mock_session_alice: WebSession
    ):
        ctx1 = get_current_tenant_context(session=mock_session_alice, tenant_repo=memory_repo)
        ctx2 = get_current_tenant_context(session=mock_session_alice, tenant_repo=memory_repo)

        # Re-resolving across requests returns exact same tenant_id and user_id
        assert ctx1.tenant_id == ctx2.tenant_id
        assert ctx1.user_id == ctx2.user_id

    def test_revoked_session_raises_unauthorized(
        self, memory_repo: SQLiteTenantRepository, mock_session_alice: WebSession
    ):
        mock_session_alice.is_revoked = True
        with pytest.raises(HTTPException) as exc_info:
            get_current_tenant_context(session=mock_session_alice, tenant_repo=memory_repo)
        assert exc_info.value.status_code == 401

    def test_missing_telegram_identity_raises_unauthorized(
        self, memory_repo: SQLiteTenantRepository, mock_session_alice: WebSession
    ):
        mock_session_alice.telegram_user_id = 0
        with pytest.raises(HTTPException) as exc_info:
            get_current_tenant_context(session=mock_session_alice, tenant_repo=memory_repo)
        assert exc_info.value.status_code == 401
        assert "Session lacks verified Telegram identity" in exc_info.value.detail

    def test_cross_tenant_isolation_between_alice_and_bob(
        self,
        memory_repo: SQLiteTenantRepository,
        mock_session_alice: WebSession,
        mock_session_bob: WebSession,
    ):
        ctx_alice = get_current_tenant_context(session=mock_session_alice, tenant_repo=memory_repo)
        ctx_bob = get_current_tenant_context(session=mock_session_bob, tenant_repo=memory_repo)

        assert ctx_alice.tenant_id != ctx_bob.tenant_id
        assert ctx_alice.user_id != ctx_bob.user_id

        # Alice cannot assert ownership over Bob's tenant
        with pytest.raises(TenantMismatchError):
            ctx_alice.assert_ownership(ctx_bob.tenant_id)


class TestGetMyProfileEndpoint:
    def test_get_current_user_profile_response(
        self, memory_repo: SQLiteTenantRepository, mock_session_alice: WebSession
    ):
        ctx = get_current_tenant_context(session=mock_session_alice, tenant_repo=memory_repo)

        # Add one authorized chat for Alice
        chat = TelegramChat.create(
            tenant_id=ctx.tenant_id,
            telegram_chat_id=12345,
            title="Alice Dev Notes",
            selected_for_sync=True,
        )
        memory_repo.upsert_chat(ctx, chat)

        profile: UserProfileResponse = get_current_user_profile(
            context=ctx,
            session=mock_session_alice,
            tenant_repo=memory_repo,
        )

        assert profile.user_id == ctx.user_id
        assert profile.tenant_id == ctx.tenant_id
        assert profile.telegram_user_id == 1001
        assert profile.username == "alice_dev"
        assert profile.display_name == "Alice"
        assert profile.is_authenticated is True
        assert profile.total_indexed_chats == 1
        assert profile.total_indexed_messages == 0

        # Verify nested DTOs match
        assert profile.user is not None
        assert profile.user.id == ctx.user_id
        assert profile.tenant is not None
        assert profile.tenant.id == ctx.tenant_id

        # Verify sensitive secrets are never serialized
        data = profile.model_dump()
        assert "password" not in data
        assert "token" not in data
        assert "session" not in data
        assert "proof" not in data


class TestEnvironmentSafetyAndMockDefaults:
    def test_mock_provider_defaults_preserved(self):
        settings = Settings()
        assert settings.telegram_auth_provider == "mock"
        assert settings.telegram_live_auth_enabled is False

    def test_protected_databases_not_default_paths(self):
        settings = Settings()
        # Protected benchmark paths must not be configured as active tenant paths
        assert "pilot" not in settings.sqlite_db_path or "seasearch.db" not in settings.sqlite_db_path
