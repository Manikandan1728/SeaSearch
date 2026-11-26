"""
backend/tests/test_sync_engine.py — Unit Tests for Chat Discovery, User Consent, Resumable Checkpoints, and Sync Isolation.

Strictly offline:
- Zero live Telegram network or MTProto calls.
- Pure synchronous execution with in-memory SQLite (zero asyncio/event-loop hazards).
- Tests isolation, consent enforcement, resumable checkpoints, FloodWait, and cancellation.
"""

from __future__ import annotations

from datetime import UTC, datetime
import json
import sqlite3
import pytest

from backend.app.sync.normalization import compute_content_hash, normalize_message
from backend.app.sync.service import ChatDiscoveryService, SyncEngine
from backend.app.telegram.data_source import (
    DiscoveredMessage,
    FakeFloodWaitError,
    FakeTelegramDataSource,
)
from backend.app.tenants.context import TenantContext
from backend.app.tenants.models import (
    ChatSyncStatus,
    ChatType,
    SyncJobStatus,
    TelegramChat,
)
from backend.app.tenants.repository import SQLiteTenantRepository


def _make_context(user_id: str, tenant_id: str, telegram_user_id: int) -> TenantContext:
    return TenantContext(
        tenant_id=tenant_id,
        user_id=user_id,
        telegram_user_id=telegram_user_id,
        is_authenticated=True,
    )


@pytest.fixture
def repo() -> SQLiteTenantRepository:
    """Provide an in-memory SQLite repository initialized with tenant schema."""
    conn = sqlite3.connect(":memory:")
    return SQLiteTenantRepository(conn)


@pytest.fixture
def fake_source() -> FakeTelegramDataSource:
    return FakeTelegramDataSource()


# --------------------------------------------------------------------------- #
# 1. Message Normalization and Content Hashing Tests
# --------------------------------------------------------------------------- #

def test_message_normalization():
    raw = " Hello   World! \u200b\x00\x08 \n\n\n\nParagraph   two. "
    normalized = normalize_message(raw)
    assert "\u200b" not in normalized
    assert "\x00" not in normalized
    assert "\x08" not in normalized
    assert "Hello World!" in normalized
    assert "\n\nParagraph two." in normalized
    assert normalized.startswith("Hello")
    assert normalized.endswith("Paragraph two.")


def test_normalization_with_caption():
    text = "Photo title"
    caption = "Detailed caption explaining image"
    combined = normalize_message(text, caption)
    assert "Photo title" in combined
    assert "Detailed caption explaining image" in combined
    assert "\n\n" in combined


def test_deterministic_content_hash():
    d = datetime(2026, 11, 23, 12, 0, 0, tzinfo=UTC)
    h1 = compute_content_hash("Hello World", None, 1001, d)
    h2 = compute_content_hash("Hello World", None, 1001, d)
    h3 = compute_content_hash("Hello World!", None, 1001, d)
    assert h1 == h2
    assert h1 != h3


# --------------------------------------------------------------------------- #
# 2. Fake Data Source Tests
# --------------------------------------------------------------------------- #

def test_fake_data_source_account_fixtures(fake_source):
    alice_chats = fake_source.list_chats(1001)
    bob_chats = fake_source.list_chats(2002)

    assert len(alice_chats) >= 3
    assert len(bob_chats) >= 2

    alice_ids = {c.telegram_chat_id for c in alice_chats}
    bob_ids = {c.telegram_chat_id for c in bob_chats}
    assert alice_ids.isdisjoint(bob_ids), "Alice and Bob must not share chat IDs in synthetic fixtures"


def test_fake_data_source_pagination(fake_source):
    # Fetch batch 1 (min_id=0, limit=10)
    batch1 = fake_source.fetch_messages(1001, -1001111111111, min_id=0, limit=10)
    assert len(batch1) == 10
    assert batch1[0].telegram_message_id == 1
    assert batch1[-1].telegram_message_id == 10

    # Fetch batch 2 (min_id=10, limit=10)
    batch2 = fake_source.fetch_messages(1001, -1001111111111, min_id=10, limit=10)
    assert len(batch2) == 10
    assert batch2[0].telegram_message_id == 11
    assert batch2[-1].telegram_message_id == 20


# --------------------------------------------------------------------------- #
# 3. Chat Discovery Service & User Consent Enforcement Tests
# --------------------------------------------------------------------------- #

def test_chat_discovery_defaults_to_unselected_consent(repo, fake_source):
    user, tenant = repo.get_or_create_user_and_tenant(1001, "alice", "Alice")
    ctx = _make_context(user.id, tenant.id, 1001)

    discovery = ChatDiscoveryService(fake_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)

    assert len(chats) >= 3
    for c in chats:
        assert c.selected_for_sync is False, "Discovered chat MUST NOT be auto-selected (consent required)"

    # Verify persisted in repository
    persisted = repo.list_chats(ctx)
    assert len(persisted) == len(chats)
    assert all(not p.selected_for_sync for p in persisted)


def test_re_discovery_preserves_user_consent(repo, fake_source):
    user, tenant = repo.get_or_create_user_and_tenant(1001, "alice", "Alice")
    ctx = _make_context(user.id, tenant.id, 1001)

    discovery = ChatDiscoveryService(fake_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)

    # User explicitly selects first chat
    first_chat_id = chats[0].id
    repo.set_chat_selection(ctx, [first_chat_id], selected=True)

    # Re-run discovery
    re_discovered = discovery.discover_and_upsert_chats(ctx)
    selected = [c for c in re_discovered if c.id == first_chat_id]
    assert len(selected) == 1
    assert selected[0].selected_for_sync is True, "Re-discovery must preserve prior user selection"


# --------------------------------------------------------------------------- #
# 4. Sync Engine Execution, Checkpoints, and Resumability Tests
# --------------------------------------------------------------------------- #

def test_sync_skips_unselected_chats(repo, fake_source):
    user, tenant = repo.get_or_create_user_and_tenant(1001, "alice", "Alice")
    ctx = _make_context(user.id, tenant.id, 1001)

    discovery = ChatDiscoveryService(fake_source, repo)
    discovery.discover_and_upsert_chats(ctx)

    # Zero chats selected
    sync_engine = SyncEngine(fake_source, repo)
    job = sync_engine.start_sync_job(ctx)
    finished_job = sync_engine.run_sync_job(ctx, job.id)

    assert finished_job.status == SyncJobStatus.COMPLETED
    assert repo.count_messages(ctx) == 0


def test_sync_indexes_only_selected_chats(repo, fake_source):
    user, tenant = repo.get_or_create_user_and_tenant(1001, "alice", "Alice")
    ctx = _make_context(user.id, tenant.id, 1001)

    discovery = ChatDiscoveryService(fake_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)

    # Select only the first chat (-1001111111111 has 30 synthetic messages)
    target_chat = chats[0]
    repo.set_chat_selection(ctx, [target_chat.id], selected=True)

    sync_engine = SyncEngine(fake_source, repo)
    job = sync_engine.start_sync_job(ctx)
    finished = sync_engine.run_sync_job(ctx, job.id, batch_size=15)

    assert finished.status == SyncJobStatus.COMPLETED
    assert repo.count_messages(ctx) == 30
    assert repo.count_messages(ctx, chat_id=target_chat.id) == 30

    # Ensure other chats have 0 messages
    other_chats = [c for c in chats if c.id != target_chat.id]
    for oc in other_chats:
        assert repo.count_messages(ctx, chat_id=oc.id) == 0

    # Verify checkpoint JSON
    checkpoint = json.loads(finished.checkpoint_json)
    assert checkpoint["total_messages_synced"] == 30
    assert checkpoint["chats"][target_chat.id]["completed"] is True
    assert checkpoint["chats"][target_chat.id]["last_processed_message_id"] == 30


def test_resumable_sync_checkpoint(repo, fake_source):
    user, tenant = repo.get_or_create_user_and_tenant(1001, "alice", "Alice")
    ctx = _make_context(user.id, tenant.id, 1001)

    discovery = ChatDiscoveryService(fake_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)
    target = chats[0]
    repo.set_chat_selection(ctx, [target.id], selected=True)

    # Step 1: Simulate interrupted job with partial checkpoint (e.g. up to message 15)
    sync_engine = SyncEngine(fake_source, repo)
    partial_checkpoint = {
        "chats": {
            target.id: {
                "telegram_chat_id": target.telegram_chat_id,
                "last_processed_message_id": 15,
                "last_processed_message_date": None,
                "synced_count": 15,
                "completed": False,
            }
        },
        "total_messages_synced": 15,
        "force_full_sync": False,
    }
    job = repo.create_sync_job(ctx, checkpoint_json=json.dumps(partial_checkpoint))

    # Run sync to resume
    resumed = sync_engine.run_sync_job(ctx, job.id, batch_size=20)
    assert resumed.status == SyncJobStatus.COMPLETED

    # Chat had 30 total messages. Resumed from 15, so 15 additional messages should be fetched (total 15 in DB)
    msgs = repo.list_messages(ctx, chat_id=target.id, limit=50)
    assert len(msgs) == 15
    assert min(m.telegram_message_id for m in msgs) == 16
    assert max(m.telegram_message_id for m in msgs) == 30


# --------------------------------------------------------------------------- #
# 5. Cancellation and Rate Limit (FloodWait) Tests
# --------------------------------------------------------------------------- #

def test_sync_cancellation(repo, fake_source):
    user, tenant = repo.get_or_create_user_and_tenant(1001, "alice", "Alice")
    ctx = _make_context(user.id, tenant.id, 1001)

    discovery = ChatDiscoveryService(fake_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)
    repo.set_chat_selection(ctx, [chats[0].id], selected=True)

    sync_engine = SyncEngine(fake_source, repo)
    job = sync_engine.start_sync_job(ctx)

    # Cancel immediately
    cancelled = sync_engine.cancel_sync_job(ctx, job.id)
    assert cancelled.status == SyncJobStatus.CANCELLED

    # Running the cancelled job should abort immediately
    aborted = sync_engine.run_sync_job(ctx, job.id)
    assert aborted.status == SyncJobStatus.CANCELLED


def test_simulated_flood_wait_handling(repo):
    flood_source = FakeTelegramDataSource(simulate_flood_wait=True, flood_wait_seconds=45)
    user, tenant = repo.get_or_create_user_and_tenant(1001, "alice", "Alice")
    ctx = _make_context(user.id, tenant.id, 1001)

    # Pre-insert chat directly into repo
    chat = TelegramChat.create(
        tenant_id=ctx.tenant_id,
        telegram_chat_id=-1001111111111,
        title="Test Flood Chat",
        chat_type=ChatType.CHANNEL,
        selected_for_sync=True,
    )
    repo.upsert_chat(ctx, chat)

    sync_engine = SyncEngine(flood_source, repo)
    job = sync_engine.start_sync_job(ctx)
    result = sync_engine.run_sync_job(ctx, job.id)

    # Verify graceful transition to WAITING_RATE_LIMIT without blocking or raising unhandled exception
    assert result.status == SyncJobStatus.WAITING_RATE_LIMIT
    assert "FLOOD_WAIT_45S" in (result.error_code or "")
    chk = json.loads(result.checkpoint_json)
    assert chk.get("rate_limited") is True


# --------------------------------------------------------------------------- #
# 6. Multi-Tenant Cross-Boundary Isolation Tests
# --------------------------------------------------------------------------- #

def test_strict_cross_tenant_sync_isolation(repo, fake_source):
    user_a, tenant_a = repo.get_or_create_user_and_tenant(1001, "alice", "Alice")
    user_b, tenant_b = repo.get_or_create_user_and_tenant(2002, "bob", "Bob")

    ctx_a = _make_context(user_a.id, tenant_a.id, 1001)
    ctx_b = _make_context(user_b.id, tenant_b.id, 2002)

    discovery = ChatDiscoveryService(fake_source, repo)
    chats_a = discovery.discover_and_upsert_chats(ctx_a)
    chats_b = discovery.discover_and_upsert_chats(ctx_b)

    # Select all chats for both
    repo.set_chat_selection(ctx_a, [c.id for c in chats_a], selected=True)
    repo.set_chat_selection(ctx_b, [c.id for c in chats_b], selected=True)

    sync_engine = SyncEngine(fake_source, repo)

    # Run Alice's sync
    job_a = sync_engine.start_sync_job(ctx_a)
    sync_engine.run_sync_job(ctx_a, job_a.id)

    # Run Bob's sync
    job_b = sync_engine.start_sync_job(ctx_b)
    sync_engine.run_sync_job(ctx_b, job_b.id)

    # Assert Alice can only see her messages
    msgs_a = repo.list_messages(ctx_a, limit=200)
    assert len(msgs_a) > 0
    assert all(m.tenant_id == ctx_a.tenant_id for m in msgs_a)

    # Assert Bob can only see his messages
    msgs_b = repo.list_messages(ctx_b, limit=200)
    assert len(msgs_b) > 0
    assert all(m.tenant_id == ctx_b.tenant_id for m in msgs_b)

    # Cross-query attempt: Alice queries Bob's message
    bob_msg_id = msgs_b[0].id
    leaked = repo.get_message(ctx_a, bob_msg_id)
    assert leaked is None, "Tenant A must never be able to read Tenant B's message"

    # Purge Tenant A's data
    repo.delete_tenant_data(ctx_a)
    assert repo.count_messages(ctx_a) == 0
    # Bob's data remains untouched
    assert repo.count_messages(ctx_b) == len(msgs_b)


# --------------------------------------------------------------------------- #
# 7. FastAPI Route Handler Unit Tests
# --------------------------------------------------------------------------- #

def test_chats_api_routes(repo, fake_source):
    from backend.app.api.contracts import ChatSelectionRequest
    from backend.app.api.routes.chats import discover_chats, list_chats, update_chat_selection

    user, tenant = repo.get_or_create_user_and_tenant(1001, "alice", "Alice")
    ctx = _make_context(user.id, tenant.id, 1001)
    discovery = ChatDiscoveryService(fake_source, repo)

    # 1. Discover chats
    discovered = discover_chats(ctx, discovery)
    assert discovered.total_chats >= 3
    assert all(not c.selected_for_sync for c in discovered.chats)

    # 2. List chats
    listed = list_chats(ctx, repo)
    assert listed.total_chats == discovered.total_chats

    # 3. Update selection
    first_chat_id = listed.chats[0].chat_id
    resp = update_chat_selection(
        ChatSelectionRequest(chat_ids=[first_chat_id], selected=True),
        ctx,
        repo,
    )
    assert resp.updated_count == 1
    assert resp.status == "ok"

    # Verify updated state in listed
    relisted = list_chats(ctx, repo)
    updated_chat = [c for c in relisted.chats if c.chat_id == first_chat_id][0]
    assert updated_chat.selected_for_sync is True


def test_sync_api_routes(repo, fake_source):
    from backend.app.api.contracts import ChatSelectionRequest, SyncCancelRequest, SyncStartRequest
    from backend.app.api.routes.chats import discover_chats, update_chat_selection
    from backend.app.api.routes.sync import cancel_sync, get_sync_status, start_sync

    user, tenant = repo.get_or_create_user_and_tenant(1001, "alice", "Alice")
    ctx = _make_context(user.id, tenant.id, 1001)
    discovery = ChatDiscoveryService(fake_source, repo)
    sync_engine = SyncEngine(fake_source, repo)

    # Discover and select chat
    discovered = discover_chats(ctx, discovery)
    target_chat_id = discovered.chats[0].chat_id
    update_chat_selection(ChatSelectionRequest(chat_ids=[target_chat_id], selected=True), ctx, repo)

    # Check status before running
    initial_status = get_sync_status(ctx, sync_engine, repo)
    assert initial_status.is_syncing is False

    # Start sync (nonblocking: returns pending)
    start_resp = start_sync(SyncStartRequest(force_full_sync=False), ctx, sync_engine)
    assert start_resp.job.status == "pending"
    assert "accepted and scheduled" in start_resp.message

    # Run the pending job via runner to simulate worker execution
    sync_engine.run_sync_job(ctx, start_resp.job.job_id)

    # Verify post-sync status
    status_resp = get_sync_status(ctx, sync_engine, repo)
    assert len(status_resp.recent_jobs) >= 1
    assert status_resp.recent_jobs[0].job_id == start_resp.job.job_id

    # Test cancel sync on new job
    new_job = sync_engine.start_sync_job(ctx)
    cancel_resp = cancel_sync(SyncCancelRequest(job_id=new_job.id), ctx, sync_engine)
    assert cancel_resp.status == "cancelled"
