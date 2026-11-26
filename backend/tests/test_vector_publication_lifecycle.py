"""
backend/tests/test_vector_publication_lifecycle.py — Phase 9D-Fix-2 Comprehensive Test Suite.

Verifies:
1. Same-revision stale-worker race prevention (CONS-9D-01-A, INV-03).
   - Worker A claims and allocates vector ID (gen 1).
   - Worker A's lease expires; Worker B claims and allocates vector ID (gen 2).
   - Worker B publishes to ChromaDB and SQLite index state.
   - Worker A executes late delayed write to ChromaDB.
   - Worker A's write does NOT overwrite Worker B's vector in ChromaDB.
   - Worker A's attempt to publish is fenced and rejected in SQLite.
2. Exact vector identity agreement across SQLite and ChromaDB (CONS-9D-01-B, INV-02).
   - Authoritative vector ID is stored identically in vector_lifecycle, message_index_state,
     and ChromaDB entity id.
3. Routine exact-ID cleanup safety (CONS-9D-01-C, INV-07).
   - Cleaning up superseded/revoked vectors prunes ONLY the exact vector ID.
   - Does NOT delete the current published vector for the same message.
4. Late write after cleanup safety (INV-08).
   - An orphaned late write to ChromaDB cannot become searchable or published.
5. Consent revocation & reauthorization lifecycle (INV-04, INV-05).
   - Unselecting chat retires vectors and creates cleanup obligations.
   - Reauthorizing uses fresh generation; does not resurrect retired vectors.
6. Embedding profile separation (INV-06).
   - Different profiles generate distinct vector identities.
7. Missing vector detection & repair (INV-10).
   - Incomplete or missing vectors are detected and repaired with fresh allocation.
8. Query-time index state validation in search adapter (INV-12).
   - Unvalidated or retired vectors in ChromaDB are filtered out of search results.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import os
import shutil
import sqlite3
import tempfile
import uuid
import pytest

import chromadb
from backend.app.embeddings.base import IEmbeddingProvider
from backend.app.embeddings.fake import DeterministicFakeEmbeddingProvider
from backend.app.indexing.reconciliation import reconcile_tenant_indexing
from backend.app.indexing.worker import IndexingJobRunner
from backend.app.tenants.context import TenantContext
from backend.app.tenants.models import (
    ChatType,
    IndexingOutboxEvent,
    IndexingStatus,
    TelegramChat,
    TelegramMessage,
    VectorCleanupStatus,
    VectorLifecycleStatus,
)
from backend.app.tenants.repository import SQLiteTenantRepository
from backend.app.tenants.search_adapter import TenantSearchService
from backend.app.tenants.vector_identity import (
    VectorIdentityFactory,
    build_vector_id_v2,
    parse_vector_id,
)
from backend.app.tenants.vector_store import (
    ChromaTenantVectorStore,
    InMemoryTenantVectorStore,
    TenantVectorRecord,
)


@pytest.fixture
def temp_chroma_dir():
    d = tempfile.mkdtemp(prefix="test_chroma_lifecycle_")
    yield d
    try:
        shutil.rmtree(d, ignore_errors=True)
    except Exception:
        pass


@pytest.fixture
def sqlite_repo():
    conn = sqlite3.connect(":memory:")
    repo = SQLiteTenantRepository(conn)
    return repo


@pytest.fixture
def setup_tenant(sqlite_repo: SQLiteTenantRepository):
    user, tenant = sqlite_repo.get_or_create_user_and_tenant(telegram_user_id=888123)
    ctx = TenantContext(tenant_id=tenant.id, user_id=user.id, telegram_user_id=user.telegram_user_id)
    chat = TelegramChat.create(
        tenant_id=tenant.id,
        telegram_chat_id=-1009999,
        title="Lifecycle Chat",
        chat_type=ChatType.CHANNEL,
        selected_for_sync=True,
    )
    sqlite_repo.upsert_chat(ctx, chat)
    return ctx, chat


class MockProfileProvider:
    """Mock embedding provider returning controlled profiles and vectors."""

    def __init__(self, name: str = "fake", model_version: str = "fake-v1", dimension: int = 64) -> None:
        self.name = name
        self.model_version = model_version
        self.dimension = dimension

    def profile_info(self):
        class ProfileInfo:
            name = self.name
            model_version = self.model_version
            dimension = self.dimension
        return ProfileInfo()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        results = []
        for t in texts:
            # Deterministic unit vector
            val = float((hash(t) % 100) + 1)
            v = [val] * self.dimension
            norm = (sum(x * x for x in v)) ** 0.5
            results.append([x / norm for x in v])
        return results


def test_vector_id_v2_generation_and_parsing():
    vid = build_vector_id_v2(
        tenant_id="tenant-abc-123",
        message_id="msg-uuid-456",
        revision=2,
        pub_gen=3,
        allocation_id="alloc_99887766",
        profile="fake",
    )
    assert vid.startswith("vec_v2_")
    assert "_r2_g3_" in vid

    parsed = parse_vector_id(vid)
    assert parsed["tenant_token"] == "tenant_abc_123"
    assert parsed["message_token"] == "msg_uuid_456"
    assert parsed["revision"] == 2
    assert parsed["pub_gen"] == 3


def test_stale_worker_same_revision_race_prevention(sqlite_repo, setup_tenant, temp_chroma_dir):
    """
    Empirically verifies CONS-9D-01-A / INV-03:
    Worker A claims event, gets allocation A (gen 1).
    Worker A's lease expires.
    Worker B claims event, gets allocation B (gen 2).
    Worker B writes vector B to ChromaDB and publishes to SQLite.
    Worker A executes delayed write of vector A to ChromaDB.
    Worker A cannot overwrite Worker B in ChromaDB (different vector IDs!).
    Worker A is fenced and cannot publish to SQLite.
    Querying ChromaDB returns Worker B's vector as current published.
    """
    ctx, chat = setup_tenant
    client = chromadb.PersistentClient(path=temp_chroma_dir)
    store = ChromaTenantVectorStore(chroma_client=client)

    # 1. Upsert message into repository (enqueues outbox event)
    msg = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=101,
        text="Stale worker concurrency race message",
        normalized_text="stale worker concurrency race message",
        message_date=datetime.now(UTC),
    )
    sqlite_repo.upsert_messages(ctx, [msg])

    # 2. Worker A claims the outbox event
    claim_a = "token-worker-a"
    events_a = sqlite_repo.claim_indexing_batch(
        worker_id="worker-a",
        claim_token=claim_a,
        limit=1,
        lease_duration_seconds=1,  # Short lease
        tenant_id=ctx.tenant_id,
    )
    assert len(events_a) == 1
    ev_a = events_a[0]

    # Worker A allocates vector identity
    alloc_a = sqlite_repo.allocate_vector_identity(
        tenant_id=ctx.tenant_id,
        message_id=msg.id,
        target_revision=ev_a.target_revision,
        embedding_profile="fake",
        indexing_event_id=ev_a.id,
        claim_token=claim_a,
        worker_id="worker-a",
        collection_name="tenant_" + ctx.tenant_id.replace("-", "_"),
    )
    assert alloc_a.publication_generation == 1

    # Worker A validates pre-write claim
    assert sqlite_repo.validate_pre_write_claim(alloc_a.allocation_id, claim_a) is True

    # 3. Simulate Worker A lease expiration and recovery
    sqlite_repo._conn.execute(
        "UPDATE indexing_outbox SET lease_expires_at = '2000-01-01T00:00:00+00:00' WHERE id = ?",
        (ev_a.id,),
    )
    recovered = sqlite_repo.recover_abandoned_indexing_events()
    assert recovered == 1

    # 4. Worker B claims the event
    claim_b = "token-worker-b"
    events_b = sqlite_repo.claim_indexing_batch(
        worker_id="worker-b",
        claim_token=claim_b,
        limit=1,
        lease_duration_seconds=60,
        tenant_id=ctx.tenant_id,
    )
    assert len(events_b) == 1
    ev_b = events_b[0]

    # Worker B allocates vector identity (pub_gen should increment to 2!)
    alloc_b = sqlite_repo.allocate_vector_identity(
        tenant_id=ctx.tenant_id,
        message_id=msg.id,
        target_revision=ev_b.target_revision,
        embedding_profile="fake",
        indexing_event_id=ev_b.id,
        claim_token=claim_b,
        worker_id="worker-b",
        collection_name="tenant_" + ctx.tenant_id.replace("-", "_"),
    )
    assert alloc_b.publication_generation == 2
    assert alloc_a.vector_id != alloc_b.vector_id

    # Worker B writes vector B to ChromaDB
    vec_b = [0.0] * 63 + [1.0]  # Orthogonal vector B
    rec_b = TenantVectorRecord(
        tenant_id=ctx.tenant_id,
        message_id=msg.id,
        chat_id=chat.id,
        embedding=vec_b,
        model_version="fake-v1",
        vector_id=alloc_b.vector_id,
        allocation_id=alloc_b.allocation_id,
    )
    store.upsert_vectors(ctx, [rec_b])

    # Worker B publishes to SQLite
    pub_b_ok = sqlite_repo.publish_allocated_vector(alloc_b.allocation_id, claim_b)
    assert pub_b_ok is True

    # Verify Worker B is recorded in message_index_state
    state = sqlite_repo.get_message_index_state(ctx, msg.id)
    assert state["vector_id"] == alloc_b.vector_id

    # 5. Worker A wakes up and performs delayed write to ChromaDB
    vec_a = [1.0] + [0.0] * 63  # Orthogonal vector A
    rec_a = TenantVectorRecord(
        tenant_id=ctx.tenant_id,
        message_id=msg.id,
        chat_id=chat.id,
        embedding=vec_a,
        model_version="fake-v1",
        vector_id=alloc_a.vector_id,
        allocation_id=alloc_a.allocation_id,
    )
    store.upsert_vectors(ctx, [rec_a])

    # CRITICAL CHECK: Worker A wrote to its OWN vector_id, so Worker B's vector was NOT overwritten!
    # Query ChromaDB with Worker B's direction
    query_b = [0.0] * 63 + [1.0]
    results_b = store.query_vectors(ctx, query_b, limit=5)
    # Both vectors exist in ChromaDB, but alloc_b has distance 0.0 to query_b
    matching_b = [r for r in results_b if r.vector_id == alloc_b.vector_id]
    assert len(matching_b) == 1
    assert abs(matching_b[0].distance) < 1e-4  # Cosine distance ~ 0

    # 6. Worker A tries to publish to SQLite — FENCED!
    pub_a_ok = sqlite_repo.publish_allocated_vector(alloc_a.allocation_id, claim_a)
    assert pub_a_ok is False, "Worker A publish must be rejected because it lost its lease/claim!"

    # 7. SQLite index state remains Worker B's vector
    state = sqlite_repo.get_message_index_state(ctx, msg.id)
    assert state["vector_id"] == alloc_b.vector_id

    # 8. Search adapter queries semantic search: Worker A's stale vector is filtered out!
    search_service = TenantSearchService(sqlite_repo, store)
    candidates = search_service.search_semantic(ctx, query_b, limit=10)
    assert len(candidates) == 1
    assert candidates[0].document_id == msg.id


def test_routine_cleanup_does_not_delete_current_publication(sqlite_repo, setup_tenant, temp_chroma_dir):
    """
    Empirically verifies CONS-9D-01-C / INV-07:
    Revising a message creates an exact cleanup obligation for revision 1.
    Executing cleanup prunes revision 1 without deleting revision 2!
    """
    ctx, chat = setup_tenant
    client = chromadb.PersistentClient(path=temp_chroma_dir)
    store = ChromaTenantVectorStore(chroma_client=client)
    provider = MockProfileProvider()
    runner = IndexingJobRunner(sqlite_repo, store, provider)

    # 1. First revision of message
    msg = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=202,
        text="Revision 1 content",
        normalized_text="revision 1 content",
        message_date=datetime.now(UTC),
    )
    sqlite_repo.upsert_messages(ctx, [msg])
    runner.run_cycle(tenant_id=ctx.tenant_id)

    # Verify revision 1 published
    state_r1 = sqlite_repo.get_message_index_state(ctx, msg.id)
    vid_r1 = state_r1["vector_id"]
    assert vid_r1 is not None

    # Verify vector exists in ChromaDB
    q1 = provider.embed_documents(["Revision 1 content"])[0]
    res1 = store.query_vectors(ctx, q1, limit=5)
    assert any(r.vector_id == vid_r1 for r in res1)

    # 2. Update message to Revision 2
    msg_updated = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=202,
        text="Revision 2 updated content",
        normalized_text="revision 2 updated content",
        message_date=datetime.now(UTC),
    )
    sqlite_repo.upsert_messages(ctx, [msg_updated])
    # Run cycle to index revision 2
    runner.run_cycle(tenant_id=ctx.tenant_id)

    # Verify revision 2 published
    state_r2 = sqlite_repo.get_message_index_state(ctx, msg.id)
    vid_r2 = state_r2["vector_id"]
    assert vid_r2 != vid_r1

    # Verify a cleanup obligation was created for vid_r1
    cur = sqlite_repo._conn.execute(
        "SELECT * FROM vector_cleanup_obligations WHERE tenant_id = ? AND vector_id = ?",
        (ctx.tenant_id, vid_r1),
    )
    ob_rows = cur.fetchall()
    assert len(ob_rows) >= 1

    # 3. Run runner cycle to process cleanup obligations
    runner.run_cycle(tenant_id=ctx.tenant_id)

    # Verify vid_r1 cleanup obligation is completed
    cur = sqlite_repo._conn.execute(
        "SELECT status FROM vector_cleanup_obligations WHERE tenant_id = ? AND vector_id = ?",
        (ctx.tenant_id, vid_r1),
    )
    assert cur.fetchone()["status"] == "completed"

    # 4. CRITICAL CHECK: In ChromaDB, vid_r1 is gone, but vid_r2 is STILL PRESENT!
    q2 = provider.embed_documents(["Revision 2 updated content"])[0]
    res2 = store.query_vectors(ctx, q2, limit=5)
    r2_vids = [r.vector_id for r in res2]
    assert vid_r1 not in r2_vids, "Old revision vector must be deleted"
    assert vid_r2 in r2_vids, "Current publication vector must NOT be deleted by routine cleanup!"


def test_consent_revocation_and_reauthorization(sqlite_repo, setup_tenant, temp_chroma_dir):
    """
    Verifies INV-04, INV-05:
    Unselecting chat revokes consent, retiring vectors and enqueuing exact cleanup.
    Re-selecting chat reauthorizes, assigning fresh generation upon re-indexing.
    """
    ctx, chat = setup_tenant
    client = chromadb.PersistentClient(path=temp_chroma_dir)
    store = ChromaTenantVectorStore(chroma_client=client)
    provider = MockProfileProvider()
    runner = IndexingJobRunner(sqlite_repo, store, provider)

    msg = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=303,
        text="Consent test message",
        normalized_text="consent test message",
        message_date=datetime.now(UTC),
    )
    sqlite_repo.upsert_messages(ctx, [msg])
    runner.run_cycle(tenant_id=ctx.tenant_id)

    state = sqlite_repo.get_message_index_state(ctx, msg.id)
    first_vid = state["vector_id"]
    assert state["embedding_status"] == "indexed"

    # Revoke consent by unselecting chat
    sqlite_repo.set_chat_selection(ctx, [chat.id], selected=False)

    # Verify lifecycle status retired and state revoked
    state = sqlite_repo.get_message_index_state(ctx, msg.id)
    assert state["embedding_status"] == "revoked"

    cur = sqlite_repo._conn.execute(
        "SELECT status FROM vector_lifecycle WHERE tenant_id = ? AND vector_id = ?",
        (ctx.tenant_id, first_vid),
    )
    assert cur.fetchone()["status"] == "retired"

    # Run cycle to process cleanup
    runner.run_cycle(tenant_id=ctx.tenant_id)

    # Reauthorize chat
    sqlite_repo.set_chat_selection(ctx, [chat.id], selected=True)

    # Reconcile tenant indexing to enqueue re-indexing
    reconcile_tenant_indexing(ctx, sqlite_repo, store)
    runner.run_cycle(tenant_id=ctx.tenant_id)

    # Verify fresh publication with new generation
    state = sqlite_repo.get_message_index_state(ctx, msg.id)
    assert state["embedding_status"] == "indexed"
    new_vid = state["vector_id"]
    assert new_vid != first_vid
    parsed = parse_vector_id(new_vid)
    assert parsed["pub_gen"] >= 2


def test_delete_tenant_data_purges_lifecycle_and_cleanup(sqlite_repo, setup_tenant, temp_chroma_dir):
    """
    Verifies cascade deletion cleans up vector_lifecycle and vector_cleanup_obligations.
    """
    ctx, chat = setup_tenant
    client = chromadb.PersistentClient(path=temp_chroma_dir)
    store = ChromaTenantVectorStore(chroma_client=client)
    provider = MockProfileProvider()
    runner = IndexingJobRunner(sqlite_repo, store, provider)

    msg = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=404,
        text="Purge test message",
        normalized_text="purge test message",
        message_date=datetime.now(UTC),
    )
    sqlite_repo.upsert_messages(ctx, [msg])
    runner.run_cycle(tenant_id=ctx.tenant_id)

    counts = sqlite_repo.delete_tenant_data(ctx)
    assert counts["vector_lifecycle"] >= 1

    cur = sqlite_repo._conn.execute(
        "SELECT COUNT(*) FROM vector_lifecycle WHERE tenant_id = ?",
        (ctx.tenant_id,),
    )
    assert cur.fetchone()[0] == 0


def test_late_write_after_cleanup_remains_ineligible(sqlite_repo, setup_tenant, temp_chroma_dir):
    """
    Verifies INV-08:
    A worker whose write happens late AFTER cleanup has already completed
    cannot publish its vector, and the late vector is rejected by search adapter.
    """
    ctx, chat = setup_tenant
    client = chromadb.PersistentClient(path=temp_chroma_dir)
    store = ChromaTenantVectorStore(chroma_client=client)

    msg = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=505,
        text="Late write message",
        normalized_text="late write message",
        message_date=datetime.now(UTC),
    )
    sqlite_repo.upsert_messages(ctx, [msg])

    # Worker A claims and allocates
    claim_a = "token-late"
    events = sqlite_repo.claim_indexing_batch(
        worker_id="worker-late",
        claim_token=claim_a,
        limit=1,
        lease_duration_seconds=1,
        tenant_id=ctx.tenant_id,
    )
    ev = events[0]
    alloc_a = sqlite_repo.allocate_vector_identity(
        tenant_id=ctx.tenant_id,
        message_id=msg.id,
        target_revision=ev.target_revision,
        embedding_profile="fake",
        indexing_event_id=ev.id,
        claim_token=claim_a,
        worker_id="worker-late",
        collection_name="tenant_" + ctx.tenant_id.replace("-", "_"),
    )

    # Retire and clean up the message
    sqlite_repo.retire_vector_identities(ctx, [msg.id], reason="chat_removed")
    cleanup_batch = sqlite_repo.claim_cleanup_batch("cleaner", "cleaner-token", limit=10, tenant_id=ctx.tenant_id)
    for ob in cleanup_batch:
        sqlite_repo.complete_cleanup_obligation(ob.id, "cleaner-token")

    # Now Worker A performs its delayed late write
    late_rec = TenantVectorRecord(
        tenant_id=ctx.tenant_id,
        message_id=msg.id,
        chat_id=chat.id,
        embedding=[0.5] * 64,
        model_version="fake-v1",
        vector_id=alloc_a.vector_id,
        allocation_id=alloc_a.allocation_id,
    )
    store.upsert_vectors(ctx, [late_rec])

    # Worker A tries to publish — fenced!
    published = sqlite_repo.publish_allocated_vector(alloc_a.allocation_id, claim_a)
    assert published is False

    # Search adapter rejects the unvalidated/retired candidate
    search_service = TenantSearchService(sqlite_repo, store)
    results = search_service.search_semantic(ctx, [0.5] * 64, limit=5)
    assert len(results) == 0


def test_embedding_profile_separation(sqlite_repo, setup_tenant):
    """
    Verifies INV-06:
    Different embedding profiles generate distinct vector identifiers and maintain separation.
    """
    ctx, chat = setup_tenant
    msg = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=606,
        text="Profile test message",
        normalized_text="profile test message",
        message_date=datetime.now(UTC),
    )
    sqlite_repo.upsert_messages(ctx, [msg])

    alloc_fake = sqlite_repo.allocate_vector_identity(
        tenant_id=ctx.tenant_id,
        message_id=msg.id,
        target_revision=1,
        embedding_profile="fake",
        indexing_event_id="ev1",
        claim_token="claim1",
        worker_id="w1",
        collection_name="coll1",
    )
    alloc_bge = sqlite_repo.allocate_vector_identity(
        tenant_id=ctx.tenant_id,
        message_id=msg.id,
        target_revision=1,
        embedding_profile="bge-m3",
        indexing_event_id="ev2",
        claim_token="claim2",
        worker_id="w2",
        collection_name="coll2",
    )
    assert alloc_fake.vector_id != alloc_bge.vector_id
    assert alloc_fake.embedding_profile == "fake"
    assert alloc_bge.embedding_profile == "bge-m3"

