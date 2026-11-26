"""
backend/app/tenants/models.py — Domain Models for Multi-User Identity and Tenant Isolation.

Defines internal domain entities for users, tenants, chat selections, messages,
synchronization jobs, and index metadata tracking in a multi-tenant architecture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
import uuid


class UserStatus(StrEnum):
    ACTIVE = "active"
    SUSPENDED = "suspended"
    DELETED = "deleted"


class TenantStatus(StrEnum):
    ACTIVE = "active"
    LOCKED = "locked"
    DELETED = "deleted"


class ChatType(StrEnum):
    CHANNEL = "channel"
    SUPERGROUP = "supergroup"
    GROUP = "group"
    PRIVATE = "private"


class ChatSyncStatus(StrEnum):
    PENDING = "pending"
    SYNCING = "syncing"
    SYNCED = "synced"
    FAILED = "failed"
    DISABLED = "disabled"


class SyncJobStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_RATE_LIMIT = "waiting_rate_limit"
    WAITING_RETRY = "waiting_retry"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    PARTIALLY_COMPLETED = "partially_completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class IndexStatus(StrEnum):
    PENDING = "pending"
    INDEXED = "indexed"
    FAILED = "failed"


@dataclass(frozen=True)
class User:
    """Internal SeaSearch user entity."""

    id: str
    telegram_user_id: int
    username: str | None
    display_name: str | None
    status: UserStatus
    created_at: datetime
    updated_at: datetime

    @classmethod
    def create(
        cls,
        telegram_user_id: int,
        username: str | None = None,
        display_name: str | None = None,
        status: UserStatus = UserStatus.ACTIVE,
    ) -> User:
        now = datetime.now(UTC)
        return cls(
            id=str(uuid.uuid4()),
            telegram_user_id=telegram_user_id,
            username=username,
            display_name=display_name,
            status=status,
            created_at=now,
            updated_at=now,
        )


@dataclass(frozen=True)
class Tenant:
    """Personal tenant entity owned by a single user."""

    id: str
    owner_user_id: str
    status: TenantStatus
    created_at: datetime

    @classmethod
    def create(
        cls,
        owner_user_id: str,
        status: TenantStatus = TenantStatus.ACTIVE,
    ) -> Tenant:
        return cls(
            id=str(uuid.uuid4()),
            owner_user_id=owner_user_id,
            status=status,
            created_at=datetime.now(UTC),
        )


@dataclass
class TelegramChat:
    """Tenant-scoped Telegram chat record with versioned user consent."""

    id: str
    tenant_id: str
    telegram_chat_id: int
    title: str
    chat_type: ChatType
    selected_for_sync: bool
    last_synced_at: datetime | None
    status: ChatSyncStatus
    created_at: datetime
    updated_at: datetime
    consent_version: int = 1
    consent_granted_at: datetime | None = None
    consent_revoked_at: datetime | None = None

    @classmethod
    def create(
        cls,
        tenant_id: str,
        telegram_chat_id: int,
        title: str,
        chat_type: ChatType = ChatType.CHANNEL,
        selected_for_sync: bool = False,
        consent_version: int = 1,
    ) -> TelegramChat:
        now = datetime.now(UTC)
        granted_at = now if selected_for_sync else None
        return cls(
            id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            telegram_chat_id=telegram_chat_id,
            title=title,
            chat_type=chat_type,
            selected_for_sync=selected_for_sync,
            last_synced_at=None,
            status=ChatSyncStatus.PENDING,
            created_at=now,
            updated_at=now,
            consent_version=consent_version,
            consent_granted_at=granted_at,
            consent_revoked_at=None,
        )


@dataclass
class TelegramMessage:
    """Tenant-scoped Telegram message record."""

    id: str
    tenant_id: str
    chat_id: str
    telegram_message_id: int
    text: str
    normalized_text: str
    message_date: datetime
    sender_id: int | None
    original_link: str | None
    content_hash: str
    created_at: datetime
    updated_at: datetime
    message_revision: int = 1

    @classmethod
    def create(
        cls,
        tenant_id: str,
        chat_id: str,
        telegram_message_id: int,
        text: str,
        normalized_text: str,
        message_date: datetime,
        sender_id: int | None = None,
        original_link: str | None = None,
        content_hash: str = "",
        message_revision: int = 1,
    ) -> TelegramMessage:
        now = datetime.now(UTC)
        return cls(
            id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            chat_id=chat_id,
            telegram_message_id=telegram_message_id,
            text=text,
            normalized_text=normalized_text,
            message_date=message_date,
            sender_id=sender_id,
            original_link=original_link,
            content_hash=content_hash,
            created_at=now,
            updated_at=now,
            message_revision=message_revision,
        )


@dataclass
class SyncJob:
    """Tenant-scoped background synchronization job record with concurrency and retry metadata."""

    id: str
    tenant_id: str
    status: SyncJobStatus
    started_at: datetime
    finished_at: datetime | None
    checkpoint_json: str | None
    error_code: str | None
    created_at: datetime
    next_retry_at: datetime | None = None
    retry_count: int = 0
    worker_id: str | None = None
    claim_token: str | None = None
    claimed_at: datetime | None = None
    selected_chat_count: int = 0
    completed_chat_count: int = 0
    committed_message_count: int = 0
    updated_at: datetime | None = None
    # Hardening fields (NEW-REL-9C-01, NEW-ARCH-9C-02)
    flood_retry_count: int = 0
    transient_retry_count: int = 0
    first_failure_at: datetime | None = None
    retry_window_expires_at: datetime | None = None
    max_retries: int = 5
    lease_expires_at: datetime | None = None
    last_heartbeat_at: datetime | None = None
    recovery_count: int = 0

    @classmethod
    def create(
        cls,
        tenant_id: str,
        checkpoint_json: str | None = None,
        selected_chat_count: int = 0,
        max_retries: int = 5,
    ) -> SyncJob:
        now = datetime.now(UTC)
        return cls(
            id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            status=SyncJobStatus.PENDING,
            started_at=now,
            finished_at=None,
            checkpoint_json=checkpoint_json,
            error_code=None,
            created_at=now,
            next_retry_at=None,
            retry_count=0,
            worker_id=None,
            claim_token=None,
            claimed_at=None,
            selected_chat_count=selected_chat_count,
            completed_chat_count=0,
            committed_message_count=0,
            updated_at=now,
            flood_retry_count=0,
            transient_retry_count=0,
            first_failure_at=None,
            retry_window_expires_at=None,
            max_retries=max_retries,
            lease_expires_at=None,
            last_heartbeat_at=None,
            recovery_count=0,
        )


@dataclass
class SyncJobChat:
    """Represents a chat authorized for synchronization within a specific job."""

    job_id: str
    tenant_id: str
    chat_id: str
    authorized_consent_version: int
    status: str  # pending, syncing, synced, revoked, failed
    last_processed_message_id: int
    last_processed_message_date: datetime | None
    synced_count: int
    created_at: datetime
    updated_at: datetime


@dataclass
class MessageIndexState:
    """Tracks indexing and vector status for a tenant's message."""

    id: str
    tenant_id: str
    message_id: str
    embedding_model_version: str
    vector_id: str | None
    keyword_index_status: IndexStatus
    embedding_status: IndexStatus
    updated_at: datetime

    @classmethod
    def create(
        cls,
        tenant_id: str,
        message_id: str,
        embedding_model_version: str = "BAAI/bge-m3",
        vector_id: str | None = None,
        keyword_index_status: IndexStatus = IndexStatus.PENDING,
        embedding_status: IndexStatus = IndexStatus.PENDING,
    ) -> MessageIndexState:
        return cls(
            id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            message_id=message_id,
            embedding_model_version=embedding_model_version,
            vector_id=vector_id,
            keyword_index_status=keyword_index_status,
            embedding_status=embedding_status,
            updated_at=datetime.now(UTC),
        )


class IndexingOutboxStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SUPERSEDED = "superseded"


class IndexingOperationType(StrEnum):
    UPSERT_VECTOR = "upsert_vector"
    DELETE_VECTOR = "delete_vector"


@dataclass
class IndexingOutboxEvent:
    """Transactional outbox event for asynchronous vector embedding and indexing."""

    id: str
    tenant_id: str
    message_id: str
    chat_id: str
    target_revision: int
    embedding_profile: str
    operation_type: str  # upsert_vector, delete_vector
    status: str  # pending, running, completed, failed, superseded
    attempt_count: int
    created_at: datetime
    updated_at: datetime
    next_retry_at: datetime | None = None
    worker_id: str | None = None
    claim_token: str | None = None
    lease_expires_at: datetime | None = None

    @classmethod
    def create(
        cls,
        tenant_id: str,
        message_id: str,
        chat_id: str,
        target_revision: int = 1,
        embedding_profile: str = "fake",
        operation_type: str = IndexingOperationType.UPSERT_VECTOR.value,
    ) -> IndexingOutboxEvent:
        now = datetime.now(UTC)
        return cls(
            id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            message_id=message_id,
            chat_id=chat_id,
            target_revision=target_revision,
            embedding_profile=embedding_profile,
            operation_type=operation_type,
            status=IndexingOutboxStatus.PENDING.value,
            attempt_count=0,
            created_at=now,
            updated_at=now,
            next_retry_at=None,
            worker_id=None,
            claim_token=None,
            lease_expires_at=None,
        )


@dataclass(frozen=True)
class IndexingStatus:
    """Aggregate indexing metrics for an authenticated tenant."""

    total_messages: int
    keyword_indexed: int
    semantic_indexed: int
    pending_outbox: int
    failed_outbox: int
    is_indexing: bool


class VectorLifecycleStatus(StrEnum):
    ALLOCATED = "allocated"
    WRITING = "writing"
    WRITTEN = "written"
    PUBLISHED = "published"
    RETIRED = "retired"


class VectorCleanupStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_RETRY = "waiting_retry"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class VectorLifecycleRecord:
    """Authoritative vector identity allocation and publication lifecycle."""

    allocation_id: str
    vector_id: str
    tenant_id: str
    message_id: str
    target_revision: int
    embedding_profile: str
    consent_generation: int
    publication_generation: int
    indexing_event_id: str | None
    claim_token: str | None
    worker_id: str | None
    status: str
    created_at: datetime
    collection_name: str
    external_written_at: datetime | None = None
    published_at: datetime | None = None
    retired_at: datetime | None = None
    retirement_reason: str | None = None


@dataclass
class VectorCleanupObligation:
    """Durable cleanup obligation for a retired external vector identity."""

    id: str
    vector_id: str
    tenant_id: str
    collection_name: str
    status: str
    attempt_count: int
    recovery_count: int
    max_attempts: int
    created_at: datetime
    updated_at: datetime
    next_retry_at: datetime | None = None
    retry_window_expires_at: datetime | None = None
    claim_token: str | None = None
    worker_id: str | None = None
    lease_expires_at: datetime | None = None
    last_error: str | None = None
    completed_at: datetime | None = None


