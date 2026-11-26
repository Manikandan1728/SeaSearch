"""
backend/app/api/contracts.py — Typed Pydantic API Contracts for Multi-User Website.

Defines schemas for all future user-facing website endpoints:
- User profile & identity (/api/me)
- Chat discovery & selection (/api/chats, /api/chats/selection)
- Background synchronization (/api/sync/start, /api/sync/status, /api/sync/cancel)
- Tenant-scoped hybrid search (/api/search)
- User settings & account management (/api/settings, /api/account/disconnect)
- Privacy & data deletion (/api/account/indexed-data)
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------- #
# 1. User Profile & Identity (/api/me)
# ---------------------------------------------------------------------- #

class UserProfileUserDTO(BaseModel):
    """Nested user identity details."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(..., description="Internal SeaSearch user ID.")
    telegram_user_id: int = Field(..., description="Telegram numeric user ID.")
    username: str | None = Field(default=None, description="Telegram handle.")
    display_name: str | None = Field(default=None, description="User's display name.")


class UserProfileTenantDTO(BaseModel):
    """Nested tenant details."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(..., description="Internal personal tenant ID.")


class UserProfileResponse(BaseModel):
    """User profile response returning authenticated user info."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    user_id: str = Field(..., description="Internal SeaSearch user ID.")
    telegram_user_id: int = Field(..., description="Telegram numeric user ID.")
    username: str | None = Field(default=None, description="Telegram handle.")
    display_name: str | None = Field(default=None, description="User's display name.")
    tenant_id: str = Field(..., description="Active personal tenant ID.")
    is_authenticated: bool = Field(default=True, description="Authentication status.")
    total_indexed_chats: int = Field(default=0, ge=0, description="Count of chats selected for indexing.")
    total_indexed_messages: int = Field(default=0, ge=0, description="Total messages indexed in tenant.")
    user: UserProfileUserDTO | None = Field(default=None, description="Nested user entity.")
    tenant: UserProfileTenantDTO | None = Field(default=None, description="Nested tenant entity.")


# ---------------------------------------------------------------------- #
# 2. Telegram Chat Discovery & Selection (/api/chats)
# ---------------------------------------------------------------------- #

class TelegramChatDTO(BaseModel):
    """Public representation of an authorized Telegram chat."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chat_id: str = Field(..., description="Internal chat identifier.")
    telegram_chat_id: int = Field(..., description="Telegram numeric chat ID.")
    title: str = Field(..., description="Chat title.")
    chat_type: str = Field(..., description="Chat type: channel, supergroup, group, private.")
    selected_for_sync: bool = Field(..., description="Whether user authorized sync for this chat.")
    last_synced_at: datetime | None = Field(default=None, description="Last successful sync timestamp.")
    status: str = Field(..., description="Current chat sync state.")


class ChatListResponse(BaseModel):
    """Response containing discovered Telegram chats."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_chats: int = Field(..., ge=0, description="Total count of discovered chats.")
    chats: list[TelegramChatDTO] = Field(default_factory=list, description="List of chats.")


class ChatSelectionRequest(BaseModel):
    """Request to update chat selection for synchronization."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chat_ids: list[str] = Field(..., min_length=1, description="Chat IDs to update.")
    selected: bool = Field(..., description="Whether to include or exclude from synchronization.")


class ChatSelectionResponse(BaseModel):
    """Response confirming chat selection update."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    updated_count: int = Field(..., ge=0, description="Number of chats updated.")
    status: str = Field(default="ok", description="Confirmation status.")


# ---------------------------------------------------------------------- #
# 3. Background Synchronization (/api/sync/*)
# ---------------------------------------------------------------------- #

class SyncStartRequest(BaseModel):
    """Request to trigger synchronization for selected chats."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    force_full_sync: bool = Field(
        default=False,
        description="Whether to perform a full sync or incremental sync.",
    )


class SyncJobDTO(BaseModel):
    """Public representation of a background synchronization job."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str = Field(..., description="Unique sync job ID.")
    status: str = Field(..., description="Job status: pending, running, completed, failed, cancelled, waiting_rate_limit, waiting_retry, cancelling.")
    started_at: datetime = Field(..., description="Timestamp when job started.")
    finished_at: datetime | None = Field(default=None, description="Timestamp when job finished.")
    error_code: str | None = Field(default=None, description="Error code if job failed.")
    selected_chat_count: int = Field(default=0, description="Total chats selected and authorized for this job.")
    completed_chat_count: int = Field(default=0, description="Count of chats fully synchronized in this job.")
    committed_message_count: int = Field(default=0, description="Count of messages atomically committed in this job.")
    next_retry_at: datetime | None = Field(default=None, description="Scheduled timestamp for rate-limit retry resumption.")
    retry_count: int = Field(default=0, description="Number of retry attempts executed.")
    updated_at: datetime | None = Field(default=None, description="Timestamp when job progress was last updated.")


class SyncJobResponse(BaseModel):
    """Response returned upon creating or modifying a sync job."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job: SyncJobDTO = Field(..., description="Sync job details.")
    message: str = Field(default="Sync job scheduled successfully.", description="Status message.")


class SyncStatusResponse(BaseModel):
    """Status of ongoing and recent synchronization jobs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    is_syncing: bool = Field(..., description="Whether a job is actively running.")
    current_job: SyncJobDTO | None = Field(default=None, description="Active job if running.")
    recent_jobs: list[SyncJobDTO] = Field(default_factory=list, description="Recent sync history.")


class SyncCancelRequest(BaseModel):
    """Request to cancel an active synchronization job."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str = Field(..., description="Job ID to cancel.")


class SyncCancelResponse(BaseModel):
    """Response confirming sync cancellation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: str = Field(..., description="Job ID.")
    status: str = Field(default="cancelled", description="Cancellation status.")


# ---------------------------------------------------------------------- #
# 4. Search API (/api/search)
# ---------------------------------------------------------------------- #

class SearchQueryRequest(BaseModel):
    """Tenant-scoped search request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str = Field(..., min_length=1, max_length=500, description="Search query string.")
    chat_id: str | None = Field(default=None, description="Optional chat ID filter.")
    limit: int = Field(default=20, ge=1, le=100, description="Maximum results to return.")
    mode: str = Field(default="hybrid", description="Retrieval mode: hybrid, lexical, semantic.")
    collapse_duplicates: bool = Field(default=True, description="Group exact duplicate messages.")
    quality_adjustments: bool = Field(default=False, description="Apply quality score adjustments.")
    start_date: datetime | None = Field(default=None, description="Optional start date filter (inclusive).")
    end_date: datetime | None = Field(default=None, description="Optional end date filter (inclusive).")


class TenantSearchResultDTO(BaseModel):
    """Single ranked search result strictly validated to the authenticated tenant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message_id: str = Field(..., description="Internal message ID.")
    telegram_message_id: int = Field(..., description="Telegram message ID.")
    chat_id: str = Field(..., description="Internal chat ID.")
    chat_title: str = Field(..., description="Chat title.")
    message_preview: str = Field(..., description="Snippet of message content.")
    message_date: datetime = Field(..., description="Timestamp of the message.")
    original_telegram_link: str | None = Field(default=None, description="Direct Telegram link if valid.")
    retrieval_score: float = Field(..., description="Combined RRF or ranking score.")
    retrieval_source: str = Field(..., description="Retrieval source: hybrid, bm25, dense.")
    duplicate_count: int = Field(default=1, ge=1, description="Number of exact duplicate copies.")


class SearchQueryResponse(BaseModel):
    """Tenant search response containing ranked results."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str = Field(..., description="Echoed search query.")
    total_results: int = Field(..., ge=0, description="Total matching results.")
    results: list[TenantSearchResultDTO] = Field(default_factory=list, description="Ranked result list.")
    is_incomplete: bool = Field(default=False, description="Flag indicating retrieval truncated early due to ceiling limit.")


class IndexingStatusResponse(BaseModel):
    """Status of background indexing, synchronization, and persistent vector storage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_messages: int = Field(default=0, ge=0, description="Total messages synchronized for tenant.")
    keyword_indexed: int = Field(default=0, ge=0, description="Count of messages indexed in FTS5.")
    semantic_indexed: int = Field(default=0, ge=0, description="Count of messages indexed with vectors.")
    pending_outbox: int = Field(default=0, ge=0, description="Count of indexing outbox events pending or running.")
    failed_outbox: int = Field(default=0, ge=0, description="Count of indexing outbox events that failed.")
    is_indexing: bool = Field(default=False, description="Whether background indexing is actively running.")
    total_chats: int = Field(default=0, ge=0, description="Total discovered Telegram chats.")
    backfill_status: str = Field(default="completed", description="Status of historical message backfill.")
    continuous_sync_status: str = Field(default="active", description="Status of continuous live update listening.")
    storage_bytes: int = Field(default=0, ge=0, description="Approximate local database and vector storage size.")
    last_synced_at: datetime | None = Field(default=None, description="Timestamp of the most recent message synchronization.")


# ---------------------------------------------------------------------- #
# 5. User Settings & Account Disconnect (/api/settings, /api/account/disconnect)
# ---------------------------------------------------------------------- #

class UserSettingsResponse(BaseModel):
    """User preferences and application settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    user_id: str = Field(..., description="User ID.")
    telegram_user_id: int = Field(..., description="Telegram user ID.")
    sync_interval_hours: int = Field(default=24, ge=1, description="Interval for background sync.")
    rerank_enabled: bool = Field(default=False, description="Whether cross-encoder reranking is enabled.")
    retention_days: int | None = Field(default=None, description="Message retention period in days.")


class AccountDisconnectResponse(BaseModel):
    """Confirmation of disconnecting Telegram session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: str = Field(default="disconnected", description="Status code.")
    message: str = Field(
        default="Telegram session successfully disconnected. Stored session material deleted.",
        description="Confirmation message.",
    )


# ---------------------------------------------------------------------- #
# 6. Privacy & Data Deletion (/api/account/indexed-data)
# ---------------------------------------------------------------------- #

class DataDeletionRequest(BaseModel):
    """Request confirming deletion of all indexed data for the tenant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    confirm_deletion: bool = Field(
        ...,
        description="Must be explicitly set to True to confirm permanent deletion.",
    )


class DataDeletionResponse(BaseModel):
    """Response confirming complete purge of tenant data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str = Field(..., description="Tenant ID whose data was purged.")
    messages_deleted: int = Field(..., ge=0, description="Count of messages purged.")
    vectors_deleted: int = Field(..., ge=0, description="Count of vector embeddings purged.")
    chats_deleted: int = Field(..., ge=0, description="Count of chat records purged.")
    status: str = Field(default="purged", description="Purge confirmation status.")
