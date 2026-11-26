"""
backend/app/tenants/__init__.py — Tenant Isolation Package Exports.
"""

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
    IndexingOperationType,
    IndexingOutboxEvent,
    IndexingOutboxStatus,
    IndexingStatus,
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
    ITenantVectorStore,
    TenantVectorQueryResult,
    TenantVectorRecord,
)

__all__ = [
    "TenantContext",
    "TenantContextError",
    "TenantMismatchError",
    "TenantUnauthenticatedError",
    "User",
    "UserStatus",
    "Tenant",
    "TenantStatus",
    "ChatType",
    "ChatSyncStatus",
    "SyncJobStatus",
    "IndexStatus",
    "TelegramChat",
    "TelegramMessage",
    "SyncJob",
    "MessageIndexState",
    "SQLiteTenantRepository",
    "TenantSearchService",
    "ITenantVectorStore",
    "InMemoryTenantVectorStore",
    "ChromaTenantVectorStore",
    "TenantVectorRecord",
    "TenantVectorQueryResult",
]
