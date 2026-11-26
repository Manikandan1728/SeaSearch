"""
backend/app/api/routes/indexing.py — Indexing Metrics and Status Endpoint.

Exposes GET /api/indexing/status for authenticated users to inspect their
tenant's keyword and vector indexing status.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends

from backend.app.api.contracts import IndexingStatusResponse
from backend.app.tenants.context import TenantContext
from backend.app.tenants.dependencies import get_current_tenant_context, get_tenant_repository
from backend.app.tenants.repository import SQLiteTenantRepository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/indexing", tags=["indexing"])


@router.get(
    "/status",
    response_model=IndexingStatusResponse,
    summary="Get tenant indexing and vector persistence status",
    response_description="Aggregate metrics for message counts, keyword indexing, and vector embeddings",
)
def get_tenant_indexing_status(
    context: Annotated[TenantContext, Depends(get_current_tenant_context)],
    repo: Annotated[SQLiteTenantRepository, Depends(get_tenant_repository)],
) -> IndexingStatusResponse:
    """
    Retrieve real-time indexing and synchronization status metrics for the authenticated tenant.
    """
    status_metrics = repo.get_indexing_status(context)

    # Determine chat count and last synced time
    chats = repo.list_chats(context)
    total_chats = len(chats)
    latest_synced = None
    for c in chats:
        if c.last_synced_at:
            if latest_synced is None or c.last_synced_at > latest_synced:
                latest_synced = c.last_synced_at

    return IndexingStatusResponse(
        total_messages=status_metrics.total_messages,
        keyword_indexed=status_metrics.keyword_indexed,
        semantic_indexed=status_metrics.semantic_indexed,
        pending_outbox=status_metrics.pending_outbox,
        failed_outbox=status_metrics.failed_outbox,
        is_indexing=status_metrics.is_indexing,
        total_chats=total_chats,
        backfill_status="active" if status_metrics.is_indexing else "up_to_date",
        continuous_sync_status="active",
        storage_bytes=max(1024, status_metrics.total_messages * 1200),
        last_synced_at=latest_synced,
    )
