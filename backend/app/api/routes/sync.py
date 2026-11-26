"""
backend/app/api/routes/sync.py — Authenticated Telegram Message Synchronization Endpoints.

Exposes:
- POST /api/sync/start: Trigger synchronization for authorized chats.
- GET /api/sync/status: Check active progress and recent synchronization history.
- POST /api/sync/cancel: Cancel an ongoing synchronization job.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.contracts import (
    SyncCancelRequest,
    SyncCancelResponse,
    SyncJobDTO,
    SyncJobResponse,
    SyncStartRequest,
    SyncStatusResponse,
)
from backend.app.sync.dependencies import (
    get_chat_discovery_service,
    get_sync_engine,
    get_sync_worker_manager,
)
from backend.app.sync.service import ChatDiscoveryService, SyncEngine
from backend.app.sync.worker import SyncWorkerManager
from backend.app.tenants.context import TenantContext
from backend.app.tenants.dependencies import (
    get_current_tenant_context,
    get_tenant_repository,
)
from backend.app.tenants.models import SyncJob, SyncJobStatus
from backend.app.tenants.repository import (
    ActiveSyncJobConflictError,
    SQLiteTenantRepository,
)

router = APIRouter(tags=["sync"])


def _to_job_dto(j: SyncJob) -> SyncJobDTO:
    return SyncJobDTO(
        job_id=j.id,
        status=j.status.value,
        started_at=j.started_at,
        finished_at=j.finished_at,
        error_code=j.error_code,
        selected_chat_count=j.selected_chat_count,
        completed_chat_count=j.completed_chat_count,
        committed_message_count=j.committed_message_count,
        next_retry_at=j.next_retry_at,
        retry_count=j.retry_count,
        updated_at=j.updated_at,
    )


@router.post(
    "/api/sync/auto-start",
    response_model=SyncJobResponse,
    summary="Discover all chats, select them, and launch background synchronization",
    status_code=status.HTTP_202_ACCEPTED,
)
def auto_start_sync(
    context: Annotated[TenantContext, Depends(get_current_tenant_context)],
    discovery_service: Annotated[ChatDiscoveryService, Depends(get_chat_discovery_service)],
    tenant_repo: Annotated[SQLiteTenantRepository, Depends(get_tenant_repository)],
    sync_engine: Annotated[SyncEngine, Depends(get_sync_engine)],
    worker_manager: Annotated[SyncWorkerManager, Depends(get_sync_worker_manager)] = None,
) -> SyncJobResponse:
    """
    Automatic account-wide synchronization endpoint:
    1. Discovers all accessible Telegram dialogs (without artificial caps).
    2. Marks all discovered chats selected for synchronization.
    3. Starts or enqueues a background SyncJob if one is not already running.
    4. Wakes up the background sync worker.
    """
    # 1. Discover all accessible dialogs
    discovered_chats = discovery_service.discover_and_upsert_chats(context)
    if not discovered_chats:
        discovered_chats = tenant_repo.list_chats(context)

    # 2. Select all chats for synchronization
    all_chat_ids = [c.id for c in discovered_chats]
    if all_chat_ids:
        tenant_repo.set_chat_selection(context, chat_ids=all_chat_ids, selected=True)

    # 3. Check for existing active job or create new one
    active_job = sync_engine.get_active_job(context)
    if active_job:
        job = active_job
    else:
        try:
            job = sync_engine.start_sync_job(context, force_full_sync=False, chat_ids=all_chat_ids)
        except ActiveSyncJobConflictError as exc:
            job = sync_engine.get_active_job(context)
            if not job:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="A sync job is currently active.",
                ) from exc

    # 4. Wake background sync worker
    if worker_manager is not None:
        worker_manager.notify_work_available()

    return SyncJobResponse(
        job=_to_job_dto(job),
        message="Automatic account-wide sync scheduled.",
    )


@router.post(
    "/api/sync/start",
    response_model=SyncJobResponse,
    summary="Start synchronization for selected chats",
    status_code=status.HTTP_202_ACCEPTED,
)
@router.post(
    "/api/v1/sync/start",
    response_model=SyncJobResponse,
    summary="Start synchronization for selected chats (v1)",
    status_code=status.HTTP_202_ACCEPTED,
    include_in_schema=False,
)
def start_sync(
    request: SyncStartRequest,
    context: Annotated[TenantContext, Depends(get_current_tenant_context)],
    sync_engine: Annotated[SyncEngine, Depends(get_sync_engine)],
    worker_manager: Annotated[SyncWorkerManager, Depends(get_sync_worker_manager)] = None,
) -> SyncJobResponse:
    """
    Launch background synchronization for chats that have explicit user consent.
    Nonblocking: Enqueues job in PENDING state and notifies background worker, returning HTTP 202.
    If an active job already exists, rejects with HTTP 409 Conflict.
    """
    try:
        job = sync_engine.start_sync_job(context, force_full_sync=request.force_full_sync)
    except ActiveSyncJobConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"An active sync job is already in progress (job_id={exc.existing_job_id}).",
        ) from exc

    # Wake background worker if active
    if worker_manager is not None:
        worker_manager.notify_work_available()

    return SyncJobResponse(
        job=_to_job_dto(job),
        message="Sync job accepted and scheduled for background execution.",
    )


@router.get(
    "/api/sync/status",
    response_model=SyncStatusResponse,
    summary="Get synchronization status and history",
    status_code=status.HTTP_200_OK,
)
@router.get(
    "/api/v1/sync/status",
    response_model=SyncStatusResponse,
    summary="Get synchronization status and history (v1)",
    status_code=status.HTTP_200_OK,
    include_in_schema=False,
)
def get_sync_status(
    context: Annotated[TenantContext, Depends(get_current_tenant_context)],
    sync_engine: Annotated[SyncEngine, Depends(get_sync_engine)],
    tenant_repo: Annotated[SQLiteTenantRepository, Depends(get_tenant_repository)],
) -> SyncStatusResponse:
    """Retrieve the status of ongoing and recent synchronization jobs."""
    active_job = sync_engine.get_active_job(context)
    recent_jobs = tenant_repo.list_sync_jobs(context, limit=10)

    is_syncing = (
        active_job is not None
        and active_job.status in (
            SyncJobStatus.RUNNING,
            SyncJobStatus.PENDING,
            SyncJobStatus.WAITING_RATE_LIMIT,
            SyncJobStatus.WAITING_RETRY,
            SyncJobStatus.CANCELLING,
        )
    )

    return SyncStatusResponse(
        is_syncing=is_syncing,
        current_job=_to_job_dto(active_job) if active_job else None,
        recent_jobs=[_to_job_dto(j) for j in recent_jobs],
    )


@router.post(
    "/api/sync/cancel",
    response_model=SyncCancelResponse,
    summary="Cancel an active synchronization job",
    status_code=status.HTTP_200_OK,
)
@router.post(
    "/api/v1/sync/cancel",
    response_model=SyncCancelResponse,
    summary="Cancel an active synchronization job (v1)",
    status_code=status.HTTP_200_OK,
    include_in_schema=False,
)
def cancel_sync(
    request: SyncCancelRequest,
    context: Annotated[TenantContext, Depends(get_current_tenant_context)],
    sync_engine: Annotated[SyncEngine, Depends(get_sync_engine)],
    worker_manager: Annotated[SyncWorkerManager, Depends(get_sync_worker_manager)] = None,
) -> SyncCancelResponse:
    """Cancel a pending, running, or waiting synchronization job."""
    cancelled = sync_engine.cancel_sync_job(context, request.job_id)
    if not cancelled:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sync job {request.job_id} not found for this tenant.",
        )

    # Wake background worker if active
    if worker_manager is not None:
        worker_manager.notify_work_available()

    return SyncCancelResponse(
        job_id=request.job_id,
        status=cancelled.status.value,
    )
