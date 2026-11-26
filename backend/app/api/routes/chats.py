"""
backend/app/api/routes/chats.py — Authenticated Telegram Chat Discovery and Consent Endpoints.

Exposes:
- GET /api/chats: List accessible chats and their sync authorization status.
- POST /api/chats/discover: Trigger discovery of Telegram chats for the authenticated user.
- POST /api/chats/selection: Update user consent (select/deselect chats for synchronization).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from backend.app.api.contracts import (
    ChatListResponse,
    ChatSelectionRequest,
    ChatSelectionResponse,
    TelegramChatDTO,
)
from backend.app.sync.dependencies import get_chat_discovery_service
from backend.app.sync.service import ChatDiscoveryService
from backend.app.tenants.context import TenantContext
from backend.app.tenants.dependencies import (
    get_current_tenant_context,
    get_tenant_repository,
)
from backend.app.tenants.models import TelegramChat
from backend.app.tenants.repository import SQLiteTenantRepository

router = APIRouter(tags=["chats"])


def _to_dto(c: TelegramChat) -> TelegramChatDTO:
    return TelegramChatDTO(
        chat_id=c.id,
        telegram_chat_id=c.telegram_chat_id,
        title=c.title,
        chat_type=c.chat_type.value,
        selected_for_sync=c.selected_for_sync,
        last_synced_at=c.last_synced_at,
        status=c.status.value,
    )


@router.get(
    "/api/chats",
    response_model=ChatListResponse,
    summary="List tenant's discovered Telegram chats",
    status_code=status.HTTP_200_OK,
)
@router.get(
    "/api/v1/chats",
    response_model=ChatListResponse,
    summary="List tenant's discovered Telegram chats (v1)",
    status_code=status.HTTP_200_OK,
    include_in_schema=False,
)
def list_chats(
    context: Annotated[TenantContext, Depends(get_current_tenant_context)],
    tenant_repo: Annotated[SQLiteTenantRepository, Depends(get_tenant_repository)],
) -> ChatListResponse:
    """Retrieve all chats discovered for the authenticated tenant."""
    chats = tenant_repo.list_chats(context)
    dtos = [_to_dto(c) for c in chats]
    return ChatListResponse(
        total_chats=len(dtos),
        chats=dtos,
    )


@router.post(
    "/api/chats/discover",
    response_model=ChatListResponse,
    summary="Discover accessible Telegram chats",
    status_code=status.HTTP_200_OK,
)
@router.post(
    "/api/v1/chats/discover",
    response_model=ChatListResponse,
    summary="Discover accessible Telegram chats (v1)",
    status_code=status.HTTP_200_OK,
    include_in_schema=False,
)
def discover_chats(
    context: Annotated[TenantContext, Depends(get_current_tenant_context)],
    discovery_service: Annotated[ChatDiscoveryService, Depends(get_chat_discovery_service)],
) -> ChatListResponse:
    """Trigger synthetic discovery of Telegram chats for the authenticated user."""
    discovered = discovery_service.discover_and_upsert_chats(context)
    dtos = [_to_dto(c) for c in discovered]
    return ChatListResponse(
        total_chats=len(dtos),
        chats=dtos,
    )


@router.post(
    "/api/chats/selection",
    response_model=ChatSelectionResponse,
    summary="Update chat selection for synchronization",
    status_code=status.HTTP_200_OK,
)
@router.post(
    "/api/v1/chats/selection",
    response_model=ChatSelectionResponse,
    summary="Update chat selection for synchronization (v1)",
    status_code=status.HTTP_200_OK,
    include_in_schema=False,
)
def update_chat_selection(
    request: ChatSelectionRequest,
    context: Annotated[TenantContext, Depends(get_current_tenant_context)],
    tenant_repo: Annotated[SQLiteTenantRepository, Depends(get_tenant_repository)],
) -> ChatSelectionResponse:
    """
    Save user consent: select or deselect specific chats for synchronization.
    Only chats owned by the tenant are modified.
    Enforces pilot boundary: at most 1 chat may be selected simultaneously during pilot phase.
    """
    from backend.app.core.config import get_settings
    settings = get_settings()

    if request.selected and not settings.sync_account_wide_enabled:
        # Check currently selected chats if pilot limit is still active
        current_chats = tenant_repo.list_chats(context)
        currently_selected = [c for c in current_chats if c.selected_for_sync and c.id not in request.chat_ids]
        if len(currently_selected) + len(request.chat_ids) > 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Pilot phase authorization allows at most 1 chat to be selected for synchronization.",
            )

    updated_count = tenant_repo.set_chat_selection(
        context,
        chat_ids=request.chat_ids,
        selected=request.selected,
    )
    return ChatSelectionResponse(
        updated_count=updated_count,
        status="ok",
    )
