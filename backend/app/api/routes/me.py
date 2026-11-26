"""
backend/app/api/routes/me.py — Authenticated User Profile & Identity Endpoint.

Exposes GET /api/me (and GET /api/v1/me) returning the verified identity and
personal tenant for the authenticated session. Never trusts client-supplied tenant
identifiers; strictly derives identity from server-side session state.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.contracts import (
    UserProfileResponse,
    UserProfileTenantDTO,
    UserProfileUserDTO,
)
from backend.app.auth.dependencies import get_current_session
from backend.app.auth.session import WebSession
from backend.app.tenants.context import TenantContext
from backend.app.tenants.dependencies import (
    get_current_tenant_context,
    get_tenant_repository,
)
from backend.app.tenants.repository import SQLiteTenantRepository

router = APIRouter(tags=["user"])


@router.get(
    "/api/me",
    response_model=UserProfileResponse,
    summary="Get authenticated user profile and tenant",
    status_code=status.HTTP_200_OK,
)
@router.get(
    "/api/v1/me",
    response_model=UserProfileResponse,
    summary="Get authenticated user profile and tenant (v1)",
    status_code=status.HTTP_200_OK,
    include_in_schema=False,
)
def get_current_user_profile(
    context: Annotated[TenantContext, Depends(get_current_tenant_context)],
    session: Annotated[WebSession, Depends(get_current_session)],
    tenant_repo: Annotated[SQLiteTenantRepository, Depends(get_tenant_repository)],
) -> UserProfileResponse:
    """
    Retrieve identity and personal tenant information for the active session.
    Fails closed with 401 if unauthenticated or revoked.
    """
    # Count authorized chats and messages for the authenticated tenant
    chats = tenant_repo.list_chats(context, selected_only=True)
    messages_count = tenant_repo.count_messages(context)

    username = session.user.username if session.user else None
    display_name = session.user.first_name if session.user else None

    user_dto = UserProfileUserDTO(
        id=context.user_id,
        telegram_user_id=context.telegram_user_id,
        username=username,
        display_name=display_name,
    )
    tenant_dto = UserProfileTenantDTO(
        id=context.tenant_id,
    )

    return UserProfileResponse(
        user_id=context.user_id,
        telegram_user_id=context.telegram_user_id,
        username=username,
        display_name=display_name,
        tenant_id=context.tenant_id,
        is_authenticated=True,
        total_indexed_chats=len(chats),
        total_indexed_messages=messages_count,
        user=user_dto,
        tenant=tenant_dto,
    )
