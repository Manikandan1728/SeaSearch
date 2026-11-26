"""
backend/app/tenants/dependencies.py — FastAPI Tenant Context Dependencies.

Enforces server-side tenant authorization. Derives the authenticated User, Tenant,
and TenantContext strictly from the validated WebSession. Rejects any attempt by
clients to forge or supply arbitrary tenant identifiers.
"""

from __future__ import annotations

import sqlite3
from typing import Annotated

from fastapi import Depends, HTTPException, status

from backend.app.auth.dependencies import get_current_session
from backend.app.auth.session import WebSession
from backend.app.core.config import Settings, get_settings
from backend.app.storage.database import get_connection
from backend.app.tenants.context import (
    TenantContext,
    TenantMismatchError,
    TenantUnauthenticatedError,
)
from backend.app.tenants.models import Tenant, User
from backend.app.tenants.repository import SQLiteTenantRepository


def get_tenant_repository(
    settings: Annotated[Settings, Depends(get_settings)],
) -> SQLiteTenantRepository:
    """Provide a SQLiteTenantRepository configured with active database settings."""
    conn = get_connection(settings.sqlite_db_path)
    return SQLiteTenantRepository(conn)


def get_current_tenant_context(
    session: Annotated[WebSession, Depends(get_current_session)],
    tenant_repo: Annotated[SQLiteTenantRepository, Depends(get_tenant_repository)],
) -> TenantContext:
    """
    Resolve the immutable TenantContext from the authenticated WebSession.

    Flow:
    1. Validate session has verified numeric telegram_user_id.
    2. Lookup or atomically register the internal User and personal Tenant in SQLite.
    3. Construct and return TenantContext bound to the session.
    Fails closed with 401 if unauthenticated, or 403 if ownership is violated.
    """
    if not session.telegram_user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session lacks verified Telegram identity.",
        )

    try:
        username = session.user.username if session.user else None
        display_name = session.user.first_name if session.user else None

        user, tenant = tenant_repo.get_or_create_user_and_tenant(
            telegram_user_id=session.telegram_user_id,
            username=username,
            display_name=display_name,
        )

        return TenantContext.from_session(session, tenant_id=tenant.id)

    except TenantUnauthenticatedError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc
    except TenantMismatchError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to resolve tenant context.",
        ) from exc
