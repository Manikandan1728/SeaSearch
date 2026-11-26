"""
backend/app/tenants/context.py — Server-Side Tenant Context Resolution.

Enforces server-side tenant authorization. Ensures every tenant-owned operation
is bound to a verified TenantContext derived strictly from authenticated session state.
Never permits clients to supply or forge tenant ownership identifiers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.app.auth.session import WebSession


class TenantContextError(Exception):
    """Base exception for tenant context failures."""


class TenantUnauthenticatedError(TenantContextError):
    """Raised when tenant context cannot be resolved from an unauthenticated request."""


class TenantMismatchError(TenantContextError):
    """Raised when an operation attempts to access resources outside its tenant boundary."""


@dataclass(frozen=True)
class TenantContext:
    """
    Immutable security context representing the authenticated tenant.
    Must be passed to all repository, indexing, search, and deletion operations.
    """

    tenant_id: str
    user_id: str
    telegram_user_id: int
    is_authenticated: bool = True
    session_id: str | None = None

    def assert_ownership(self, target_tenant_id: str) -> None:
        """
        Validate that the target tenant ID matches the authenticated context.
        Fails closed with TenantMismatchError on any divergence.
        """
        if self.tenant_id != target_tenant_id:
            raise TenantMismatchError(
                f"Tenant isolation breach prevented: Authenticated tenant '{self.tenant_id}' "
                f"cannot access or modify resources owned by tenant '{target_tenant_id}'."
            )

    @classmethod
    def from_session(
        cls,
        session: WebSession,
        tenant_id: str,
    ) -> TenantContext:
        """
        Construct a verified TenantContext from an active WebSession and resolved tenant ID.
        Fails closed if the session is revoked or unauthenticated.
        """
        if session.is_revoked:
            raise TenantUnauthenticatedError("Cannot resolve tenant context from a revoked session.")

        if not session.user_id or not session.telegram_user_id:
            raise TenantUnauthenticatedError(
                "Cannot resolve tenant context: session lacks valid user or Telegram identity."
            )

        if not tenant_id or not tenant_id.strip():
            raise TenantContextError("Resolved tenant_id cannot be empty.")

        return cls(
            tenant_id=tenant_id.strip(),
            user_id=session.user_id,
            telegram_user_id=session.telegram_user_id,
            is_authenticated=True,
            session_id=session.session_id,
        )
