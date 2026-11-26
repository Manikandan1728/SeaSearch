"""
SeaSearch — Health check routes.

Provides lightweight liveness and readiness endpoints that do not
trigger model loading, database connections, or Telegram authentication.
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/api/v1", tags=["health"])


class HealthResponse(BaseModel):
    status: str
    service: str
    telegram_live: bool = False
    auth_provider: str = "mock"


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns the current health status and runtime connectivity of the SeaSearch backend.",
)
async def health_check() -> HealthResponse:
    from backend.app.core.config import get_settings
    settings = get_settings()
    is_live = bool(settings.telegram_live_auth_enabled and settings.telegram_auth_provider == "telethon")
    return HealthResponse(
        status="healthy",
        service="seasearch-backend",
        telegram_live=is_live,
        auth_provider=settings.telegram_auth_provider,
    )
