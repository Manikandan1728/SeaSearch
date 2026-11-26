"""
SeaSearch — FastAPI Channels Route Handler.

Exposes GET /api/v1/channels for discovering indexed Telegram channels.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from backend.app.core.config import Settings, get_settings
from backend.app.storage.database import get_connection
from backend.app.storage.repository import MessageRepository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["channels"])


class ChannelItem(BaseModel):
    channel_id: str = Field(..., description="Canonical channel identifier (e.g. 'chan_python_dev').")
    channel_title: str | None = Field(default=None, description="Display title of the channel.")
    channel_username: str | None = Field(default=None, description="Telegram username without '@' prefix.")
    message_count: int = Field(default=0, ge=0, description="Number of indexed messages in this channel.")


class ChannelListResponse(BaseModel):
    total_channels: int = Field(..., description="Total count of distinct channels.")
    channels: list[ChannelItem] = Field(default_factory=list, description="List of channel metadata records.")


@router.get(
    "/channels",
    response_model=ChannelListResponse,
    summary="List all indexed Telegram channels",
    response_description="Distinct channels with metadata and message counts",
)
def list_channels(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChannelListResponse:
    """
    Retrieve all indexed Telegram channels with display titles, usernames, and message counts.
    """
    try:
        conn = get_connection(settings.sqlite_db_path)
        repo = MessageRepository(conn)
        channel_data = repo.get_distinct_channels()
        conn.close()

        items = [ChannelItem(**ch) for ch in channel_data]
        return ChannelListResponse(
            total_channels=len(items),
            channels=items,
        )
    except Exception as exc:
        logger.exception("Failed to retrieve channel list: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while retrieving channel metadata.",
        ) from exc
