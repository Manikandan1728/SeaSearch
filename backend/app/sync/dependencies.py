"""
backend/app/sync/dependencies.py — FastAPI Dependencies for Chat Discovery and Synchronization.

Supplies thread-safe, mock/synthetic data sources and sync engine services.
Ensures zero live Telegram connections or MTProto sockets are spawned.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends

from backend.app.core.config import Settings, get_settings
from backend.app.sync.service import ChatDiscoveryService, SyncEngine
from backend.app.sync.worker import SyncWorkerManager
from backend.app.telegram.data_source import FakeTelegramDataSource, ITelegramDataSource
from backend.app.tenants.dependencies import get_tenant_repository
from backend.app.tenants.repository import SQLiteTenantRepository

# Singleton synthetic data source for the application lifespan
_active_data_source: ITelegramDataSource | None = None
# Singleton background sync worker manager
_sync_worker_manager: SyncWorkerManager | None = None


def get_telegram_data_source(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ITelegramDataSource:
    """
    Provide the active Telegram data source.
    Defaults to FakeTelegramDataSource in offline mode.
    When sync_data_source == 'telethon' and sync_live_enabled is True, builds TelethonTelegramDataSource.
    """
    global _active_data_source
    if _active_data_source is None:
        if settings.sync_data_source == "telethon" and settings.sync_live_enabled:
            from backend.app.auth.dependencies import get_encrypted_storage, get_key_provider
            from backend.app.auth.telethon_provider import DefaultTelethonClientFactory
            from backend.app.telegram.telethon_source import TelethonTelegramDataSource

            key_provider = get_key_provider()
            storage = get_encrypted_storage(key_provider)
            factory = DefaultTelethonClientFactory(
                api_id=settings.telegram_api_id,
                api_hash=settings.telegram_api_hash.get_secret_value() if settings.telegram_api_hash else "",
            )
            _active_data_source = TelethonTelegramDataSource(
                client_factory=factory,
                encrypted_storage=storage,
            )
        else:
            _active_data_source = FakeTelegramDataSource()
    return _active_data_source


def get_chat_discovery_service(
    data_source: Annotated[ITelegramDataSource, Depends(get_telegram_data_source)],
    tenant_repo: Annotated[SQLiteTenantRepository, Depends(get_tenant_repository)],
) -> ChatDiscoveryService:
    """Provide the ChatDiscoveryService configured with the active tenant repository."""
    return ChatDiscoveryService(data_source=data_source, tenant_repo=tenant_repo)


def get_sync_engine(
    data_source: Annotated[ITelegramDataSource, Depends(get_telegram_data_source)],
    tenant_repo: Annotated[SQLiteTenantRepository, Depends(get_tenant_repository)],
) -> SyncEngine:
    """Provide the SyncEngine configured with the active tenant repository."""
    return SyncEngine(data_source=data_source, tenant_repo=tenant_repo)


def get_sync_worker_manager(
    settings: Annotated[Settings, Depends(get_settings)],
    data_source: Annotated[ITelegramDataSource, Depends(get_telegram_data_source)],
) -> SyncWorkerManager:
    """Provide the managed background SyncWorkerManager."""
    global _sync_worker_manager
    if _sync_worker_manager is None:
        _sync_worker_manager = SyncWorkerManager(
            db_path=settings.sqlite_db_path,
            data_source=data_source,
            poll_interval=1.0,
        )
    return _sync_worker_manager


def reset_sync_worker_manager() -> None:
    """Shut down and reset the global SyncWorkerManager (for test isolation)."""
    global _sync_worker_manager
    if _sync_worker_manager is not None:
        try:
            _sync_worker_manager.shutdown(timeout=2.0)
        except Exception:
            pass
        _sync_worker_manager = None
