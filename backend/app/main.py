"""
SeaSearch — FastAPI application entry point.

Application startup does NOT:
  - Load BGE-M3 or any other AI model.
  - Connect to ChromaDB.
  - Connect to Telegram.
  - Create or migrate the SQLite database.

These operations are performed by dedicated scripts and future service
components that are initialized on demand, not at web-server startup.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes.auth import router as auth_router
from backend.app.api.routes.channels import router as channels_router
from backend.app.api.routes.chats import router as chats_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.indexing import router as indexing_router
from backend.app.api.routes.me import router as me_router
from backend.app.api.routes.search import router as search_router
from backend.app.api.routes.sync import router as sync_router
from backend.app.api.routes.tenant_search import router as tenant_search_router
from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging, get_logger


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan context manager.

    startup:  Configure logging and initialize owned services (auth provider).
    shutdown: Cleanly shut down auth provider and background worker loops.
    """
    settings = get_settings()
    configure_logging(level=settings.log_level)
    log = get_logger(__name__)

    log.info("SeaSearch backend starting — env=%s debug=%s", settings.app_env, settings.debug)
    # Safe to log: no credentials, no internal paths beyond what is needed.

    # Lifespan provider initialization:
    # If app.state doesn't have an auth_provider, initialize one using build_auth_provider()
    if not hasattr(app.state, "auth_provider") or app.state.auth_provider is None:
        from backend.app.auth.dependencies import build_auth_provider
        app.state.auth_provider = build_auth_provider(settings)

    if settings.sync_worker_enabled:
        from backend.app.sync.dependencies import get_sync_worker_manager, get_telegram_data_source
        worker_mgr = get_sync_worker_manager(settings, get_telegram_data_source(settings))
        worker_mgr.start()
        app.state.sync_worker_manager = worker_mgr
        log.info("Started background SyncWorkerManager in lifespan.")

        # Start indexing worker manager when background workers are enabled
        from backend.app.indexing.dependencies import get_indexing_job_runner, get_indexing_worker_manager, get_embedding_provider, get_tenant_vector_store
        from backend.app.storage.database import get_connection
        from backend.app.tenants.repository import SQLiteTenantRepository

        repo_conn = get_connection(settings.sqlite_db_path, check_same_thread=False)
        indexing_repo = SQLiteTenantRepository(repo_conn)
        indexing_repo.reconcile_outbox_profiles(settings.embedding_provider)
        indexing_vec_store = get_tenant_vector_store(settings)
        indexing_embed_provider = get_embedding_provider(settings)

        # Trigger background warmup of BGE-M3 model so search and indexing are warm
        if hasattr(indexing_embed_provider, "ensure_ready_async"):
            indexing_embed_provider.ensure_ready_async()

        idx_runner = get_indexing_job_runner(indexing_repo, indexing_vec_store, indexing_embed_provider)
        idx_worker_mgr = get_indexing_worker_manager(idx_runner)
        idx_worker_mgr.start()
        app.state.indexing_worker_manager = idx_worker_mgr
        log.info("Started background IndexingWorkerManager in lifespan.")

    yield  # Application runs here.

    log.info("SeaSearch backend shutting down.")
    # Cleanly shut down background workers if active
    if hasattr(app.state, "indexing_worker_manager") and app.state.indexing_worker_manager:
        from backend.app.indexing.dependencies import reset_indexing_worker_manager
        reset_indexing_worker_manager()
        app.state.indexing_worker_manager = None

    from backend.app.sync.dependencies import reset_sync_worker_manager
    reset_sync_worker_manager()
    app.state.sync_worker_manager = None

    provider = getattr(app.state, "auth_provider", None)
    if provider is not None and hasattr(provider, "shutdown") and callable(provider.shutdown):
        try:
            provider.shutdown()
        except Exception as exc:
            log.warning("Exception during auth provider shutdown (ignored): %s", exc)
        app.state.auth_provider = None

    # Also shut down any dependency override provider if registered and distinct
    from backend.app.auth.dependencies import get_auth_provider
    if get_auth_provider in app.dependency_overrides:
        override = app.dependency_overrides[get_auth_provider]
        override_provider = override() if callable(override) else override
        if (
            override_provider is not None
            and override_provider is not provider
            and hasattr(override_provider, "shutdown")
            and callable(override_provider.shutdown)
        ):
            try:
                override_provider.shutdown()
            except Exception as exc:
                log.warning("Exception during override auth provider shutdown (ignored): %s", exc)

    from backend.app.auth.dependencies import reset_auth_provider
    reset_auth_provider()


def create_app() -> FastAPI:
    """
    Application factory.

    Returns a configured FastAPI instance. Separating construction from
    module-level instantiation makes the app importable in tests without
    triggering side effects.
    """
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        description=(
            "SeaSearch — AI-powered Telegram message search engine using "
            "hybrid retrieval and Retrieval-Augmented Generation."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------ #
    # CORS — restrictive for development; configure per-environment later.
    # ------------------------------------------------------------------ #
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],  # Vite dev server
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-CSRF-Token", "Authorization"],
    )

    # ------------------------------------------------------------------ #
    # Routes
    # ------------------------------------------------------------------ #
    application.include_router(health_router)
    application.include_router(search_router)
    application.include_router(channels_router)
    application.include_router(auth_router)
    application.include_router(me_router)
    application.include_router(chats_router)
    application.include_router(sync_router)
    application.include_router(tenant_search_router)
    application.include_router(indexing_router)

    @application.get("/", include_in_schema=False)
    async def root() -> dict:
        return {"application": settings.app_name, "status": "running"}

    return application


# Module-level instance used by Uvicorn:
#   python -m uvicorn backend.app.main:app --reload
app = create_app()
