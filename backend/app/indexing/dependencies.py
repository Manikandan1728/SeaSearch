"""
backend/app/indexing/dependencies.py — Dependency Providers for Indexing Services.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from backend.app.core.config import Settings, get_settings
from backend.app.embeddings.base import IEmbeddingProvider
from backend.app.embeddings.bge_m3 import BgeM3EmbeddingProvider
from backend.app.embeddings.fake import DeterministicFakeEmbeddingProvider
from backend.app.indexing.worker import IndexingJobRunner, IndexingWorkerManager
from backend.app.storage.database import get_connection
from backend.app.tenants.dependencies import get_tenant_repository
from backend.app.tenants.repository import SQLiteTenantRepository
from backend.app.tenants.vector_store import (
    ChromaTenantVectorStore,
    InMemoryTenantVectorStore,
    ITenantVectorStore,
)

_indexing_worker_manager: IndexingWorkerManager | None = None


def get_embedding_provider(
    settings: Annotated[Settings, Depends(get_settings)],
) -> IEmbeddingProvider:
    """Dependency provider returning active embedding provider."""
    if settings.embedding_provider == "bge-m3":
        return BgeM3EmbeddingProvider(settings)
    return DeterministicFakeEmbeddingProvider(dimension=1024)


@lru_cache(maxsize=1)
def get_shared_in_memory_vector_store() -> InMemoryTenantVectorStore:
    """Singleton in-memory vector store for testing environments."""
    return InMemoryTenantVectorStore()


def get_tenant_vector_store(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ITenantVectorStore:
    """Dependency provider for tenant vector store."""
    # When using fake embedding in development/test, prefer in-memory store for isolation & speed
    if settings.embedding_provider == "fake" and ":memory:" in settings.sqlite_db_path:
        return get_shared_in_memory_vector_store()
    try:
        import chromadb
        client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        return ChromaTenantVectorStore(client)
    except Exception:
        return get_shared_in_memory_vector_store()


def get_indexing_job_runner(
    repo: Annotated[SQLiteTenantRepository, Depends(get_tenant_repository)],
    vector_store: Annotated[ITenantVectorStore, Depends(get_tenant_vector_store)],
    embedding_provider: Annotated[IEmbeddingProvider, Depends(get_embedding_provider)],
) -> IndexingJobRunner:
    """Dependency provider for IndexingJobRunner."""
    return IndexingJobRunner(
        repository=repo,
        vector_store=vector_store,
        embedding_provider=embedding_provider,
    )


def get_indexing_worker_manager(
    runner: Annotated[IndexingJobRunner, Depends(get_indexing_job_runner)],
    settings: Annotated[Settings, Depends(get_settings)] | None = None,
) -> IndexingWorkerManager:
    """Dependency provider for the singleton IndexingWorkerManager."""
    global _indexing_worker_manager
    if _indexing_worker_manager is None:
        cfg = settings or get_settings()
        _indexing_worker_manager = IndexingWorkerManager(
            runner=runner,
            db_path=cfg.sqlite_db_path,
            min_free_ram_mb=cfg.min_free_ram_mb,
            min_free_disk_mb=cfg.min_free_disk_mb,
        )
    return _indexing_worker_manager


def reset_indexing_worker_manager() -> None:
    """Reset the singleton worker manager (used during teardown)."""
    global _indexing_worker_manager
    if _indexing_worker_manager is not None:
        try:
            _indexing_worker_manager.stop()
        except Exception:
            pass
        _indexing_worker_manager = None
