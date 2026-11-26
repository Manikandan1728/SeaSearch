"""
backend/app/tenants/vector_store.py — Tenant-Isolated Vector Storage Abstraction.

Guarantees strict isolation of semantic vector embeddings across tenants.
Every upsert, query, and deletion requires a verified TenantContext.
Provides both a production-oriented ChromaDB partition implementation and a
fast in-memory implementation for offline testing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import logging
import math
import re
from typing import Any, Protocol

from backend.app.tenants.context import TenantContext, TenantMismatchError
from backend.app.tenants.vector_identity import VectorIdentityFactory, build_vector_id

logger = logging.getLogger(__name__)


@dataclass
class TenantVectorRecord:
    """Vector record with mandatory tenant ownership metadata."""

    tenant_id: str
    message_id: str
    chat_id: str
    embedding: list[float]
    model_version: str = "BAAI/bge-m3"
    metadata: dict[str, Any] = field(default_factory=dict)
    revision: int = 1
    vector_id: str | None = None
    allocation_id: str | None = None


@dataclass
class TenantVectorQueryResult:
    """Tenant-scoped vector query result."""

    message_id: str
    chat_id: str
    similarity: float
    distance: float
    metadata: dict[str, Any] = field(default_factory=dict)
    vector_id: str | None = None


class ITenantVectorStore(Protocol):
    """Protocol defining the tenant-isolated vector storage interface."""

    def upsert_vectors(
        self,
        context: TenantContext,
        records: list[TenantVectorRecord],
    ) -> int:
        """Upsert vector embeddings strictly scoped to the authenticated tenant."""
        ...

    def query_vectors(
        self,
        context: TenantContext,
        query_embedding: list[float],
        limit: int = 10,
        chat_id: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list[TenantVectorQueryResult]:
        """Query nearest neighbor vectors strictly scoped to the authenticated tenant."""
        ...

    def delete_vectors(
        self,
        context: TenantContext,
        message_ids: list[str],
    ) -> int:
        """Delete specific vectors belonging to the authenticated tenant."""
        ...

    def delete_exact_vector_ids(
        self,
        context: TenantContext,
        vector_ids: list[str],
    ) -> int:
        """Delete exact vector IDs scoped to the authenticated tenant."""
        ...

    def delete_tenant_vectors(
        self,
        context: TenantContext,
    ) -> int:
        """Purge all vectors owned by the authenticated tenant."""
        ...


def _cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """Compute cosine similarity between two float vectors."""
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)


class InMemoryTenantVectorStore(ITenantVectorStore):
    """
    In-memory tenant-isolated vector store implementation for offline testing.
    Maintains strictly partitioned per-tenant storage dictionaries.
    """

    def __init__(self) -> None:
        # Structure: {tenant_id: {message_id: TenantVectorRecord}}
        self._partitions: dict[str, dict[str, TenantVectorRecord]] = {}

    def upsert_vectors(
        self,
        context: TenantContext,
        records: list[TenantVectorRecord],
    ) -> int:
        if not records:
            return 0
        partition = self._partitions.setdefault(context.tenant_id, {})
        count = 0
        for rec in records:
            context.assert_ownership(rec.tenant_id)
            existing = partition.get(rec.message_id)
            if existing and existing.revision > rec.revision:
                # Discard stale revision write
                continue
            partition[rec.message_id] = rec
            count += 1
        return count

    def query_vectors(
        self,
        context: TenantContext,
        query_embedding: list[float],
        limit: int = 10,
        chat_id: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list[TenantVectorQueryResult]:
        partition = self._partitions.get(context.tenant_id, {})
        if not partition:
            return []

        scored: list[tuple[float, TenantVectorRecord]] = []
        for rec in partition.values():
            if chat_id and rec.chat_id != chat_id:
                continue
            if start_date or end_date:
                m_date_str = rec.metadata.get("message_date")
                if m_date_str:
                    try:
                        m_dt = datetime.fromisoformat(m_date_str)
                        if start_date and m_dt < start_date:
                            continue
                        if end_date and m_dt > end_date:
                            continue
                    except Exception:
                        pass
            sim = _cosine_similarity(query_embedding, rec.embedding)
            scored.append((sim, rec))

        # Sort descending by cosine similarity
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:limit]

        return [
            TenantVectorQueryResult(
                message_id=rec.message_id,
                chat_id=rec.chat_id,
                similarity=sim,
                distance=max(0.0, 1.0 - sim),
                metadata=dict(rec.metadata),
                vector_id=rec.vector_id or build_vector_id(rec.tenant_id, rec.message_id, rec.revision),
            )
            for sim, rec in top
        ]

    def delete_vectors(
        self,
        context: TenantContext,
        message_ids: list[str],
    ) -> int:
        partition = self._partitions.get(context.tenant_id, {})
        if not partition:
            return 0
        deleted = 0
        for mid in message_ids:
            if mid in partition:
                del partition[mid]
                deleted += 1
            else:
                # Also support exact vector ID matching
                to_del = [
                    k for k, rec in partition.items()
                    if getattr(rec, "vector_id", None) == mid
                    or build_vector_id(rec.tenant_id, rec.message_id, rec.revision) == mid
                    or f"vec_{rec.tenant_id}_{rec.message_id}_r{rec.revision}" == mid
                ]
                for k in to_del:
                    del partition[k]
                    deleted += 1
        return deleted

    def delete_exact_vector_ids(
        self,
        context: TenantContext,
        vector_ids: list[str],
    ) -> int:
        partition = self._partitions.get(context.tenant_id, {})
        if not partition:
            return 0
        deleted = 0
        v_set = set(vector_ids)
        to_del = [
            k for k, rec in partition.items()
            if (getattr(rec, "vector_id", None) and rec.vector_id in v_set)
            or build_vector_id(rec.tenant_id, rec.message_id, rec.revision) in v_set
            or f"vec_{rec.tenant_id}_{rec.message_id}_r{rec.revision}" in v_set
            or k in v_set
        ]
        for k in to_del:
            del partition[k]
            deleted += 1
        return deleted

    def delete_tenant_vectors(
        self,
        context: TenantContext,
    ) -> int:
        partition = self._partitions.pop(context.tenant_id, None)
        return len(partition) if partition else 0


class ChromaTenantVectorStore(ITenantVectorStore):
    """
    ChromaDB-backed tenant vector store enforcing strict isolation.
    Uses partitioned collections per tenant or mandatory tenant metadata filters.
    """

    def __init__(self, chroma_client: Any) -> None:
        self._client = chroma_client
        self._deleted_tenants: set[str] = set()

    def _get_collection_name(self, tenant_id: str, profile: str = "fake") -> str:
        return VectorIdentityFactory.collection_name(tenant_id, profile=profile)

    def _get_tenant_collections(self, tenant_id: str) -> list[Any]:
        """
        Find all ChromaDB collections belonging to the specified tenant.
        Matches collections by tenant metadata or canonical prefix.
        """
        cols = []
        clean_tenant = re.sub(r"[^a-zA-Z0-9_]", "_", tenant_id)[:20]
        prefix = f"tenant_{clean_tenant}"
        try:
            for c in self._client.list_collections():
                meta = getattr(c, "metadata", {}) or {}
                if meta.get("tenant_id") == tenant_id:
                    cols.append(c)
                elif c.name == f"{prefix}_vectors" or c.name.startswith(f"{prefix}__"):
                    cols.append(c)
        except Exception:
            pass

        if not cols:
            try:
                c = self._client.get_collection(name=self._get_collection_name(tenant_id))
                cols.append(c)
            except Exception:
                pass
        return cols

    def upsert_vectors(
        self,
        context: TenantContext,
        records: list[TenantVectorRecord],
    ) -> int:
        if not records:
            return 0
        if context.tenant_id in self._deleted_tenants:
            logger.warning("Rejecting vector upsert: tenant %s is deleted/tombstoned in memory", context.tenant_id)
            return 0

        # Durable persistent check against SQLite tenant_deletion_tombstones
        try:
            from backend.app.core.config import get_settings
            from backend.app.storage.database import get_connection
            settings = get_settings()
            conn = get_connection(settings.sqlite_db_path)
            cur = conn.cursor()
            cur.execute("SELECT 1 FROM tenant_deletion_tombstones WHERE tenant_id = ?", (context.tenant_id,))
            if cur.fetchone() is not None:
                self._deleted_tenants.add(context.tenant_id)
                conn.close()
                logger.warning("Rejecting vector upsert: tenant %s is recorded in persistent tombstones", context.tenant_id)
                return 0
            conn.close()
        except Exception:
            pass

        for rec in records:
            context.assert_ownership(rec.tenant_id)

        first_profile = records[0].model_version if records else "fake"
        col_name = self._get_collection_name(context.tenant_id, profile=first_profile)
        col = self._client.get_or_create_collection(
            name=col_name,
            metadata={"tenant_id": context.tenant_id, "hnsw:space": "cosine", "profile": first_profile},
        )

        ids = [
            rec.vector_id or build_vector_id(rec.tenant_id, rec.message_id, rec.revision, rec.model_version)
            for rec in records
        ]
        embeddings = [rec.embedding for rec in records]
        metadatas = [
            {
                "tenant_id": context.tenant_id,
                "chat_id": rec.chat_id,
                "message_id": rec.message_id,
                "revision": rec.revision,
                "model_version": rec.model_version,
                "vector_id": ids[i],
                "allocation_id": rec.allocation_id or "",
                "message_date": rec.metadata.get("message_date", ""),
                **rec.metadata,
            }
            for i, rec in enumerate(records)
        ]
        documents = [f"msg_{rec.message_id}" for rec in records]

        col.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents,
        )
        return len(records)

    def query_vectors(
        self,
        context: TenantContext,
        query_embedding: list[float],
        limit: int = 10,
        chat_id: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list[TenantVectorQueryResult]:
        cols = self._get_tenant_collections(context.tenant_id)
        if not cols:
            return []

        conditions: list[dict[str, Any]] = [{"tenant_id": context.tenant_id}]
        if chat_id:
            conditions.append({"chat_id": chat_id})
        if start_date:
            conditions.append({"message_date": {"$gte": start_date.isoformat()}})
        if end_date:
            conditions.append({"message_date": {"$lte": end_date.isoformat()}})

        where_dict = {"$and": conditions} if len(conditions) > 1 else conditions[0]

        all_results: list[TenantVectorQueryResult] = []
        for col in cols:
            try:
                results = col.query(
                    query_embeddings=[query_embedding],
                    n_results=limit,
                    where=where_dict,
                )
            except Exception:
                continue

            if not results or not results["ids"] or not results["ids"][0]:
                continue

            ids = results["ids"][0]
            distances = results["distances"][0] if "distances" in results and results["distances"] else [0.0] * len(ids)
            metas = results["metadatas"][0] if "metadatas" in results and results["metadatas"] else [{}] * len(ids)

            for mid, dist, meta in zip(ids, distances, metas):
                similarity = max(-1.0, min(1.0, 1.0 - dist))
                msg_id = str(meta.get("message_id", mid))
                all_results.append(
                    TenantVectorQueryResult(
                        message_id=msg_id,
                        chat_id=str(meta.get("chat_id", "")),
                        similarity=similarity,
                        distance=dist,
                        metadata=dict(meta),
                        vector_id=mid,
                    )
                )

        all_results.sort(key=lambda r: r.distance)
        return all_results[:limit]

    def delete_vectors(
        self,
        context: TenantContext,
        message_ids: list[str],
    ) -> int:
        """
        Delete vectors belonging to tenant by internal message IDs or canonical vector IDs.
        Resolves CONS-9D-01 by matching metadata message_id or exact vector ID.
        """
        if not message_ids:
            return 0
        cols = self._get_tenant_collections(context.tenant_id)
        if not cols:
            return 0
        deleted = 0
        for col in cols:
            for item in message_ids:
                try:
                    if item.startswith("vec_"):
                        col.delete(ids=[item], where={"tenant_id": context.tenant_id})
                    else:
                        col.delete(where={"message_id": item})
                    deleted += 1
                except Exception:
                    pass
        return deleted

    def delete_exact_vector_ids(
        self,
        context: TenantContext,
        vector_ids: list[str],
    ) -> int:
        """
        Delete exact canonical vector IDs strictly scoped to the authenticated tenant.
        """
        if not vector_ids:
            return 0
        cols = self._get_tenant_collections(context.tenant_id)
        if not cols:
            return 0
        for col in cols:
            try:
                col.delete(ids=vector_ids, where={"tenant_id": context.tenant_id})
            except Exception:
                pass
        return len(vector_ids)

    def delete_tenant_vectors(
        self,
        context: TenantContext,
    ) -> int:
        self._deleted_tenants.add(context.tenant_id)
        try:
            name = self._get_collection_name(context.tenant_id)
            self._client.delete_collection(name=name)
            return 1
        except Exception:
            return 0

    def reconcile_tenant_deletion(
        self,
        context: TenantContext,
    ) -> int:
        """
        Physically verify and sweep any ghost collections remaining for a deleted tenant.
        """
        self._deleted_tenants.add(context.tenant_id)
        deleted = 0
        try:
            prefix = f"tenant_{context.tenant_id[:20]}"
            for col in self._client.list_collections():
                if col.name.startswith(prefix) or context.tenant_id in col.name:
                    try:
                        self._client.delete_collection(name=col.name)
                        deleted += 1
                    except Exception:
                        pass
        except Exception:
            pass
        return deleted
