"""
SeaSearch — ChromaDB Persistent Vector Store.

Encapsulates persistent vector storage using ChromaDB, enforcing cosine similarity,
collection metadata fingerprint validation, batch upserting, nearest-neighbor querying,
and reconciliation helpers.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel, Field

from backend.app.core.config import Settings, get_settings
from backend.app.embeddings.fingerprint import compute_embedding_fingerprint

logger = logging.getLogger(__name__)


class IncompatibleIndexError(Exception):
    """Raised when an existing ChromaDB collection's embedding fingerprint does not match current configuration."""


class VectorQueryResult(BaseModel):
    """Representation of a vector similarity search match."""

    document_id: str = Field(..., description="Canonical document ID (message identifier).")
    distance: float = Field(
        ..., description="ChromaDB distance metric (cosine distance: 1 - cosine_sim)."
    )
    similarity: float = Field(
        ..., description="Cosine similarity score (1 - distance), bounded in [-1.0, 1.0]."
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Metadata associated with the indexed vector."
    )


class ChromaVectorStore:
    """
    Manages persistent vector indexing and retrieval via ChromaDB.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        collection_name: str | None = None,
        expected_fingerprint: str | None = None,
        persist_dir: Path | str | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._persist_dir = (
            Path(persist_dir)
            if persist_dir is not None
            else Path(self._settings.chroma_persist_dir)
        )
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._collection_name = collection_name or self._settings.chroma_collection
        self._expected_fingerprint = expected_fingerprint

        # Initialize persistent client with telemetry disabled
        self._client = chromadb.PersistentClient(
            path=str(self._persist_dir),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                is_persistent=True,
            ),
        )
        self._collection = self._init_collection()

    @property
    def persist_dir(self) -> Path:
        """Return the active persistence directory path."""
        return self._persist_dir

    @property
    def collection_name(self) -> str:
        return self._collection_name

    @property
    def client(self) -> chromadb.PersistentClient:
        return self._client

    @property
    def collection(self) -> Collection:
        return self._collection

    def _init_collection(self) -> Collection:
        """
        Get or create the collection with cosine distance and embedding fingerprint metadata.
        Verifies fingerprint compatibility if existing.
        """
        fingerprint = self._expected_fingerprint or compute_embedding_fingerprint(
            {
                "model_name": self._settings.embedding_model,
                "dimension": 1024,
                "max_length": self._settings.embedding_max_length,
                "normalize": self._settings.embedding_normalize,
                "pooling": "dense",
            }
        )

        target_metadata = {
            "hnsw:space": "cosine",
            "model_name": self._settings.embedding_model,
            "dimension": 1024,
            "fingerprint": fingerprint,
        }

        try:
            col = self._client.get_collection(name=self._collection_name)
            existing_meta = col.metadata or {}
            existing_fingerprint = existing_meta.get("fingerprint")

            if (
                existing_fingerprint is not None
                and self._expected_fingerprint is not None
                and existing_fingerprint != self._expected_fingerprint
            ):
                raise IncompatibleIndexError(
                    f"Collection '{self._collection_name}' has incompatible fingerprint "
                    f"'{existing_fingerprint}', expected '{self._expected_fingerprint}'."
                )

            logger.info(
                "Connected to existing ChromaDB collection '%s' (count: %d, fingerprint: %s)",
                self._collection_name,
                col.count(),
                existing_fingerprint,
            )
            return col
        except IncompatibleIndexError:
            raise
        except Exception:
            # Collection does not exist; create it
            logger.info(
                "Creating new ChromaDB collection '%s' with cosine metric and fingerprint '%s'",
                self._collection_name,
                fingerprint,
            )
            return self._client.create_collection(
                name=self._collection_name,
                metadata=target_metadata,
            )

    def count_vectors(self) -> int:
        """Return total number of vectors stored in the collection."""
        return self._collection.count()

    def upsert_vectors(
        self,
        document_ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
        documents: list[str] | None = None,
    ) -> int:
        """
        Upsert a batch of vectors with associated IDs and metadata.
        """
        if not document_ids:
            return 0

        if len(document_ids) != len(embeddings) or len(document_ids) != len(metadatas):
            raise ValueError(
                f"Length mismatch: IDs ({len(document_ids)}), embeddings ({len(embeddings)}), "
                f"metadatas ({len(metadatas)})"
            )

        # ChromaDB requires metadata values to be primitives (str, int, float, bool)
        sanitized_metadatas: list[dict[str, Any]] = []
        for meta in metadatas:
            sanitized: dict[str, Any] = {}
            for k, v in meta.items():
                if v is None:
                    continue
                if isinstance(v, (str, int, float, bool)):
                    sanitized[k] = v
                else:
                    sanitized[k] = str(v)
            if not sanitized:
                sanitized["_default"] = True
            sanitized_metadatas.append(sanitized)

        self._collection.upsert(
            ids=document_ids,
            embeddings=embeddings,
            metadatas=sanitized_metadatas,
            documents=documents if documents is not None else ["" for _ in document_ids],
        )

        return len(document_ids)

    def query_vectors(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        where_filter: dict[str, Any] | None = None,
    ) -> list[VectorQueryResult]:
        """
        Query the vector index using cosine similarity.
        Returns matches ordered from highest similarity (lowest distance) to lowest.
        """
        total = self.count_vectors()
        if total == 0:
            return []

        actual_n_results = min(top_k, total)

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": actual_n_results,
            "include": ["metadatas", "distances"],
        }
        if where_filter:
            query_kwargs["where"] = where_filter

        results = self._collection.query(**query_kwargs)

        matched_ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        output: list[VectorQueryResult] = []
        for doc_id, dist, meta in zip(matched_ids, distances, metadatas, strict=False):
            # ChromaDB cosine distance = 1 - cosine_similarity.
            # Thus similarity = 1 - distance. Due to floating-point rounding, clamp to [-1.0, 1.0].
            sim = max(-1.0, min(1.0, 1.0 - float(dist)))
            output.append(
                VectorQueryResult(
                    document_id=doc_id,
                    distance=float(dist),
                    similarity=sim,
                    metadata=meta or {},
                )
            )

        return output

    def delete_vectors(self, document_ids: list[str]) -> int:
        """Delete vectors by document ID list."""
        if not document_ids:
            return 0
        self._collection.delete(ids=document_ids)
        return len(document_ids)

    def list_vector_ids(self, limit: int | None = None, offset: int = 0) -> list[str]:
        """List vector IDs stored in the collection."""
        res = self._collection.get(
            limit=limit,
            offset=offset,
            include=[],
        )
        return res.get("ids", [])

    def get_metadatas(self, document_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Retrieve metadata for a list of document IDs."""
        if not document_ids:
            return {}
        res = self._collection.get(
            ids=document_ids,
            include=["metadatas"],
        )
        ids = res.get("ids", [])
        metas = res.get("metadatas", [])
        return {doc_id: (meta or {}) for doc_id, meta in zip(ids, metas, strict=False)}

    def get_all_id_and_hash_map(self) -> dict[str, str]:
        """
        Retrieve a mapping of document_id -> content_hash for all vectors in the collection.
        Crucial for fast in-memory incremental synchronization and reconciliation.
        """
        total = self.count_vectors()
        if total == 0:
            return {}

        res = self._collection.get(
            limit=total,
            include=["metadatas"],
        )
        ids = res.get("ids", [])
        metas = res.get("metadatas", [])

        id_hash_map: dict[str, str] = {}
        for doc_id, meta in zip(ids, metas, strict=False):
            if meta and "content_hash" in meta:
                id_hash_map[doc_id] = str(meta["content_hash"])
            else:
                id_hash_map[doc_id] = ""

        return id_hash_map

    def reset(self) -> None:
        """Delete all vectors in the collection."""
        self._client.delete_collection(name=self._collection_name)
        self._collection = self._init_collection()
