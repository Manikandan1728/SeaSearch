"""
SeaSearch — Vector Store Reconciliation Service.

Detects and resolves discrepancies between SQLite canonical messages and ChromaDB vectors:
- Missing: records in SQLite without ChromaDB vectors.
- Stale: records where SQLite content_hash differs from ChromaDB metadata.
- Orphan: vectors in ChromaDB whose document_id does not exist in SQLite.
- Incompatible: vectors whose configuration fingerprint does not match the active service.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from backend.app.embeddings.service import EmbeddingServiceProtocol
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.storage.repository import MessageRepository

logger = logging.getLogger(__name__)


class ReconciliationReport(BaseModel):
    """Detailed audit of alignment between SQLite and ChromaDB."""

    sqlite_total: int = Field(default=0, description="Total active messages in SQLite.")
    chroma_total: int = Field(default=0, description="Total vectors in ChromaDB collection.")
    matched_count: int = Field(default=0, description="Vectors fully synchronized and unchanged.")
    missing_in_chroma: list[str] = Field(default_factory=list, description="Document IDs in SQLite but missing in ChromaDB.")
    stale_in_chroma: list[str] = Field(default_factory=list, description="Document IDs where content_hash differs.")
    orphan_in_chroma: list[str] = Field(default_factory=list, description="Vector IDs in ChromaDB not found in SQLite.")
    incompatible_vectors: list[str] = Field(default_factory=list, description="Vector IDs with mismatched fingerprint.")
    is_synchronized: bool = Field(default=False, description="True if SQLite and ChromaDB are 100% aligned.")


class ReconciliationSummary(BaseModel):
    """Result of applying reconciliation actions."""

    orphans_deleted: int = Field(default=0, description="Number of orphan vectors removed from ChromaDB.")
    stale_reindexed: int = Field(default=0, description="Number of stale vectors re-embedded and updated.")
    missing_indexed: int = Field(default=0, description="Number of missing messages embedded and inserted.")
    incompatible_fixed: int = Field(default=0, description="Number of incompatible vectors re-embedded.")
    final_is_synchronized: bool = Field(default=False, description="Status after reconciliation.")


class ReconciliationService:
    """Performs integrity checks and synchronization between SQLite and ChromaDB."""

    def __init__(
        self,
        message_repo: MessageRepository,
        vector_store: ChromaVectorStore,
        embedding_service: EmbeddingServiceProtocol,
    ) -> None:
        self._repo = message_repo
        self._vector_store = vector_store
        self._embedding_service = embedding_service

    def audit(self) -> ReconciliationReport:
        """
        Scan SQLite and ChromaDB to produce an actionable discrepancy report.
        """
        sqlite_map = self._repo.get_all_document_ids_and_hashes()
        chroma_hashes = self._vector_store.get_all_id_and_hash_map()
        current_fingerprint = self._embedding_service.fingerprint

        missing: list[str] = []
        stale: list[str] = []
        matched = 0

        for doc_id, sql_hash in sqlite_map.items():
            if doc_id not in chroma_hashes:
                missing.append(doc_id)
            elif chroma_hashes[doc_id] != sql_hash:
                stale.append(doc_id)
            else:
                matched += 1

        orphans: list[str] = [
            doc_id for doc_id in chroma_hashes if doc_id not in sqlite_map
        ]

        # Check fingerprints for a sample or all
        incompatible: list[str] = []
        if chroma_hashes:
            sample_ids = list(chroma_hashes.keys())[:100]  # check first 100 sample
            metas = self._vector_store.get_metadatas(sample_ids)
            for doc_id, meta in metas.items():
                if meta.get("fingerprint") != current_fingerprint:
                    incompatible.append(doc_id)

        is_sync = (
            len(missing) == 0
            and len(stale) == 0
            and len(orphans) == 0
            and len(incompatible) == 0
            and len(sqlite_map) == len(chroma_hashes)
        )

        return ReconciliationReport(
            sqlite_total=len(sqlite_map),
            chroma_total=len(chroma_hashes),
            matched_count=matched,
            missing_in_chroma=missing,
            stale_in_chroma=stale,
            orphan_in_chroma=orphans,
            incompatible_vectors=incompatible,
            is_synchronized=is_sync,
        )

    def reconcile(
        self,
        report: ReconciliationReport | None = None,
        delete_orphans: bool = True,
        sync_missing_and_stale: bool = True,
    ) -> ReconciliationSummary:
        """
        Apply corrective actions based on audit results.
        """
        if report is None:
            report = self.audit()

        summary = ReconciliationSummary()

        # 1. Delete orphan vectors
        if delete_orphans and report.orphan_in_chroma:
            deleted = self._vector_store.delete_vectors(report.orphan_in_chroma)
            summary.orphans_deleted = deleted
            logger.info("Deleted %d orphan vectors from ChromaDB.", deleted)

        # 2. Reindex missing and stale
        if sync_missing_and_stale:
            ids_to_sync = report.missing_in_chroma + report.stale_in_chroma
            if ids_to_sync:
                current_fingerprint = self._embedding_service.fingerprint
                # Process in batches of 100
                chunk_size = 100
                for i in range(0, len(ids_to_sync), chunk_size):
                    chunk_ids = ids_to_sync[i : i + chunk_size]
                    messages_to_embed = []
                    for doc_id in chunk_ids:
                        msg = self._repo.get_by_document_id(doc_id)
                        if msg:
                            messages_to_embed.append(msg)

                    if messages_to_embed:
                        texts = [m.normalized_text for m in messages_to_embed]
                        embeddings = self._embedding_service.encode_documents(texts)
                        metas: list[dict[str, Any]] = [
                            {
                                "document_id": m.document_id,
                                "content_hash": m.content_hash,
                                "channel_id": m.channel_id,
                                "channel_username": m.channel_username or "",
                                "published_at": m.published_at.isoformat(),
                                "fingerprint": current_fingerprint,
                            }
                            for m in messages_to_embed
                        ]
                        self._vector_store.upsert_vectors(
                            document_ids=[m.document_id for m in messages_to_embed],
                            embeddings=embeddings,
                            metadatas=metas,
                            documents=texts,
                        )

                summary.missing_indexed = len(report.missing_in_chroma)
                summary.stale_reindexed = len(report.stale_in_chroma)

        # Verify final status
        final_audit = self.audit()
        summary.final_is_synchronized = final_audit.is_synchronized
        return summary
