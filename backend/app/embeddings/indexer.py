"""
SeaSearch — Incremental Vector Indexer.

Synchronizes canonical messages from SQLite into ChromaDB with BGE-M3 embeddings.
Supports resumable keyset batching, content-hash change detection, dry-run mode,
and persistent SQLite checkpoints.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from pydantic import BaseModel, Field

from backend.app.core.config import Settings, get_settings
from backend.app.embeddings.reader import MessageReader
from backend.app.embeddings.service import EmbeddingServiceProtocol
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.ingestion.schemas import CanonicalMessage
from backend.app.storage.checkpoint_repo import CheckpointRepository

logger = logging.getLogger(__name__)


class IndexingResult(BaseModel):
    """Execution telemetry for a vector indexing run."""

    records_seen: int = Field(default=0, description="Total messages processed.")
    records_inserted: int = Field(default=0, description="New vectors added to ChromaDB.")
    records_updated: int = Field(default=0, description="Existing vectors updated due to content hash changes.")
    records_skipped: int = Field(default=0, description="Unchanged vectors skipped without re-embedding.")
    last_rowid: int = Field(default=0, description="Highest SQLite rowid reached.")
    last_document_id: str | None = Field(default=None, description="Document ID of the last processed message.")
    duration_seconds: float = Field(default=0.0, description="Total indexing duration.")
    throughput_msg_per_sec: float = Field(default=0.0, description="Messages processed per second.")
    dry_run: bool = Field(default=False, description="Whether this was a simulation run.")


class VectorIndexer:
    """
    Coordinates batch extraction, incremental diffing, dense embedding,
    and ChromaDB vector persistence.
    """

    def __init__(
        self,
        reader: MessageReader,
        embedding_service: EmbeddingServiceProtocol,
        vector_store: ChromaVectorStore,
        checkpoint_repo: CheckpointRepository,
        settings: Settings | None = None,
    ) -> None:
        self._reader = reader
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._checkpoint_repo = checkpoint_repo
        self._settings = settings or get_settings()

    def run_indexing(
        self,
        batch_size: int | None = None,
        limit: int | None = None,
        resume: bool = True,
        dry_run: bool = False,
        force_reindex: bool = False,
    ) -> IndexingResult:
        """
        Execute indexing loop.

        Args:
            batch_size: Batch size for SQLite reading and embedding (defaults to settings.index_batch_size).
            limit: Maximum total messages to process.
            resume: If True, resume from checkpoint rowid; if False, start from rowid 0.
            dry_run: If True, simulate actions without calling model inference or modifying ChromaDB.
            force_reindex: If True, ignore existing ChromaDB vectors and re-embed all records.
        """
        start_time = time.perf_counter()
        actual_batch_size = batch_size or self._settings.index_batch_size
        collection_name = self._vector_store.collection_name
        current_fingerprint = self._embedding_service.fingerprint

        start_rowid = 0
        if resume and not force_reindex:
            checkpoint = self._checkpoint_repo.get_checkpoint(collection_name)
            if checkpoint and checkpoint.fingerprint == current_fingerprint:
                start_rowid = checkpoint.last_rowid
                logger.info(
                    "Resuming indexing for '%s' from rowid %d (previously indexed: %d)",
                    collection_name,
                    start_rowid,
                    checkpoint.total_indexed,
                )
            elif checkpoint and checkpoint.fingerprint != current_fingerprint:
                logger.warning(
                    "Checkpoint fingerprint '%s' does not match current '%s'. Starting from rowid 0.",
                    checkpoint.fingerprint,
                    current_fingerprint,
                )

        # Preload ChromaDB vector hash map for fast diffing if not force_reindex
        existing_hashes = {}
        if not force_reindex and not dry_run:
            existing_hashes = self._vector_store.get_all_id_and_hash_map()
            logger.info("Loaded %d existing vector hashes from ChromaDB for diffing.", len(existing_hashes))

        stats = IndexingResult(dry_run=dry_run)
        current_highest_rowid = start_rowid
        last_doc_id: str | None = None

        batch_generator = self._reader.iter_batches(
            batch_size=actual_batch_size,
            start_rowid=start_rowid,
            limit=limit,
        )

        for batch in batch_generator:
            batch_to_embed: list[tuple[int, CanonicalMessage, str]] = []  # (rowid, msg, action)

            for rowid, msg in batch:
                stats.records_seen += 1
                current_highest_rowid = rowid
                last_doc_id = msg.document_id

                if force_reindex:
                    batch_to_embed.append((rowid, msg, "insert"))
                    continue

                existing_hash = existing_hashes.get(msg.document_id)
                if existing_hash is None:
                    # New message
                    batch_to_embed.append((rowid, msg, "insert"))
                elif existing_hash != msg.content_hash:
                    # Content updated
                    batch_to_embed.append((rowid, msg, "update"))
                else:
                    # Unchanged
                    stats.records_skipped += 1

            # Process items needing embedding
            if batch_to_embed:
                if dry_run:
                    for _, _, action in batch_to_embed:
                        if action == "insert":
                            stats.records_inserted += 1
                        else:
                            stats.records_updated += 1
                else:
                    # Generate embeddings
                    texts = [msg.normalized_text for _, msg, _ in batch_to_embed]
                    doc_ids = [msg.document_id for _, msg, _ in batch_to_embed]
                    embeddings = self._embedding_service.encode_documents(texts)

                    metadatas: list[dict[str, Any]] = []
                    for _, msg, _ in batch_to_embed:
                        metadatas.append({
                            "document_id": msg.document_id,
                            "content_hash": msg.content_hash,
                            "channel_id": msg.channel_id,
                            "channel_username": msg.channel_username or "",
                            "published_at": msg.published_at.isoformat(),
                            "fingerprint": current_fingerprint,
                        })

                    # Upsert to ChromaDB
                    self._vector_store.upsert_vectors(
                        document_ids=doc_ids,
                        embeddings=embeddings,
                        metadatas=metadatas,
                        documents=texts,
                    )

                    # Update local hash cache
                    for _, msg, action in batch_to_embed:
                        existing_hashes[msg.document_id] = msg.content_hash
                        if action == "insert":
                            stats.records_inserted += 1
                        else:
                            stats.records_updated += 1

                    # Persist checkpoint
                    self._checkpoint_repo.save_checkpoint(
                        collection_name=collection_name,
                        last_rowid=current_highest_rowid,
                        last_document_id=last_doc_id,
                        fingerprint=current_fingerprint,
                        total_indexed=stats.records_inserted + stats.records_updated,
                    )

            logger.debug(
                "Batch processed. Seen: %d, Inserted: %d, Updated: %d, Skipped: %d",
                stats.records_seen,
                stats.records_inserted,
                stats.records_updated,
                stats.records_skipped,
            )

        elapsed = time.perf_counter() - start_time
        stats.duration_seconds = round(elapsed, 4)
        stats.last_rowid = current_highest_rowid
        stats.last_document_id = last_doc_id
        if elapsed > 0:
            stats.throughput_msg_per_sec = round(stats.records_seen / elapsed, 2)

        return stats
