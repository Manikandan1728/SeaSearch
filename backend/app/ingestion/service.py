"""
SeaSearch — Idempotent Ingestion Service.

Coordinates batch processing, deduplication tracking, database persistence,
and telemetry recording across diverse dataset sources.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterable
from pathlib import Path

from backend.app.core.logging import get_logger
from backend.app.ingestion.importers.base import BaseImporter
from backend.app.ingestion.importers.csv_importer import CSVImporter
from backend.app.ingestion.importers.json_importer import JSONImporter
from backend.app.ingestion.importers.jsonl_importer import JSONLImporter
from backend.app.ingestion.schemas import CanonicalMessage, IngestionStats, SourceType
from backend.app.storage.repository import MessageRepository

log = get_logger(__name__)


def get_importer_for_file(
    file_path: str | Path,
    source_type: SourceType = SourceType.SYNTHETIC,
    source_dataset: str | None = None,
    default_channel_id: str = "general",
) -> BaseImporter:
    """Select the appropriate importer based on file extension."""
    path = Path(file_path)
    ext = path.suffix.lower()
    dataset_name = source_dataset or path.stem

    if ext == ".jsonl":
        return JSONLImporter(source_type, dataset_name, default_channel_id)
    if ext == ".json":
        return JSONImporter(source_type, dataset_name, default_channel_id)
    if ext == ".csv":
        return CSVImporter(source_type, dataset_name, default_channel_id)

    raise ValueError(f"Unsupported file format: {ext} (supported: .jsonl, .json, .csv)")


class IngestionService:
    """Orchestrates streaming message ingestion into SQLite."""

    def __init__(self, conn: sqlite3.Connection, batch_size: int = 500) -> None:
        self.conn = conn
        self.repository = MessageRepository(conn)
        self.batch_size = max(10, batch_size)

    def ingest_records(
        self,
        records: Iterable[CanonicalMessage],
        source_dataset: str,
        source_file: str | None = None,
    ) -> IngestionStats:
        """
        Ingest an iterable stream of CanonicalMessage records in batches.

        Guarantees idempotency via ON CONFLICT DO NOTHING in SQLite.
        """
        stats = IngestionStats(
            run_id=f"run_{uuid.uuid4().hex[:12]}",
            source_dataset=source_dataset,
            source_file=source_file,
        )

        log.info("Starting ingestion run %s (dataset=%s)", stats.run_id, source_dataset)

        batch: list[CanonicalMessage] = []
        # In-memory tracking of hashes seen during this run
        seen_content_hashes: set[str] = set()

        try:
            for msg in records:
                stats.records_seen += 1

                # Exact duplicate detection
                if msg.content_hash in seen_content_hashes:
                    stats.exact_duplicates_seen += 1
                else:
                    seen_content_hashes.add(msg.content_hash)

                batch.append(msg)

                if len(batch) >= self.batch_size:
                    inserted, skipped = self._flush_batch(batch)
                    stats.records_inserted += inserted
                    stats.records_skipped += skipped
                    batch.clear()

            # Flush any remaining records
            if batch:
                inserted, skipped = self._flush_batch(batch)
                stats.records_inserted += inserted
                stats.records_skipped += skipped
                batch.clear()

            stats.mark_completed("completed")
            log.info(
                "Ingestion %s completed: %d seen, %d inserted, %d skipped, %d dupes in %.2fs (%.1f rec/s)",
                stats.run_id,
                stats.records_seen,
                stats.records_inserted,
                stats.records_skipped,
                stats.exact_duplicates_seen,
                stats.duration_seconds,
                stats.records_per_second,
            )

        except Exception as exc:
            stats.mark_completed("failed")
            stats.errors.append(str(exc))
            log.error("Ingestion %s failed: %s", stats.run_id, exc, exc_info=True)
            raise
        finally:
            # Record run metadata into database
            try:
                self.repository.record_ingestion_run(stats)
            except Exception as exc:
                log.warning("Could not persist ingestion stats: %s", exc)

        return stats

    def ingest_file(
        self,
        file_path: str | Path,
        source_type: SourceType = SourceType.SYNTHETIC,
        source_dataset: str | None = None,
        default_channel_id: str = "general",
    ) -> IngestionStats:
        """Auto-detect format and ingest file stream."""
        importer = get_importer_for_file(
            file_path=file_path,
            source_type=source_type,
            source_dataset=source_dataset,
            default_channel_id=default_channel_id,
        )
        stream = importer.iter_records(file_path)
        ds_name = source_dataset or Path(file_path).stem
        return self.ingest_records(
            records=stream,
            source_dataset=ds_name,
            source_file=str(file_path),
        )

    def _flush_batch(self, batch: list[CanonicalMessage]) -> tuple[int, int]:
        """Commit a batch of messages using the repository."""
        return self.repository.insert_batch(batch)
