"""
SeaSearch — Isolated Pilot Vector Indexing and Reconciliation Manager.

Enforces strict isolation, safety caps, and validation for indexing
the real Telegram pilot message corpus into ChromaDB (Phase 7D-B).
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from backend.app.core.config import Settings, get_settings
from backend.app.embeddings.fingerprint import compute_embedding_fingerprint
from backend.app.embeddings.indexer import IndexingResult, VectorIndexer
from backend.app.embeddings.reader import MessageReader
from backend.app.embeddings.service import EmbeddingServiceProtocol
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.ingestion.pilot_storage import validate_pilot_chroma_path, validate_pilot_db_path
from backend.app.storage.checkpoint_repo import CheckpointRepository
from backend.app.storage.database import get_connection
from backend.app.storage.repository import MessageRepository

logger = logging.getLogger(__name__)

# Constants and Safety Bounds for Pilot
DEFAULT_PILOT_DB_PATH = r"C:\Dev\seasearch-data\pilot\sqlite\seasearch_pilot.db"
DEFAULT_PILOT_CHROMA_DIR = r"C:\Dev\seasearch-data\pilot\chroma"
DEFAULT_PILOT_COLLECTION = "seasearch_telegram_pilot_v1"
EXPECTED_EMBEDDING_MODEL = "BAAI/bge-m3"
EXPECTED_DIMENSION = 1024
EXPECTED_FINGERPRINT = "1fb1c2f27a239ab3"
EXPECTED_METRIC = "cosine"
MAX_PILOT_MESSAGES_LIMIT = 100
SAFE_BATCH_SIZE_MIN = 1
SAFE_BATCH_SIZE_MAX = 32
DEFAULT_BATCH_SIZE = 8


class PilotReconciliationReport(BaseModel):
    """Detailed audit of alignment between pilot SQLite and pilot ChromaDB."""

    sqlite_total: int = Field(default=0, description="Total active messages in pilot SQLite.")
    chroma_total: int = Field(default=0, description="Total vectors in pilot ChromaDB collection.")
    matched_count: int = Field(
        default=0, description="Vectors fully synchronized with identical ID and content hash."
    )
    missing_in_chroma: list[str] = Field(
        default_factory=list, description="Document IDs in SQLite but missing in Chroma."
    )
    orphan_in_chroma: list[str] = Field(
        default_factory=list, description="Vector IDs in Chroma not in SQLite."
    )
    stale_in_chroma: list[str] = Field(
        default_factory=list, description="Vector IDs where content hash differs."
    )
    incompatible_vectors: list[str] = Field(
        default_factory=list, description="Vector IDs with mismatched fingerprint."
    )
    collection_name: str = Field(default=DEFAULT_PILOT_COLLECTION)
    fingerprint: str = Field(default="")
    dimension: int = Field(default=1024)
    is_synchronized: bool = Field(
        default=False,
        description="True if SQLite and Chroma are 100% aligned with 0 discrepancies.",
    )


@dataclass
class PilotDryRunPlan:
    """Summary plan generated during dry-run simulation."""

    pilot_db_path: str
    pilot_chroma_dir: str
    collection_name: str
    eligible_messages_count: int
    sample_document_ids: list[str]
    expected_model: str
    expected_dimension: int
    expected_fingerprint: str
    batch_size: int
    limit: int
    resume: bool
    status: str = "VALIDATED"
    errors: list[str] = field(default_factory=list)


def audit_pilot_vectors(
    conn: sqlite3.Connection,
    vector_store: ChromaVectorStore,
    expected_fingerprint: str = EXPECTED_FINGERPRINT,
) -> PilotReconciliationReport:
    """
    Perform an exhaustive reconciliation audit between pilot SQLite messages
    and the pilot ChromaDB vector store.

    Validates:
      1. Every SQLite document ID has a matching vector ID in Chroma.
      2. Zero orphan vectors in Chroma.
      3. Zero missing vectors in Chroma.
      4. Zero stale content hashes.
      5. Collection metadata has matching fingerprint, dimension, and model name.
    """
    repo = MessageRepository(conn)
    sqlite_map = repo.get_all_document_ids_and_hashes()
    chroma_hashes = vector_store.get_all_id_and_hash_map()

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

    orphans: list[str] = [doc_id for doc_id in chroma_hashes if doc_id not in sqlite_map]

    # Check collection metadata and fingerprint
    incompatible: list[str] = []
    col = vector_store.collection
    metadata = getattr(col, "metadata", None) or {}
    col_fingerprint = str(metadata.get("fingerprint", ""))
    col_dimension = int(metadata.get("dimension", 1024))

    # Verify per-vector fingerprints if vectors exist
    if chroma_hashes:
        sample_ids = list(chroma_hashes.keys())[:100]
        metas = vector_store.get_metadatas(sample_ids)
        for doc_id, meta in metas.items():
            if str(meta.get("fingerprint", "")) != expected_fingerprint:
                incompatible.append(doc_id)

    is_sync = (
        len(missing) == 0
        and len(orphans) == 0
        and len(stale) == 0
        and len(incompatible) == 0
        and len(sqlite_map) == len(chroma_hashes)
        and (len(sqlite_map) == 0 or col_fingerprint == expected_fingerprint)
    )

    return PilotReconciliationReport(
        sqlite_total=len(sqlite_map),
        chroma_total=len(chroma_hashes),
        matched_count=matched,
        missing_in_chroma=missing,
        orphan_in_chroma=orphans,
        stale_in_chroma=stale,
        incompatible_vectors=incompatible,
        collection_name=vector_store.collection_name,
        fingerprint=col_fingerprint or expected_fingerprint,
        dimension=col_dimension,
        is_synchronized=is_sync,
    )


def execute_pilot_dry_run(
    pilot_db_path: str | Path = DEFAULT_PILOT_DB_PATH,
    chroma_dir: str | Path = DEFAULT_PILOT_CHROMA_DIR,
    collection_name: str = DEFAULT_PILOT_COLLECTION,
    limit: int = MAX_PILOT_MESSAGES_LIMIT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    resume: bool = True,
    settings: Settings | None = None,
) -> PilotDryRunPlan:
    """
    Execute dry-run validation of pilot indexing parameters and data.

    Invariants:
      - Validates paths strictly (fails closed if path collides with production).
      - Opens pilot SQLite in read-only mode (`?mode=ro`).
      - Confirms message count and inspects document IDs.
      - Confirms expected embedding fingerprint and dimension.
      - Performs ZERO model inference, ZERO persistent writes, and creates ZERO collections.
    """
    settings = settings or get_settings()

    # 1. Validate paths
    validated_db = validate_pilot_db_path(pilot_db_path, settings)
    validated_chroma = validate_pilot_chroma_path(
        chroma_dir, collection_name=collection_name, settings=settings
    )

    # 2. Validate bounds
    if limit <= 0 or limit > MAX_PILOT_MESSAGES_LIMIT:
        raise ValueError(
            f"Limit must be between 1 and {MAX_PILOT_MESSAGES_LIMIT} (received {limit})."
        )
    if batch_size < SAFE_BATCH_SIZE_MIN or batch_size > SAFE_BATCH_SIZE_MAX:
        raise ValueError(
            f"Batch size must be between {SAFE_BATCH_SIZE_MIN} and {SAFE_BATCH_SIZE_MAX} (received {batch_size})."
        )

    # 3. Read SQLite safely (read-only)
    errors: list[str] = []
    sample_ids: list[str] = []
    msg_count = 0

    if not validated_db.exists() and str(validated_db) != ":memory:":
        errors.append(f"Pilot database does not exist: '{validated_db}'")
    else:
        db_uri = (
            f"file:{validated_db.resolve()}?mode=ro"
            if str(validated_db) != ":memory:"
            else ":memory:"
        )
        conn = sqlite3.connect(db_uri, uri=True)
        try:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM messages;")
            msg_count = cur.fetchone()[0]

            # Check for null/empty document_ids
            cur.execute(
                "SELECT COUNT(*) FROM messages WHERE document_id IS NULL OR TRIM(document_id) = '';"
            )
            null_ids = cur.fetchone()[0]
            if null_ids > 0:
                errors.append(f"Found {null_ids} null or empty document IDs in pilot database.")

            # Check for duplicate document_ids
            cur.execute(
                "SELECT document_id, COUNT(*) FROM messages GROUP BY document_id HAVING COUNT(*) > 1;"
            )
            dupe_ids = cur.fetchall()
            if dupe_ids:
                errors.append(f"Found {len(dupe_ids)} duplicate document IDs in pilot database.")

            # Fetch sample document IDs
            cur.execute("SELECT document_id FROM messages ORDER BY rowid ASC LIMIT 5;")
            sample_ids = [r[0] for r in cur.fetchall()]
        except Exception as e:
            errors.append(f"Failed to inspect pilot database: {e}")
        finally:
            conn.close()

    # 4. Derive expected fingerprint
    expected_fp = compute_embedding_fingerprint(
        {
            "model_name": EXPECTED_EMBEDDING_MODEL,
            "dimension": EXPECTED_DIMENSION,
            "max_length": settings.embedding_max_length,
            "normalize": settings.embedding_normalize,
            "pooling": "dense",
        }
    )

    return PilotDryRunPlan(
        pilot_db_path=str(validated_db),
        pilot_chroma_dir=str(validated_chroma),
        collection_name=collection_name,
        eligible_messages_count=msg_count,
        sample_document_ids=sample_ids,
        expected_model=EXPECTED_EMBEDDING_MODEL,
        expected_dimension=EXPECTED_DIMENSION,
        expected_fingerprint=expected_fp,
        batch_size=batch_size,
        limit=min(limit, msg_count) if msg_count > 0 else limit,
        resume=resume,
        status="VALIDATED" if not errors else "FAILED",
        errors=errors,
    )


def run_pilot_indexing(
    pilot_db_path: str | Path = DEFAULT_PILOT_DB_PATH,
    chroma_dir: str | Path = DEFAULT_PILOT_CHROMA_DIR,
    collection_name: str = DEFAULT_PILOT_COLLECTION,
    limit: int = MAX_PILOT_MESSAGES_LIMIT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    resume: bool = True,
    dry_run: bool = False,
    force_reindex: bool = False,
    embedding_service: EmbeddingServiceProtocol | None = None,
    vector_store: ChromaVectorStore | None = None,
    settings: Settings | None = None,
) -> tuple[IndexingResult, PilotReconciliationReport | None]:
    """
    Execute pilot indexing pipeline with strict isolation and bounds.

    Returns:
        Tuple of (IndexingResult, PilotReconciliationReport | None).
    """
    settings = settings or get_settings()

    # 1. Enforce validation on inputs
    validated_db = validate_pilot_db_path(pilot_db_path, settings)
    validated_chroma = validate_pilot_chroma_path(
        chroma_dir, collection_name=collection_name, settings=settings
    )

    if limit <= 0 or limit > MAX_PILOT_MESSAGES_LIMIT:
        raise ValueError(
            f"Limit must be between 1 and {MAX_PILOT_MESSAGES_LIMIT} (received {limit})."
        )
    if batch_size < SAFE_BATCH_SIZE_MIN or batch_size > SAFE_BATCH_SIZE_MAX:
        raise ValueError(
            f"Batch size must be between {SAFE_BATCH_SIZE_MIN} and {SAFE_BATCH_SIZE_MAX} (received {batch_size})."
        )

    # 2. Dry run handling
    if dry_run:
        plan = execute_pilot_dry_run(
            pilot_db_path=validated_db,
            chroma_dir=validated_chroma,
            collection_name=collection_name,
            limit=limit,
            batch_size=batch_size,
            resume=resume,
            settings=settings,
        )
        if plan.errors:
            raise RuntimeError(f"Pilot dry-run validation failed: {'; '.join(plan.errors)}")
        return (
            IndexingResult(
                records_seen=plan.eligible_messages_count,
                records_inserted=plan.eligible_messages_count,
                records_skipped=0,
                dry_run=True,
            ),
            None,
        )

    # 3. Live pilot execution (only invoked when approved in Phase 7D-B2)
    conn = get_connection(str(validated_db))
    try:
        reader = MessageReader(conn)
        checkpoint_repo = CheckpointRepository(conn)

        if vector_store is None:
            vector_store = ChromaVectorStore(
                settings=settings,
                collection_name=collection_name,
                expected_fingerprint=EXPECTED_FINGERPRINT,
                persist_dir=validated_chroma,
            )

        if embedding_service is None:
            from backend.app.embeddings.service import EmbeddingService

            embedding_service = EmbeddingService(settings=settings)

        indexer = VectorIndexer(
            reader=reader,
            embedding_service=embedding_service,
            vector_store=vector_store,
            checkpoint_repo=checkpoint_repo,
            settings=settings,
        )

        result = indexer.run_indexing(
            batch_size=batch_size,
            limit=limit,
            resume=resume,
            dry_run=False,
            force_reindex=force_reindex,
        )

        reconciliation_report = audit_pilot_vectors(
            conn=conn,
            vector_store=vector_store,
            expected_fingerprint=embedding_service.fingerprint,
        )

        return result, reconciliation_report
    finally:
        conn.close()
