"""
Unit tests for SeaSearch Isolated Pilot Vector Indexing and Reconciliation (Phase 7D-B1).

Strictly offline: Uses mocks, temporary SQLite test databases, and temporary test directories.
Never connects to Telegram, loads BGE-M3 weights, or modifies production data.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from backend.app.core.config import Settings
from backend.app.embeddings.pilot_indexing import (
    DEFAULT_PILOT_COLLECTION,
    audit_pilot_vectors,
    execute_pilot_dry_run,
    run_pilot_indexing,
)
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.ingestion.pilot_storage import validate_pilot_chroma_path
from backend.app.ingestion.schemas import CanonicalMessage, SourceType, generate_document_id
from backend.app.storage.database import get_connection
from backend.app.storage.repository import MessageRepository
from backend.app.storage.schema import init_database


@pytest.fixture
def mock_settings(tmp_path: Path) -> Settings:
    """Settings fixture with isolated temporary paths for testing."""
    return Settings(
        sqlite_db_path=str(tmp_path / "prod" / "sqlite" / "seasearch.db"),
        chroma_persist_dir=str(tmp_path / "prod" / "chroma"),
        chroma_collection="seasearch_bge_m3_dense_v1",
        embedding_model="BAAI/bge-m3",
        embedding_device="cpu",
        embedding_batch_size=8,
        embedding_max_length=512,
        embedding_normalize=True,
    )


@pytest.fixture
def test_pilot_chroma_dir(tmp_path: Path) -> Path:
    """Safe isolated directory under a path containing 'pilot'."""
    p = tmp_path / "pilot" / "chroma"
    p.mkdir(parents=True, exist_ok=True)
    return p


@pytest.fixture
def test_pilot_db(tmp_path: Path) -> Path:
    """Create a temporary initialized SQLite database with sample messages."""
    db_path = tmp_path / "pilot" / "sqlite" / "seasearch_pilot.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection(db_path)
    init_database(conn)
    repo = MessageRepository(conn)

    # Insert 10 sample messages adhering strictly to canonical format
    for i in range(1, 11):
        doc_id = generate_document_id(
            SourceType.TELEGRAM_EXPORT, "telegram_pilot_v1", "1005640892", str(i)
        )
        msg = CanonicalMessage(
            document_id=doc_id,
            source_type=SourceType.TELEGRAM_EXPORT,
            source_dataset="telegram_pilot_v1",
            channel_id="1005640892",
            message_id=str(i),
            original_text=f"Sample pilot Telegram message #{i} with features and privacy updates.",
            normalized_text=f"sample pilot telegram message #{i} with features and privacy updates.",
            content_hash=hashlib.sha256(f"message_{i}".encode()).hexdigest(),
            published_at="2024-06-01T12:00:00Z",
            channel_username="telegram",
            channel_title="Telegram News",
            message_url=f"https://t.me/telegram/{i}",
        )
        repo.insert_message(msg)

    conn.commit()
    conn.close()
    return db_path


class MockEmbeddingService:
    """Mock embedding generator returning deterministic 1024-dim vectors without ML inference."""

    def __init__(self, fingerprint: str = "1fb1c2f27a239ab3") -> None:
        self.dimension = 1024
        self.fingerprint = fingerprint

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        # Return deterministic dummy vectors of dimension 1024
        return [[0.1] * 1024 for _ in texts]

    def encode_query(self, query: str) -> list[float]:
        return [0.1] * 1024


# ==============================================================================
# 1. Path Validation & Storage Isolation Tests
# ==============================================================================


class TestPilotChromaPathValidation:
    """Verify strict storage isolation of pilot Chroma persistence paths."""

    def test_reject_exact_production_chroma_path(self, mock_settings: Settings) -> None:
        with pytest.raises(ValueError, match="matches the production Chroma directory"):
            validate_pilot_chroma_path(mock_settings.chroma_persist_dir, settings=mock_settings)

    def test_reject_windows_case_insensitive_production_chroma_path(
        self, mock_settings: Settings
    ) -> None:
        prod_upper = str(mock_settings.chroma_persist_dir).upper()
        with pytest.raises(ValueError, match="matches the production Chroma directory"):
            validate_pilot_chroma_path(prod_upper, settings=mock_settings)

    def test_reject_path_traversal_to_production_chroma(
        self, mock_settings: Settings, tmp_path: Path
    ) -> None:
        traversal = str(tmp_path / "pilot" / ".." / "prod" / "chroma")
        with pytest.raises(ValueError, match="matches the production Chroma directory"):
            validate_pilot_chroma_path(traversal, settings=mock_settings)

    def test_reject_production_chroma_containment(self, mock_settings: Settings) -> None:
        nested_in_prod = Path(mock_settings.chroma_persist_dir) / "subfolder"
        with pytest.raises(
            ValueError, match="cannot reside inside the production Chroma directory"
        ):
            validate_pilot_chroma_path(nested_in_prod, settings=mock_settings)

    def test_reject_production_sqlite_containment(self, mock_settings: Settings) -> None:
        sqlite_dir = Path(mock_settings.sqlite_db_path).parent
        nested_in_sqlite = sqlite_dir / "chroma"
        with pytest.raises(
            ValueError, match="cannot reside inside the production SQLite directory"
        ):
            validate_pilot_chroma_path(nested_in_sqlite, settings=mock_settings)

    def test_reject_non_pilot_directory(self, mock_settings: Settings, tmp_path: Path) -> None:
        arbitrary_dir = tmp_path / "data" / "analytics"
        with pytest.raises(
            ValueError, match="must reside under the explicit pilot storage directory"
        ):
            validate_pilot_chroma_path(arbitrary_dir, settings=mock_settings)

    def test_reject_empty_chroma_path(self, mock_settings: Settings) -> None:
        with pytest.raises(ValueError, match="cannot be empty"):
            validate_pilot_chroma_path("   ", settings=mock_settings)

    def test_accept_canonical_pilot_chroma_path(self, mock_settings: Settings) -> None:
        canonical_path = r"C:\Dev\seasearch-data\pilot\chroma"
        validated = validate_pilot_chroma_path(canonical_path, settings=mock_settings)
        assert "pilot" in str(validated).casefold()

    def test_accept_isolated_test_pilot_path(
        self, mock_settings: Settings, test_pilot_chroma_dir: Path
    ) -> None:
        validated = validate_pilot_chroma_path(test_pilot_chroma_dir, settings=mock_settings)
        assert validated == test_pilot_chroma_dir.resolve()

    def test_reject_production_collection_name(
        self, mock_settings: Settings, test_pilot_chroma_dir: Path
    ) -> None:
        with pytest.raises(ValueError, match="cannot use the production collection name"):
            validate_pilot_chroma_path(
                test_pilot_chroma_dir,
                collection_name=mock_settings.chroma_collection,
                settings=mock_settings,
            )

    def test_reject_collection_name_without_pilot(
        self, mock_settings: Settings, test_pilot_chroma_dir: Path
    ) -> None:
        with pytest.raises(ValueError, match="must contain 'pilot'"):
            validate_pilot_chroma_path(
                test_pilot_chroma_dir,
                collection_name="seasearch_telegram_v1",
                settings=mock_settings,
            )

    def test_reject_invalid_characters_collection_name(
        self, mock_settings: Settings, test_pilot_chroma_dir: Path
    ) -> None:
        with pytest.raises(ValueError, match="Invalid collection name"):
            validate_pilot_chroma_path(
                test_pilot_chroma_dir,
                collection_name="pilot_collection!@#",
                settings=mock_settings,
            )

    def test_accept_valid_pilot_collection_name(
        self, mock_settings: Settings, test_pilot_chroma_dir: Path
    ) -> None:
        validated = validate_pilot_chroma_path(
            test_pilot_chroma_dir,
            collection_name=DEFAULT_PILOT_COLLECTION,
            settings=mock_settings,
        )
        assert validated == test_pilot_chroma_dir.resolve()


# ==============================================================================
# 2. ChromaVectorStore Explicit PersistDir Tests
# ==============================================================================


class TestChromaVectorStoreExplicitPersistDir:
    """Verify ChromaVectorStore respects explicit persist_dir without breaking production callers."""

    def test_backward_compatibility_uses_settings_default(self, mock_settings: Settings) -> None:
        store = ChromaVectorStore(settings=mock_settings, collection_name="test_default_col")
        assert store.persist_dir == Path(mock_settings.chroma_persist_dir)

    def test_explicit_persist_dir_takes_precedence(
        self, mock_settings: Settings, test_pilot_chroma_dir: Path
    ) -> None:
        store = ChromaVectorStore(
            settings=mock_settings,
            collection_name="seasearch_test_pilot",
            persist_dir=test_pilot_chroma_dir,
        )
        assert store.persist_dir == test_pilot_chroma_dir
        assert store.count_vectors() == 0


# ==============================================================================
# 3. Dry-Run & CLI Bounded Safety Tests
# ==============================================================================


class TestPilotDryRunAndSafetyBounds:
    """Verify dry-run simulation and safety boundaries."""

    def test_dry_run_success_without_inference_or_files(
        self, mock_settings: Settings, test_pilot_db: Path, test_pilot_chroma_dir: Path
    ) -> None:
        plan = execute_pilot_dry_run(
            pilot_db_path=test_pilot_db,
            chroma_dir=test_pilot_chroma_dir,
            collection_name=DEFAULT_PILOT_COLLECTION,
            limit=100,
            batch_size=8,
            settings=mock_settings,
        )

        assert plan.status == "VALIDATED"
        assert plan.eligible_messages_count == 10
        assert plan.limit == 10
        assert plan.expected_dimension == 1024
        assert plan.expected_fingerprint == "1fb1c2f27a239ab3"
        assert len(plan.sample_document_ids) == 5
        assert plan.sample_document_ids[0].startswith("telegram_export:telegram_pilot_v1:")

    def test_reject_excessive_limit(
        self, mock_settings: Settings, test_pilot_db: Path, test_pilot_chroma_dir: Path
    ) -> None:
        with pytest.raises(ValueError, match="Limit must be between 1 and 100"):
            execute_pilot_dry_run(
                pilot_db_path=test_pilot_db,
                chroma_dir=test_pilot_chroma_dir,
                limit=101,
                settings=mock_settings,
            )

    def test_reject_batch_size_outside_safe_range(
        self, mock_settings: Settings, test_pilot_db: Path, test_pilot_chroma_dir: Path
    ) -> None:
        with pytest.raises(ValueError, match="Batch size must be between 1 and 32"):
            execute_pilot_dry_run(
                pilot_db_path=test_pilot_db,
                chroma_dir=test_pilot_chroma_dir,
                batch_size=33,
                settings=mock_settings,
            )
        with pytest.raises(ValueError, match="Batch size must be between 1 and 32"):
            execute_pilot_dry_run(
                pilot_db_path=test_pilot_db,
                chroma_dir=test_pilot_chroma_dir,
                batch_size=0,
                settings=mock_settings,
            )


# ==============================================================================
# 4. Indexing Execution, Idempotency & Reconciliation Tests
# ==============================================================================


class TestPilotIndexingAndReconciliation:
    """Verify indexing execution, idempotency, and reconciliation discrepancy detection."""

    def test_idempotent_indexing_and_reconciliation_audit(
        self, mock_settings: Settings, test_pilot_db: Path, test_pilot_chroma_dir: Path
    ) -> None:
        mock_embedding = MockEmbeddingService(fingerprint="1fb1c2f27a239ab3")
        store = ChromaVectorStore(
            settings=mock_settings,
            collection_name=DEFAULT_PILOT_COLLECTION,
            expected_fingerprint="1fb1c2f27a239ab3",
            persist_dir=test_pilot_chroma_dir,
        )

        res, recon = run_pilot_indexing(
            pilot_db_path=test_pilot_db,
            chroma_dir=test_pilot_chroma_dir,
            collection_name=DEFAULT_PILOT_COLLECTION,
            limit=10,
            batch_size=5,
            dry_run=False,
            embedding_service=mock_embedding,
            vector_store=store,
            settings=mock_settings,
        )

        assert res.records_seen == 10
        assert res.records_inserted == 10
        assert store.count_vectors() == 10
        assert recon is not None
        assert recon.is_synchronized is True
        assert recon.sqlite_total == 10
        assert recon.chroma_total == 10
        assert recon.matched_count == 10
        assert len(recon.missing_in_chroma) == 0
        assert len(recon.orphan_in_chroma) == 0

        # Rerun to test strict idempotency
        res2, recon2 = run_pilot_indexing(
            pilot_db_path=test_pilot_db,
            chroma_dir=test_pilot_chroma_dir,
            collection_name=DEFAULT_PILOT_COLLECTION,
            limit=10,
            batch_size=5,
            dry_run=False,
            embedding_service=mock_embedding,
            vector_store=store,
            settings=mock_settings,
        )

        # All records should be skipped because hash and rowid match
        assert res2.records_inserted == 0
        assert store.count_vectors() == 10
        assert recon2 is not None
        assert recon2.is_synchronized is True

    def test_reconciliation_detects_missing_vector(
        self, mock_settings: Settings, test_pilot_db: Path, test_pilot_chroma_dir: Path
    ) -> None:
        mock_embedding = MockEmbeddingService()
        store = ChromaVectorStore(
            settings=mock_settings,
            collection_name=DEFAULT_PILOT_COLLECTION,
            persist_dir=test_pilot_chroma_dir,
        )

        # Index only 9 of the 10 messages
        run_pilot_indexing(
            pilot_db_path=test_pilot_db,
            chroma_dir=test_pilot_chroma_dir,
            collection_name=DEFAULT_PILOT_COLLECTION,
            limit=9,
            dry_run=False,
            embedding_service=mock_embedding,
            vector_store=store,
            settings=mock_settings,
        )

        conn = get_connection(test_pilot_db)
        recon = audit_pilot_vectors(conn=conn, vector_store=store)
        conn.close()

        assert recon.is_synchronized is False
        assert recon.sqlite_total == 10
        assert recon.chroma_total == 9
        assert len(recon.missing_in_chroma) == 1

    def test_reconciliation_detects_orphan_vector(
        self, mock_settings: Settings, test_pilot_db: Path, test_pilot_chroma_dir: Path
    ) -> None:
        mock_embedding = MockEmbeddingService()
        store = ChromaVectorStore(
            settings=mock_settings,
            collection_name=DEFAULT_PILOT_COLLECTION,
            persist_dir=test_pilot_chroma_dir,
        )

        # Index all 10 messages
        run_pilot_indexing(
            pilot_db_path=test_pilot_db,
            chroma_dir=test_pilot_chroma_dir,
            collection_name=DEFAULT_PILOT_COLLECTION,
            limit=10,
            dry_run=False,
            embedding_service=mock_embedding,
            vector_store=store,
            settings=mock_settings,
        )

        # Insert a rogue orphan vector directly into ChromaDB
        store.upsert_vectors(
            document_ids=["rogue_orphan_doc_id"],
            embeddings=[[0.1] * 1024],
            metadatas=[{"content_hash": "dummy_hash", "fingerprint": "1fb1c2f27a239ab3"}],
        )

        conn = get_connection(test_pilot_db)
        recon = audit_pilot_vectors(conn=conn, vector_store=store)
        conn.close()

        assert recon.is_synchronized is False
        assert recon.sqlite_total == 10
        assert recon.chroma_total == 11
        assert "rogue_orphan_doc_id" in recon.orphan_in_chroma

    def test_reconciliation_detects_fingerprint_mismatch(
        self, mock_settings: Settings, test_pilot_db: Path, test_pilot_chroma_dir: Path
    ) -> None:
        mock_embedding = MockEmbeddingService(fingerprint="wrong_fingerprint_123")
        store = ChromaVectorStore(
            settings=mock_settings,
            collection_name=DEFAULT_PILOT_COLLECTION,
            expected_fingerprint="wrong_fingerprint_123",
            persist_dir=test_pilot_chroma_dir,
        )

        run_pilot_indexing(
            pilot_db_path=test_pilot_db,
            chroma_dir=test_pilot_chroma_dir,
            collection_name=DEFAULT_PILOT_COLLECTION,
            limit=5,
            dry_run=False,
            embedding_service=mock_embedding,
            vector_store=store,
            settings=mock_settings,
        )

        conn = get_connection(test_pilot_db)
        # Reconcile expecting standard fingerprint
        recon = audit_pilot_vectors(
            conn=conn,
            vector_store=store,
            expected_fingerprint="1fb1c2f27a239ab3",
        )
        conn.close()

        assert recon.is_synchronized is False
        assert len(recon.incompatible_vectors) == 5
