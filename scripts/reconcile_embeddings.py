"""
SeaSearch — ChromaDB and SQLite Reconciliation CLI.

Audits and resolves discrepancies between SQLite message corpus and ChromaDB vectors.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging
from backend.app.embeddings.reconciliation import ReconciliationService
from backend.app.embeddings.service import EmbeddingService
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.storage.database import get_db_context
from backend.app.storage.repository import MessageRepository


def main() -> int:
    parser = argparse.ArgumentParser(description="SeaSearch Vector Store Reconciliation CLI")
    parser.add_argument("--apply", action="store_true", help="Apply fixes (delete orphans, re-index missing/stale)")
    parser.add_argument("--no-delete-orphans", dest="delete_orphans", action="store_false", help="Keep orphan vectors")
    parser.set_defaults(delete_orphans=True)
    parser.add_argument("--log-level", default="INFO", help="Logging level")

    args = parser.parse_args()
    configure_logging(level=args.log_level)
    settings = get_settings()

    print("=" * 65)
    print("SEASEARCH — VECTOR STORE RECONCILIATION AUDIT")
    print("=" * 65)

    with get_db_context() as conn:
        repo = MessageRepository(conn)
        vector_store = ChromaVectorStore(settings=settings)
        embedding_service = EmbeddingService(settings=settings)

        service = ReconciliationService(
            message_repo=repo,
            vector_store=vector_store,
            embedding_service=embedding_service,
        )

        audit = service.audit()
        print(f"SQLite active messages:       {audit.sqlite_total}")
        print(f"ChromaDB total vectors:       {audit.chroma_total}")
        print(f"Synchronized & matched:       {audit.matched_count}")
        print(f"Missing in ChromaDB:          {len(audit.missing_in_chroma)}")
        print(f"Stale in ChromaDB:            {len(audit.stale_in_chroma)}")
        print(f"Orphan in ChromaDB:           {len(audit.orphan_in_chroma)}")
        print(f"Incompatible vectors:         {len(audit.incompatible_vectors)}")
        print(f"Is 100% Synchronized:         {audit.is_synchronized}")
        print("=" * 65)

        if not audit.is_synchronized:
            if args.apply:
                print("\nApplying reconciliation fixes...")
                summary = service.reconcile(
                    report=audit,
                    delete_orphans=args.delete_orphans,
                    sync_missing_and_stale=True,
                )
                print(f"  Orphans deleted:            {summary.orphans_deleted}")
                print(f"  Missing indexed:            {summary.missing_indexed}")
                print(f"  Stale reindexed:            {summary.stale_reindexed}")
                print(f"  Final synchronized status:  {summary.final_is_synchronized}")
            else:
                print("\nReconciliation discrepancies detected. Run with '--apply' to synchronize.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
