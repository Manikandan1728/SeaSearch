"""
SeaSearch — Vector Indexing CLI.

Indexes canonical messages from SQLite into ChromaDB with BGE-M3 embeddings.
Supports resumable batching, progress reporting, dry-run simulation, and limits.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging
from backend.app.embeddings.indexer import VectorIndexer
from backend.app.embeddings.reader import MessageReader
from backend.app.embeddings.service import EmbeddingService
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.storage.checkpoint_repo import CheckpointRepository
from backend.app.storage.database import get_db_context
from backend.app.storage.schema import apply_migrations

logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="SeaSearch BGE-M3 Vector Indexer CLI")
    parser.add_argument("--limit", type=int, default=None, help="Maximum messages to index")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size for embedding and DB reads")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Do not resume from checkpoint")
    parser.set_defaults(resume=True)
    parser.add_argument("--dry-run", action="store_true", help="Simulate indexing without generating embeddings")
    parser.add_argument("--force-reindex", action="store_true", help="Re-embed all messages ignoring existing vectors")
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING)")

    args = parser.parse_args()
    configure_logging(level=args.log_level)
    settings = get_settings()

    print("=" * 65)
    print("SEASEARCH — BGE-M3 VECTOR INDEXING RUNNER")
    print("=" * 65)
    print(f"Collection:     {settings.chroma_collection}")
    print(f"Limit:          {args.limit or 'All messages'}")
    print(f"Batch size:     {args.batch_size or settings.index_batch_size}")
    print(f"Resume:         {args.resume}")
    print(f"Dry run:        {args.dry_run}")
    print(f"Force reindex:  {args.force_reindex}")
    print("=" * 65)

    with get_db_context() as conn:
        apply_migrations(conn)
        reader = MessageReader(conn)
        checkpoint_repo = CheckpointRepository(conn)
        embedding_service = EmbeddingService(settings=settings)
        vector_store = ChromaVectorStore(settings=settings)

        indexer = VectorIndexer(
            reader=reader,
            embedding_service=embedding_service,
            vector_store=vector_store,
            checkpoint_repo=checkpoint_repo,
            settings=settings,
        )

        res = indexer.run_indexing(
            batch_size=args.batch_size,
            limit=args.limit,
            resume=args.resume,
            dry_run=args.dry_run,
            force_reindex=args.force_reindex,
        )

        print("\n" + "=" * 65)
        print("INDEXING RUN SUMMARY")
        print("=" * 65)
        print(f"Records seen:         {res.records_seen}")
        print(f"Records inserted:     {res.records_inserted}")
        print(f"Records updated:      {res.records_updated}")
        print(f"Records skipped:      {res.records_skipped}")
        print(f"Highest rowid:        {res.last_rowid}")
        print(f"Last document ID:     {res.last_document_id}")
        print(f"Duration:             {res.duration_seconds:.2f} s")
        print(f"Throughput:           {res.throughput_msg_per_sec:.2f} messages/sec")
        print(f"Dry run:              {res.dry_run}")
        print(f"Total Chroma vectors: {vector_store.count_vectors()}")
        print("=" * 65)

    return 0


if __name__ == "__main__":
    sys.exit(main())
