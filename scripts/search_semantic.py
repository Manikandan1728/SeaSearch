"""
SeaSearch — Semantic Search CLI.

Executes natural-language semantic queries over the ChromaDB vector index,
hydrates full message records from SQLite, and displays formatted results.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging
from backend.app.embeddings.service import EmbeddingService
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.retrieval.semantic import SemanticSearchService
from backend.app.storage.database import get_db_context
from backend.app.storage.repository import MessageRepository


def main() -> int:
    parser = argparse.ArgumentParser(description="SeaSearch Semantic Search CLI")
    parser.add_argument("--query", "-q", type=str, default="", help="Natural language search query")
    parser.add_argument("--top-k", "-k", type=int, default=5, help="Number of results to retrieve")
    parser.add_argument("--channel-id", type=str, default=None, help="Filter by channel ID")
    parser.add_argument("--log-level", default="WARNING", help="Logging level")

    args = parser.parse_args()
    configure_logging(level=args.log_level)
    settings = get_settings()

    query = args.query.strip()
    if not query:
        query = input("Enter search query: ").strip()
    if not query:
        print("Error: query cannot be empty.")
        return 1

    with get_db_context() as conn:
        repo = MessageRepository(conn)
        vector_store = ChromaVectorStore(settings=settings)
        embedding_service = EmbeddingService(settings=settings)

        service = SemanticSearchService(
            embedding_service=embedding_service,
            vector_store=vector_store,
            message_repo=repo,
        )

        total_vectors = vector_store.count_vectors()
        if total_vectors == 0:
            print(f"Warning: ChromaDB collection '{settings.chroma_collection}' contains 0 vectors.")
            print("Run 'python scripts/index_embeddings.py' first to build the index.")
            return 1

        print("=" * 70)
        print(f"SEASEARCH SEMANTIC RETRIEVAL: '{query}'")
        print(f"Index size: {total_vectors} vectors | Top K: {args.top_k}")
        print("=" * 70)

        t0 = time.perf_counter()
        results = service.search(query=query, top_k=args.top_k, channel_id=args.channel_id)
        elapsed = time.perf_counter() - t0

        if not results:
            print("\nNo matching messages found.")
            return 0

        print(f"\nRetrieved {len(results)} results in {elapsed * 1000:.1f} ms:\n")

        for r in results:
            msg = r.message
            print(f"[{r.rank}] Similarity: {r.similarity:.4f} (Distance: {r.distance:.4f})")
            print(f"    Document ID: {msg.document_id}")
            channel_info = msg.channel_title or msg.channel_username or msg.channel_id
            print(f"    Channel:     {channel_info} | Date: {msg.published_at.strftime('%Y-%m-%d %H:%M:%S UTC')}")
            if msg.message_url:
                print(f"    URL:         {msg.message_url}")
            # Text excerpt
            excerpt = msg.original_text.replace("\n", " ")
            if len(excerpt) > 180:
                excerpt = excerpt[:177] + "..."
            print(f"    Excerpt:     {excerpt}")
            print("-" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
