"""
SeaSearch — Hybrid Search CLI.

Executes hybrid, lexical (BM25), or semantic vector search queries over the
indexed Telegram message corpus using Reciprocal Rank Fusion (RRF).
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
from backend.app.retrieval.bm25 import BM25RetrievalAdapter
from backend.app.retrieval.hybrid import HybridSearchService
from backend.app.retrieval.schemas import SearchMode
from backend.app.retrieval.semantic import SemanticSearchService
from backend.app.storage.database import get_db_context
from backend.app.storage.repository import MessageRepository


def main() -> int:
    parser = argparse.ArgumentParser(description="SeaSearch Hybrid Search CLI")
    parser.add_argument("--query", "-q", type=str, default="", help="Search query string")
    parser.add_argument(
        "--mode",
        "-m",
        type=str,
        default="hybrid",
        choices=["hybrid", "bm25", "semantic"],
        help="Search mode (default: hybrid)",
    )
    parser.add_argument("--top-k", "-k", type=int, default=10, help="Maximum results to return")
    parser.add_argument("--channel-id", type=str, default=None, help="Filter by channel ID")
    parser.add_argument(
        "--collapse-duplicates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Collapse exact duplicate content hashes (default: True)",
    )
    parser.add_argument(
        "--quality-adjustment",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply conservative quality score adjustments (default: False)",
    )
    parser.add_argument(
        "--allow-degraded",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow single-branch fallback if hybrid branch fails (default: False)",
    )
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply cross-encoder reranking (default: False)",
    )
    parser.add_argument(
        "--rerank-pool-size",
        type=int,
        default=50,
        help="Number of first-stage candidates to rerank (default: 50)",
    )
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

    mode = SearchMode(args.mode)

    with get_db_context() as conn:
        message_repo = MessageRepository(conn)
        bm25_adapter = BM25RetrievalAdapter(conn)
        vector_store = ChromaVectorStore(settings=settings)
        embedding_service = EmbeddingService(settings=settings)

        semantic_service = SemanticSearchService(
            embedding_service=embedding_service,
            vector_store=vector_store,
            message_repo=message_repo,
        )

        hybrid_service = HybridSearchService(
            bm25_adapter=bm25_adapter,
            semantic_service=semantic_service,
            message_repo=message_repo,
        )

        print("=" * 80)
        print(f"SEASEARCH RETRIEVAL: '{query}'")
        print(
            f"Mode: {mode.value.upper()} | Top K: {args.top_k} | "
            f"Rerank: {args.rerank} (pool={args.rerank_pool_size}) | "
            f"Collapse Duplicates: {args.collapse_duplicates} | Quality Adj: {args.quality_adjustment}"
        )
        print("=" * 80)

        t0 = time.perf_counter()
        response = hybrid_service.search(
            query=query,
            mode=mode,
            top_k=args.top_k,
            allow_degraded=args.allow_degraded,
            collapse_duplicates=args.collapse_duplicates,
            quality_adjustment=args.quality_adjustment,
            rerank=args.rerank,
            rerank_pool_size=args.rerank_pool_size,
            channel_id=args.channel_id,
        )
        elapsed = time.perf_counter() - t0

        if not response.results:
            print(f"\nNo matching messages found. (latency: {response.latency_ms:.1f} ms)")
            return 0

        rerank_summary = f", Reranked: {response.reranked}" if args.rerank else ""
        print(
            f"\nRetrieved {response.returned_count} results (from {response.total_candidates} candidates) "
            f"in {elapsed * 1000:.1f} ms (backend latency: {response.latency_ms:.1f} ms) "
            f"| Status: {response.index_status.upper()} (Coverage: {response.index_coverage_ratio * 100:.1f}%, Degraded: {response.degraded}{rerank_summary}):\n"
        )

        for item in response.results:
            bm25_str = str(item.bm25_rank) if item.bm25_rank is not None else "-"
            sem_str = str(item.semantic_rank) if item.semantic_rank is not None else "-"
            dup_str = f" [+{item.duplicate_group_size - 1} dupes]" if item.duplicate_group_size > 1 else ""
            rerank_str = f" | Rerank Score: {item.rerank_score:+.4f}" if item.rerank_score is not None else ""

            print(f"[{item.rank}] Score: {item.final_score:.6f}{rerank_str} | BM25 Rank: {bm25_str} | Semantic Rank: {sem_str}{dup_str}")
            print(f"    Document ID: {item.document_id}")
            channel_info = item.channel_title or item.channel_username or "Unknown Channel"
            pub_date = item.published_at.strftime("%Y-%m-%d %H:%M:%S UTC") if item.published_at else "Unknown"
            print(f"    Channel:     {channel_info} | Date: {pub_date}")
            if item.message_url:
                print(f"    URL:         {item.message_url}")

            excerpt = item.original_text.replace("\n", " ")
            if len(excerpt) > 180:
                excerpt = excerpt[:177] + "..."
            print(f"    Excerpt:     {excerpt}")
            print("-" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())
