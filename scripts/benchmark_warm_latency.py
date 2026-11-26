"""
SeaSearch — Warm Search Latency Benchmark.

Measures end-to-end warm retrieval latency across four search configurations:
1. BM25 (SQLite FTS5 lexical)
2. Semantic (BGE-M3 dense embedding + ChromaDB cosine search)
3. Hybrid (Reciprocal Rank Fusion of BM25 + Semantic)
4. Hybrid + Rerank (Hybrid RRF + MiniLM Cross-Encoder reranking)

Provides statistical latency percentiles (mean, median, p95, min, max)
and process memory (RSS) after warmup.
"""

from __future__ import annotations

from pathlib import Path
import statistics
import sys
import time

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import psutil

from backend.app.core.config import get_settings
from backend.app.embeddings.service import EmbeddingService
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.retrieval.bm25 import BM25RetrievalAdapter
from backend.app.retrieval.hybrid import HybridSearchService
from backend.app.retrieval.reranking.service import CrossEncoderReranker
from backend.app.retrieval.schemas import SearchMode
from backend.app.storage.database import get_db_context
from backend.app.storage.repository import MessageRepository


def get_rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def main() -> int:
    print("=" * 80)
    print("SEASEARCH — END-TO-END WARM RETRIEVAL LATENCY BENCHMARK")
    print("Corpus: 10,000 active Telegram messages")
    print("Hardware: CPU inference")
    print("=" * 80)

    settings = get_settings()

    test_queries = [
        "LoRA and QLoRA fine-tuning LLM consumer GPU",
        "Junior Data Scientist freshers AI analytics",
        "Summer Internship AI Computer Vision research lab",
        "Computer Science Learning Roadmap Operating Systems Networking",
        "Google Developer Student Clubs GDSC Info Session",
        "Rust vs Python data pipelines bottleneck rewrite",
        "Adobe Women-in-Technology Scholarship female students",
        "migrated Redis Cluster partitioning strategies hash slots",
        "microservices Circuit Breaker pattern Resilience4j",
        "Kafka vs RabbitMQ event-driven systems trade-offs",
    ]

    with get_db_context() as conn:
        message_repo = MessageRepository(conn)
        bm25_adapter = BM25RetrievalAdapter(conn)
        vector_store = ChromaVectorStore(settings=settings)
        embedding_service = EmbeddingService(settings=settings)
        from backend.app.retrieval.semantic import SemanticSearchService

        semantic_service = SemanticSearchService(
            embedding_service=embedding_service,
            vector_store=vector_store,
            message_repo=message_repo,
        )
        reranker = CrossEncoderReranker(settings=settings)
        hybrid_service = HybridSearchService(
            bm25_adapter=bm25_adapter,
            semantic_service=semantic_service,
            message_repo=message_repo,
            reranker=reranker,
        )

        # 1. Warmup phase
        print("\nWarming up models and database connections...")
        warmup_q = "system design architecture microservices"
        _ = hybrid_service.search(query=warmup_q, mode=SearchMode.BM25, top_k=10)
        _ = hybrid_service.search(query=warmup_q, mode=SearchMode.SEMANTIC, top_k=10)
        _ = hybrid_service.search(query=warmup_q, mode=SearchMode.HYBRID, top_k=10)
        _ = hybrid_service.search(query=warmup_q, mode=SearchMode.HYBRID, top_k=10, rerank=True, rerank_pool_size=20)
        print("Warmup complete. All model weights and indices cached in memory.")
        print(f"Warm Process RSS: {get_rss_mb():.2f} MB")

        # 2. Benchmarking configurations
        configs = [
            ("BM25 (Lexical)", SearchMode.BM25, False, None),
            ("BGE-M3 (Semantic)", SearchMode.SEMANTIC, False, None),
            ("Hybrid (RRF)", SearchMode.HYBRID, False, None),
            ("Hybrid + Rerank (N=20)", SearchMode.HYBRID, True, 20),
            ("Hybrid + Rerank (N=50)", SearchMode.HYBRID, True, 50),
        ]

        print("\n" + "=" * 90)
        print(f"{'Retrieval Method':<24} | {'Mean (ms)':<10} | {'Median (ms)':<12} | {'P95 (ms)':<10} | {'Min (ms)':<9} | {'Max (ms)':<9}")
        print("-" * 90)

        benchmark_summary = []

        for name, mode, is_rerank, pool_size in configs:
            latencies = []
            for query in test_queries:
                # 3 iterations per query for stable statistics
                for _ in range(3):
                    t0 = time.perf_counter()
                    _ = hybrid_service.search(
                        query=query,
                        mode=mode,
                        top_k=10,
                        collapse_duplicates=True,
                        rerank=is_rerank,
                        rerank_pool_size=pool_size,
                    )
                    lat = (time.perf_counter() - t0) * 1000.0
                    latencies.append(lat)

            mean_lat = statistics.mean(latencies)
            med_lat = statistics.median(latencies)
            p95_lat = sorted(latencies)[int(len(latencies) * 0.95)]
            min_lat = min(latencies)
            max_lat = max(latencies)

            benchmark_summary.append({
                "method": name,
                "mean_ms": mean_lat,
                "median_ms": med_lat,
                "p95_ms": p95_lat,
                "min_ms": min_lat,
                "max_ms": max_lat,
            })

            print(
                f"{name:<24} | {mean_lat:<10.1f} | {med_lat:<12.1f} | {p95_lat:<10.1f} | {min_lat:<9.1f} | {max_lat:<9.1f}"
            )

        print("=" * 90)
        final_rss = get_rss_mb()
        print(f"Final Process RSS: {final_rss:.2f} MB")
        print("Warm latency benchmark finished successfully.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
