"""
SeaSearch — Retrieval Pipeline Latency and Throughput Benchmark.

Measures the isolated and end-to-end latency of each stage:
  1. BM25 FTS5 retrieval latency
  2. Dense query embedding latency (BGE-M3)
  3. ChromaDB vector query latency
  4. Reciprocal Rank Fusion (RRF) latency
  5. SQLite candidate hydration latency
  6. End-to-end Hybrid Search latency
"""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics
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
from backend.app.retrieval.fusion import reciprocal_rank_fusion
from backend.app.retrieval.hybrid import HybridSearchService
from backend.app.retrieval.schemas import SearchMode
from backend.app.retrieval.semantic import SemanticRetrievalAdapter, SemanticSearchService
from backend.app.storage.database import get_db_context
from backend.app.storage.repository import MessageRepository


def percentile(data: list[float], pct: float) -> float:
    if not data:
        return 0.0
    sorted_d = sorted(data)
    idx = int(len(sorted_d) * (pct / 100.0))
    return sorted_d[min(idx, len(sorted_d) - 1)]


def main() -> int:
    parser = argparse.ArgumentParser(description="SeaSearch Retrieval Benchmark")
    parser.add_argument("--iterations", "-n", type=int, default=30, help="Number of benchmark iterations")
    parser.add_argument("--top-k", "-k", type=int, default=10, help="Top-K cutoff for retrieval")
    parser.add_argument("--log-level", default="WARNING", help="Logging level")

    args = parser.parse_args()
    configure_logging(level=args.log_level)
    settings = get_settings()

    test_queries = [
        "Python asynchronous programming asyncio coroutines",
        "FastAPI REST API request validation Pydantic",
        "LoRA and QLoRA fine-tuning LLM consumer GPU",
        "Redis Cluster partitioning strategies hash slots",
        "Kafka vs RabbitMQ event-driven systems trade-offs",
        "Microservices Circuit Breaker pattern Resilience4j",
        "Docker container optimization multi-stage build",
        "PostgreSQL database indexing B-tree performance tuning",
        "Google Developer Student Clubs GDSC Info Session",
        "Rust vs Python data pipelines bottleneck rewrite",
    ]

    print("=" * 80)
    print("SEASEARCH RETRIEVAL COMPONENT BENCHMARK")
    print(f"Iterations: {args.iterations} | Top K: {args.top_k} | Test Queries: {len(test_queries)}")
    print("=" * 80)

    with get_db_context() as conn:
        repo = MessageRepository(conn)
        bm25_adapter = BM25RetrievalAdapter(conn)
        vector_store = ChromaVectorStore(settings=settings)
        embedding_service = EmbeddingService(settings=settings)
        semantic_adapter = SemanticRetrievalAdapter(
            embedding_service=embedding_service,
            vector_store=vector_store,
        )
        semantic_service = SemanticSearchService(
            embedding_service=embedding_service,
            vector_store=vector_store,
            message_repo=repo,
        )
        hybrid_service = HybridSearchService(
            bm25_adapter=bm25_adapter,
            semantic_service=semantic_service,
            message_repo=repo,
        )

        bm25_latencies: list[float] = []
        embed_latencies: list[float] = []
        chroma_latencies: list[float] = []
        fusion_latencies: list[float] = []
        hydrate_latencies: list[float] = []
        e2e_hybrid_latencies: list[float] = []

        print("Executing benchmark runs...")

        for i in range(args.iterations):
            q = test_queries[i % len(test_queries)]

            # 1. BM25 Latency
            t0 = time.perf_counter()
            bm25_cands = bm25_adapter.retrieve(query=q, limit=args.top_k)
            bm25_latencies.append((time.perf_counter() - t0) * 1000.0)

            # 2. Embedding Latency
            t0 = time.perf_counter()
            query_vector = embedding_service.encode_query(q)
            embed_latencies.append((time.perf_counter() - t0) * 1000.0)

            # 3. ChromaDB Latency
            t0 = time.perf_counter()
            _ = vector_store.query_vectors(query_embedding=query_vector, top_k=args.top_k)
            chroma_latencies.append((time.perf_counter() - t0) * 1000.0)

            # 4. RRF Fusion Latency
            sem_cands = semantic_adapter.retrieve(query=q, limit=args.top_k)
            t0 = time.perf_counter()
            fused = reciprocal_rank_fusion([bm25_cands, sem_cands], k=60)
            fusion_latencies.append((time.perf_counter() - t0) * 1000.0)

            # 5. SQLite Hydration Latency
            doc_ids = [c.document_id for c in fused[:args.top_k]]
            t0 = time.perf_counter()
            for did in doc_ids:
                _ = repo.get_by_document_id(did)
            hydrate_latencies.append((time.perf_counter() - t0) * 1000.0)

            # 6. End-to-end Hybrid Search Latency
            t0 = time.perf_counter()
            _ = hybrid_service.search(query=q, mode=SearchMode.HYBRID, top_k=args.top_k, allow_degraded=True)
            e2e_hybrid_latencies.append((time.perf_counter() - t0) * 1000.0)

        # Print Benchmark Results Table
        stages = [
            ("BM25 FTS5 Retrieval", bm25_latencies),
            ("BGE-M3 Query Encoding", embed_latencies),
            ("ChromaDB Vector Retrieval", chroma_latencies),
            ("Reciprocal Rank Fusion", fusion_latencies),
            ("SQLite Message Hydration", hydrate_latencies),
            ("End-to-End Hybrid Search", e2e_hybrid_latencies),
        ]

        print("\n" + "=" * 80)
        print("LATENCY BENCHMARK RESULTS (in milliseconds)")
        print("=" * 80)
        print(f"{'Component / Stage':<28} | {'Mean':<8} | {'Median':<8} | {'P90':<8} | {'P95':<8} | {'P99':<8}")
        print("-" * 80)

        for name, lats in stages:
            mean_v = statistics.mean(lats)
            med_v = statistics.median(lats)
            p90_v = percentile(lats, 90)
            p95_v = percentile(lats, 95)
            p99_v = percentile(lats, 99)
            print(f"{name:<28} | {mean_v:<8.2f} | {med_v:<8.2f} | {p90_v:<8.2f} | {p95_v:<8.2f} | {p99_v:<8.2f}")
        print("=" * 80)

        mean_e2e = statistics.mean(e2e_hybrid_latencies)
        qps = 1000.0 / mean_e2e if mean_e2e > 0 else 0.0
        print(f"End-to-End Hybrid Search Throughput: {qps:.1f} queries/sec (single thread CPU)")
        print("=" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())
