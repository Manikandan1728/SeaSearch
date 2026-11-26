"""
SeaSearch — Embedding and Vector Search Performance Benchmarks.

Measures:
1. Model loading latency.
2. Inference encoding throughput (messages/sec) across batch sizes on CPU.
3. Query encoding latency.
4. ChromaDB nearest-neighbor query latency.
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
from backend.app.embeddings.model import BGEModelManager
from backend.app.embeddings.service import EmbeddingService
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.storage.database import get_db_context
from backend.app.storage.repository import MessageRepository


def main() -> int:
    parser = argparse.ArgumentParser(description="SeaSearch Embedding Subsystem Benchmark")
    parser.add_argument("--samples", type=int, default=20, help="Number of messages to benchmark")
    args = parser.parse_args()

    configure_logging(level="WARNING")
    settings = get_settings()

    print("=" * 65)
    print("SEASEARCH — PHASE 3 PERFORMANCE BENCHMARKS")
    print("=" * 65)
    print(f"Device: {settings.embedding_device} | Model: {settings.embedding_model}")

    # 1. Measure model loading time
    print("\n[Benchmark 1] Model Initialization Latency:")
    manager = BGEModelManager.get_instance()
    t0 = time.perf_counter()
    manager.get_model()
    t_load = time.perf_counter() - t0
    print(f"  BGE-M3 load time: {t_load:.2f} s")

    # 2. Fetch sample messages from SQLite
    with get_db_context() as conn:
        repo = MessageRepository(conn)
        batch = repo.get_messages_keyset(after_rowid=0, limit=args.samples)
        texts = [m.normalized_text for _, m in batch]

    if not texts:
        print("  Error: No messages found in SQLite to benchmark.")
        return 1

    print(f"\n[Benchmark 2] Dense Embedding Inference Throughput ({len(texts)} samples):")
    service = EmbeddingService(settings=settings, model_manager=manager)

    for bs in [1, 4, 8]:
        settings_copy = settings.model_copy(update={"embedding_batch_size": bs})
        bs_service = EmbeddingService(settings=settings_copy, model_manager=manager)
        t0 = time.perf_counter()
        _ = bs_service.encode_documents(texts)
        elapsed = time.perf_counter() - t0
        throughput = len(texts) / elapsed
        latency_per_doc_ms = (elapsed / len(texts)) * 1000
        print(f"  Batch size {bs:2d}: {elapsed:.2f} s total | {throughput:5.2f} docs/sec | {latency_per_doc_ms:6.1f} ms/doc")

    # 3. Query encoding latency
    print("\n[Benchmark 3] Query Encoding Latency (single query):")
    queries = [
        "Python backend development",
        "internship opportunities and research grants",
        "Telegram channel data indexing",
    ]
    query_times = []
    for q in queries:
        t0 = time.perf_counter()
        _ = service.encode_query(q)
        q_time = (time.perf_counter() - t0) * 1000
        query_times.append(q_time)
        print(f"  Query: '{q[:35]:<35}' -> {q_time:.1f} ms")
    avg_query_ms = sum(query_times) / len(query_times)
    print(f"  Average query encode latency: {avg_query_ms:.1f} ms")

    # 4. ChromaDB retrieval latency
    store = ChromaVectorStore(settings=settings)
    total_vectors = store.count_vectors()
    print(f"\n[Benchmark 4] ChromaDB Nearest-Neighbor Query Latency ({total_vectors} vectors):")
    if total_vectors > 0:
        sample_vec = service.encode_query("machine learning")
        for k in [5, 10, 50]:
            top_k = min(k, total_vectors)
            t0 = time.perf_counter()
            _ = store.query_vectors(query_embedding=sample_vec, top_k=top_k)
            retrieval_ms = (time.perf_counter() - t0) * 1000
            print(f"  Top-{top_k:<2d} retrieval: {retrieval_ms:.2f} ms")
    else:
        print("  ChromaDB collection is empty. Benchmark skipped for retrieval.")

    print("\n" + "=" * 65)
    print("BENCHMARK COMPLETED")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(main())
