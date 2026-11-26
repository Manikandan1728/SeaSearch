"""
SeaSearch — Embedding Subsystem Verification Script.

Verifies:
1. Model loading on CPU from local Hugging Face cache.
2. Output embedding vector dimension is 1024.
3. L2 norm of generated vectors is 1.0 (normalized for cosine similarity).
4. ChromaDB persistence directory and collection accessibility.
5. SQLite schema and checkpoint table migrations.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging
from backend.app.embeddings.model import BGE_M3_DIMENSION, BGEModelManager, resolve_model_path
from backend.app.embeddings.service import EmbeddingService
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.storage.database import get_db_context
from backend.app.storage.schema import apply_migrations


def main() -> int:
    configure_logging(level="INFO")
    settings = get_settings()

    print("=" * 60)
    print("SEASEARCH — PHASE 3 EMBEDDING INFRASTRUCTURE VERIFICATION")
    print("=" * 60)
    print(f"Target model: {settings.embedding_model}")
    print(f"Device: {settings.embedding_device}")
    print(f"Chroma directory: {settings.chroma_persist_dir}")
    print(f"Chroma collection: {settings.chroma_collection}")

    # 1. Database schema migration check
    print("\n[1/5] Checking SQLite schema & migrations...")
    with get_db_context() as conn:
        applied = apply_migrations(conn)
        print(f"  Applied {applied} new migrations. Checkpoints table is ready.")

    # 2. Path resolution
    print("\n[2/5] Resolving model cache path...")
    resolved = resolve_model_path(settings.embedding_model, settings.hf_cache_dir)
    print(f"  Resolved path: {resolved}")

    # 3. Model loading
    print("\n[3/5] Testing BGE-M3 model instantiation...")
    manager = BGEModelManager.get_instance()
    t0 = time.perf_counter()
    _ = manager.get_model()
    t_load = time.perf_counter() - t0
    print(f"  Model loaded in {t_load:.2f} seconds.")

    # 4. Single-document & query encoding verification
    print("\n[4/5] Testing embedding generation & normalization...")
    service = EmbeddingService(settings=settings, model_manager=manager)
    test_texts = [
        "SeaSearch provides dense semantic retrieval over Telegram channel messages.",
        "Python and machine learning frameworks for natural language processing.",
    ]

    t0 = time.perf_counter()
    vecs = service.encode_documents(test_texts)
    t_encode = time.perf_counter() - t0

    assert len(vecs) == len(test_texts), f"Expected {len(test_texts)} vectors, got {len(vecs)}"
    for idx, v in enumerate(vecs):
        assert len(v) == BGE_M3_DIMENSION, f"Vector {idx} dimension {len(v)} != {BGE_M3_DIMENSION}"
        norm = math.sqrt(sum(x * x for x in v))
        print(f"  Text {idx + 1} vector dimension: {len(v)}, L2 norm: {norm:.4f}")
        assert abs(norm - 1.0) < 1e-3, f"Vector {idx} is not unit-normalized: norm={norm}"

    q_vec = service.encode_query("semantic search")
    assert len(q_vec) == BGE_M3_DIMENSION
    q_norm = math.sqrt(sum(x * x for x in q_vec))
    print(f"  Query vector dimension: {len(q_vec)}, L2 norm: {q_norm:.4f}")
    assert abs(q_norm - 1.0) < 1e-3, "Query vector is not unit-normalized"
    print(f"  Encoding throughput: {len(test_texts) / t_encode:.2f} texts/sec on CPU.")

    # 5. ChromaDB connection & metadata check
    print("\n[5/5] Testing ChromaDB persistent collection...")
    store = ChromaVectorStore(settings=settings)
    count = store.count_vectors()
    meta = store.collection.metadata
    print(f"  Connected to collection '{store.collection_name}'.")
    print(f"  Current vector count: {count}")
    print(f"  Collection metadata: {meta}")
    assert meta.get("hnsw:space") == "cosine", "ChromaDB distance metric must be cosine"
    assert meta.get("fingerprint") == service.fingerprint, "Fingerprint mismatch in collection"

    print("\n" + "=" * 60)
    print("ALL PHASE 3 VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
