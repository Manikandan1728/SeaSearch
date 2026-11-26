"""SeaSearch dense embedding and vector storage infrastructure."""

from backend.app.embeddings.base import EmbeddingProfile, IEmbeddingProvider
from backend.app.embeddings.bge_m3 import BgeM3EmbeddingProvider
from backend.app.embeddings.fake import DeterministicFakeEmbeddingProvider
from backend.app.embeddings.fingerprint import EmbeddingConfig, compute_embedding_fingerprint
from backend.app.embeddings.indexer import IndexingResult, VectorIndexer
from backend.app.embeddings.model import BGE_M3_DIMENSION, BGEModelManager, resolve_model_path
from backend.app.embeddings.reader import MessageReader
from backend.app.embeddings.reconciliation import (
    ReconciliationReport,
    ReconciliationService,
    ReconciliationSummary,
)
from backend.app.embeddings.service import EmbeddingService, EmbeddingServiceProtocol
from backend.app.embeddings.vector_store import (
    ChromaVectorStore,
    IncompatibleIndexError,
    VectorQueryResult,
)

__all__ = [
    "BGE_M3_DIMENSION",
    "BGEModelManager",
    "BgeM3EmbeddingProvider",
    "ChromaVectorStore",
    "DeterministicFakeEmbeddingProvider",
    "EmbeddingConfig",
    "EmbeddingProfile",
    "EmbeddingService",
    "EmbeddingServiceProtocol",
    "IEmbeddingProvider",
    "IncompatibleIndexError",
    "IndexingResult",
    "MessageReader",
    "ReconciliationReport",
    "ReconciliationService",
    "ReconciliationSummary",
    "VectorIndexer",
    "VectorQueryResult",
    "compute_embedding_fingerprint",
    "resolve_model_path",
]
