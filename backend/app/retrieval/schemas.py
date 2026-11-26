"""
SeaSearch — Canonical Retrieval and Ranking Schemas.

Defines Pydantic v2 data models for candidate representations, fused results,
duplicate groups, quality scores, and API search responses.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class SearchMode(StrEnum):
    """Supported retrieval execution modes."""

    BM25 = "bm25"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


class RetrievalCandidate(BaseModel):
    """A raw candidate retrieved by an individual retrieval branch."""

    document_id: str = Field(..., description="Canonical document ID.")
    retrieval_source: str = Field(..., description="Branch identifier ('bm25' or 'semantic').")
    rank: int = Field(..., ge=1, description="1-indexed rank within the retrieval branch.")
    raw_score: float = Field(..., description="Branch-native raw score.")
    score_semantics: str = Field(..., description="Explanation of score direction (e.g. 'bm25_ascending_best').")


class ScoredDocument(BaseModel):
    """Fused intermediate candidate combining rank signals before SQLite hydration."""

    document_id: str = Field(..., description="Canonical document ID.")
    fusion_score: float = Field(default=0.0, description="Reciprocal Rank Fusion score.")
    bm25_rank: int | None = Field(default=None, ge=1, description="Rank in BM25 branch if retrieved.")
    semantic_rank: int | None = Field(default=None, ge=1, description="Rank in Semantic branch if retrieved.")
    bm25_raw_score: float | None = Field(default=None, description="Raw BM25 score.")
    semantic_distance: float | None = Field(default=None, description="Cosine distance metric.")
    semantic_similarity: float | None = Field(default=None, description="Cosine similarity score (1 - distance).")
    quality_adjustment: float = Field(default=0.0, description="Score delta from quality adjustments.")
    adjusted_score: float = Field(default=0.0, description="Final score = fusion_score + quality_adjustment.")


class HybridSearchResult(BaseModel):
    """Final hydrated search result returned to caller or API."""

    document_id: str = Field(..., description="Canonical document ID.")
    rank: int = Field(..., ge=1, description="Final 1-indexed rank position.")
    fusion_score: float = Field(..., description="Reciprocal Rank Fusion score.")
    bm25_rank: int | None = Field(default=None, description="Original BM25 rank position.")
    semantic_rank: int | None = Field(default=None, description="Original Semantic rank position.")
    bm25_raw_score: float | None = Field(default=None, description="Raw SQLite BM25 score.")
    semantic_distance: float | None = Field(default=None, description="ChromaDB cosine distance.")
    semantic_similarity: float | None = Field(default=None, description="Cosine similarity in [-1.0, 1.0].")
    quality_adjustment: float = Field(default=0.0, description="Quality adjustment delta.")
    final_score: float = Field(..., description="Final ranking score after adjustments.")
    rerank_score: float | None = Field(default=None, description="Raw cross-encoder logit score.")
    rerank_rank: int | None = Field(default=None, ge=1, description="Rank position after reranking.")
    duplicate_group_size: int = Field(default=1, description="Number of exact duplicates represented.")
    original_text: str = Field(..., description="Original raw message text.")
    channel_title: str | None = Field(default=None, description="Telegram channel display title.")
    channel_username: str | None = Field(default=None, description="Telegram channel username.")
    published_at: datetime = Field(..., description="Message publication timestamp in UTC.")
    source_type: str = Field(..., description="Source type (e.g. telegram_export, synthetic).")
    source_dataset: str = Field(..., description="Source dataset identifier.")
    message_url: str | None = Field(default=None, description="Direct URL to original message.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional message metadata.")


class HybridSearchResponse(BaseModel):
    """Top-level structured search response."""

    query: str = Field(..., description="Normalized search query.")
    mode: str = Field(..., description="Search mode requested by caller.")
    mode_executed: str = Field(..., description="Search mode actually executed.")
    total_candidates: int = Field(default=0, description="Unique candidates retrieved across all branches.")
    returned_count: int = Field(default=0, description="Count of returned results after limits and deduplication.")
    results: list[HybridSearchResult] = Field(default_factory=list, description="Ranked list of results.")
    latency_ms: float = Field(default=0.0, description="End-to-end retrieval latency in milliseconds.")
    index_coverage_status: str = Field(default="operational", description="Health/coverage description of underlying indexes.")
    index_coverage_ratio: float = Field(default=1.0, ge=0.0, le=1.0, description="Fraction of eligible messages indexed in vector store.")
    index_status: str = Field(default="complete", description="Coverage status: 'complete', 'partial', or 'degraded'.")
    reranked: bool = Field(default=False, description="True if cross-encoder reranking was successfully applied.")
    rerank_diagnostics: dict[str, Any] | None = Field(default=None, description="Diagnostic metadata for reranking stage.")
    degraded: bool = Field(default=False, description="True if search degraded from hybrid to a single branch due to outage.")
    degradation_reason: str | None = Field(default=None, description="Reason for degradation if degraded is True.")
    surviving_branch: str | None = Field(default=None, description="Active branch executed if degraded is True.")
