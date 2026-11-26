"""
SeaSearch — Cross-Encoder Reranking Schemas.

Defines candidate structures, scoring outputs, and diagnostic metadata
for the second-stage reranking pipeline.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class RerankCandidate(BaseModel):
    """Candidate representation fed into the cross-encoder."""

    document_id: str = Field(description="Canonical document identifier.")
    text: str = Field(description="Normalized message text for scoring.")
    original_rank: int = Field(description="First-stage rank (RRF or single-branch).")
    fusion_score: float = Field(description="First-stage retrieval or fusion score.")


class RerankResult(BaseModel):
    """Scored result from cross-encoder inference."""

    document_id: str = Field(description="Canonical document identifier.")
    rerank_score: float = Field(description="Raw cross-encoder scalar logit score.")
    rerank_rank: int = Field(description="Rank position after reranking (1-indexed).")
    original_rank: int = Field(description="Original first-stage rank position.")


class RerankDiagnostics(BaseModel):
    """Execution telemetry and fallback tracking for the reranker."""

    rerank_enabled: bool = Field(default=False, description="Whether reranking was requested.")
    reranked: bool = Field(default=False, description="Whether cross-encoder reranking was successfully executed.")
    model_name: str = Field(default="", description="Identifier of the cross-encoder model used.")
    pool_size: int = Field(default=0, description="Number of candidates submitted to the reranker.")
    scored_count: int = Field(default=0, description="Number of candidates successfully scored.")
    latency_ms: float = Field(default=0.0, description="Elapsed time for the reranking stage in milliseconds.")
    fallback_used: bool = Field(default=False, description="True if an error caused fallback to first-stage ranking.")
    fallback_reason: str | None = Field(default=None, description="Error details if fallback occurred.")
