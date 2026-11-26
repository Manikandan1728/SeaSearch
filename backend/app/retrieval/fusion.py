"""
SeaSearch — Reciprocal Rank Fusion (RRF) Implementation.

Merges ranked candidate lists from disparate retrieval branches (e.g. lexical BM25
and dense semantic vectors) using the standard Reciprocal Rank Fusion formula:
    RRF(d) = sum_m [ w_m / (k + rank_m(d)) ]

Provides deterministic tie-breaking and supports configurable fusion constants.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

from backend.app.retrieval.schemas import RetrievalCandidate, ScoredDocument

logger = logging.getLogger(__name__)

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    candidate_lists: Sequence[Sequence[RetrievalCandidate]],
    k: int = DEFAULT_RRF_K,
    weights: Mapping[str, float] | Sequence[float] | None = None,
) -> list[ScoredDocument]:
    """
    Apply Reciprocal Rank Fusion across multiple ranked candidate lists.

    Args:
        candidate_lists: Sequence of candidate lists from different branches.
        k: Smoothing constant (default 60).
        weights: Optional mapping of branch name to weight or sequence of branch weights.

    Returns:
        List of ScoredDocument instances sorted by fusion_score descending,
        with deterministic tie-breaking.
    """
    if k <= 0:
        raise ValueError(f"RRF smoothing constant k must be positive, got {k}")

    branch_weight_map: Mapping[str, float] = weights if isinstance(weights, Mapping) else {}
    list_weight_seq: Sequence[float] = weights if isinstance(weights, Sequence) and not isinstance(weights, (str, bytes)) else []

    documents: dict[str, ScoredDocument] = {}

    for branch_idx, branch_candidates in enumerate(candidate_lists):
        seen_in_branch: set[str] = set()

        # Sort candidates by rank ascending so best rank is processed first
        sorted_branch = sorted(branch_candidates, key=lambda c: c.rank)

        branch_weight = 1.0
        if branch_idx < len(list_weight_seq):
            branch_weight = list_weight_seq[branch_idx]

        for c in sorted_branch:
            # Prevent duplicate contributions from the same branch
            if c.document_id in seen_in_branch:
                continue
            seen_in_branch.add(c.document_id)

            weight = branch_weight
            if c.retrieval_source in branch_weight_map:
                weight = branch_weight_map[c.retrieval_source]

            score_contrib = weight / (k + c.rank)

            if c.document_id not in documents:
                documents[c.document_id] = ScoredDocument(
                    document_id=c.document_id,
                    fusion_score=0.0,
                    adjusted_score=0.0,
                )

            doc = documents[c.document_id]
            doc.fusion_score += score_contrib
            doc.adjusted_score = doc.fusion_score

            # Record branch-specific telemetry
            if c.retrieval_source == "bm25":
                doc.bm25_rank = c.rank
                doc.bm25_raw_score = c.raw_score
            elif c.retrieval_source == "semantic":
                doc.semantic_rank = c.rank
                doc.semantic_distance = c.raw_score
                # Cosine similarity in [-1, 1] is 1 - distance
                doc.semantic_similarity = max(-1.0, min(1.0, 1.0 - c.raw_score))

    # Deterministic tie-breaking:
    # 1. Higher fusion score (-fusion_score)
    # 2. Better best-branch rank
    # 3. Stable alphabetical ordering on document_id
    def _sort_key(doc: ScoredDocument) -> tuple[float, int, str]:
        best_rank = 999999
        if doc.bm25_rank is not None:
            best_rank = min(best_rank, doc.bm25_rank)
        if doc.semantic_rank is not None:
            best_rank = min(best_rank, doc.semantic_rank)
        return (-doc.fusion_score, best_rank, doc.document_id)

    fused = sorted(documents.values(), key=_sort_key)
    return fused
