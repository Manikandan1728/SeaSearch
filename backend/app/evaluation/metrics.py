"""
SeaSearch — Information Retrieval Evaluation Metrics.

Implements standard scientific IR evaluation metrics:
  - Precision@K
  - Recall@K
  - HitRate@K (Success@K)
  - Reciprocal Rank (MRR@K)
  - Average Precision (MAP@K)
  - Normalized Discounted Cumulative Gain (nDCG@K)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def precision_at_k(
    retrieved_docs: Sequence[str],
    qrels: Mapping[str, int | float],
    k: int,
    relevance_threshold: int | float = 1,
) -> float:
    """
    Compute Precision@K.

    Fraction of top-K retrieved documents that are relevant.
    """
    if k <= 0:
        return 0.0

    top_k = retrieved_docs[:k]
    if not top_k:
        return 0.0

    relevant_count = sum(
        1 for doc_id in top_k if qrels.get(doc_id, 0) >= relevance_threshold
    )
    return relevant_count / k


def recall_at_k(
    retrieved_docs: Sequence[str],
    qrels: Mapping[str, int | float],
    k: int,
    relevance_threshold: int | float = 1,
) -> float:
    """
    Compute Recall@K.

    Fraction of all known relevant documents that appear in the top-K retrieved documents.
    """
    if k <= 0:
        return 0.0

    total_relevant = sum(
        1 for rel in qrels.values() if rel >= relevance_threshold
    )
    if total_relevant == 0:
        return 0.0

    top_k = retrieved_docs[:k]
    relevant_retrieved = sum(
        1 for doc_id in top_k if qrels.get(doc_id, 0) >= relevance_threshold
    )
    return relevant_retrieved / total_relevant


def hit_rate_at_k(
    retrieved_docs: Sequence[str],
    qrels: Mapping[str, int | float],
    k: int,
    relevance_threshold: int | float = 1,
) -> float:
    """
    Compute HitRate@K (Binary success indicator).

    Returns 1.0 if at least one relevant document is retrieved in top-K, else 0.0.
    """
    if k <= 0:
        return 0.0

    top_k = retrieved_docs[:k]
    for doc_id in top_k:
        if qrels.get(doc_id, 0) >= relevance_threshold:
            return 1.0
    return 0.0


def reciprocal_rank_at_k(
    retrieved_docs: Sequence[str],
    qrels: Mapping[str, int | float],
    k: int,
    relevance_threshold: int | float = 1,
) -> float:
    """
    Compute Reciprocal Rank at cutoff K.

    Returns 1 / rank of the first relevant document in top-K (1-indexed), or 0.0 if none.
    """
    if k <= 0:
        return 0.0

    top_k = retrieved_docs[:k]
    for rank, doc_id in enumerate(top_k, start=1):
        if qrels.get(doc_id, 0) >= relevance_threshold:
            return 1.0 / rank
    return 0.0


def average_precision_at_k(
    retrieved_docs: Sequence[str],
    qrels: Mapping[str, int | float],
    k: int,
    relevance_threshold: int | float = 1,
) -> float:
    """
    Compute Average Precision at cutoff K.

    Sum of Precision@i for each relevant document at rank i, divided by min(total_relevant, k).
    """
    if k <= 0:
        return 0.0

    total_relevant = sum(
        1 for rel in qrels.values() if rel >= relevance_threshold
    )
    if total_relevant == 0:
        return 0.0

    top_k = retrieved_docs[:k]
    running_relevant = 0
    precision_sum = 0.0

    for rank, doc_id in enumerate(top_k, start=1):
        if qrels.get(doc_id, 0) >= relevance_threshold:
            running_relevant += 1
            precision_sum += running_relevant / rank

    denominator = min(total_relevant, k)
    return precision_sum / denominator if denominator > 0 else 0.0


def ndcg_at_k(
    retrieved_docs: Sequence[str],
    qrels: Mapping[str, int | float],
    k: int,
) -> float:
    """
    Compute Normalized Discounted Cumulative Gain at cutoff K (nDCG@K).

    Uses exponential relevance gain: (2^rel - 1) / log2(rank + 1).
    Normalized by the Ideal DCG (IDCG) at cutoff K.
    """
    if k <= 0:
        return 0.0

    top_k = retrieved_docs[:k]
    if not top_k:
        return 0.0

    # Compute DCG@K
    dcg = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        rel = float(qrels.get(doc_id, 0))
        if rel > 0:
            gain = (2.0 ** rel) - 1.0
            discount = math.log2(rank + 1)
            dcg += gain / discount

    # Compute Ideal DCG@K (sort known relevant scores descending)
    all_rels = sorted(
        [float(r) for r in qrels.values() if float(r) > 0],
        reverse=True,
    )
    if not all_rels:
        return 0.0

    ideal_top_k = all_rels[:k]
    idcg = 0.0
    for rank, rel in enumerate(ideal_top_k, start=1):
        gain = (2.0 ** rel) - 1.0
        discount = math.log2(rank + 1)
        idcg += gain / discount

    if idcg == 0.0:
        return 0.0

    return min(1.0, dcg / idcg)


def compute_all_metrics_at_k(
    retrieved_docs: Sequence[str],
    qrels: Mapping[str, int | float],
    k_cutoffs: Sequence[int] = (5, 10, 20),
    relevance_threshold: int | float = 1,
) -> dict[str, float]:
    """
    Compute a dictionary of all standard IR metrics across multiple K cutoffs.
    """
    results: dict[str, float] = {}
    for k in k_cutoffs:
        results[f"P@{k}"] = precision_at_k(retrieved_docs, qrels, k, relevance_threshold)
        results[f"R@{k}"] = recall_at_k(retrieved_docs, qrels, k, relevance_threshold)
        results[f"Hit@{k}"] = hit_rate_at_k(retrieved_docs, qrels, k, relevance_threshold)
        results[f"MRR@{k}"] = reciprocal_rank_at_k(retrieved_docs, qrels, k, relevance_threshold)
        results[f"MAP@{k}"] = average_precision_at_k(retrieved_docs, qrels, k, relevance_threshold)
        results[f"nDCG@{k}"] = ndcg_at_k(retrieved_docs, qrels, k)
    return results
