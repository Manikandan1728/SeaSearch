"""
SeaSearch — Search Result Deduplication and Collapse.

Groups exact duplicate messages sharing identical content_hash values,
selects the best-ranked representative, tracks duplicate group sizes,
and preserves original source message records in SQLite.
"""

from __future__ import annotations

import logging

from backend.app.retrieval.schemas import HybridSearchResult

logger = logging.getLogger(__name__)


def collapse_duplicate_results(
    results: list[HybridSearchResult],
    content_hash_map: dict[str, str],
    enabled: bool = True,
) -> list[HybridSearchResult]:
    """
    Collapse exact duplicate messages sharing the same content_hash.

    Args:
        results: Ranked list of hydrated HybridSearchResult items.
        content_hash_map: Mapping of document_id -> 64-character content_hash.
        enabled: If False, returns results unmodified.

    Returns:
        Deduplicated list with recalculated consecutive 1-indexed ranks and
        updated duplicate_group_size counts on representatives.
    """
    if not enabled or not results:
        return list(results)

    seen_hashes: dict[str, HybridSearchResult] = {}
    collapsed_list: list[HybridSearchResult] = []

    for item in results:
        c_hash = content_hash_map.get(item.document_id)

        # If no hash available (fallback), treat as unique
        if not c_hash:
            collapsed_list.append(item)
            continue

        if c_hash in seen_hashes:
            # Increment duplicate count on the existing representative
            seen_hashes[c_hash].duplicate_group_size += 1
        else:
            # First occurrence is the best-ranked representative
            seen_hashes[c_hash] = item
            collapsed_list.append(item)

    # Re-assign consecutive rank positions 1..N
    final_results: list[HybridSearchResult] = []
    for rank, item in enumerate(collapsed_list, start=1):
        item.rank = rank
        final_results.append(item)

    return final_results
