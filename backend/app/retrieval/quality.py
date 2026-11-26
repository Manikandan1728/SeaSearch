"""
SeaSearch — Conservative Ranking Quality Adjustments.

Applies bounded, explainable score adjustments to penalize extremely low-information
or placeholder messages without penalizing concise technical announcements.
Disabled by default; preserves original fusion scores.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from backend.app.retrieval.schemas import ScoredDocument

logger = logging.getLogger(__name__)

# Pattern detecting isolated bot commands (e.g. /start, /help, /settings)
_COMMAND_PATTERN = re.compile(r"^/[a-zA-Z0-9_]+(?:\s+[a-zA-Z0-9_]+)?$")

# Common low-information conversational fillers and greetings
_FILLER_WORDS = {"ok", "mm", "hmm", "k", "yes", "no", "hi", "hello", "hey", "bye", "test", "done", "thanks", "thx"}

# Pattern detecting technical tokens or identifiers that indicate high information content
_TECHNICAL_INDICATORS = re.compile(
    r"(python|fastapi|pytorch|bge-m3|c\+\+|api|http|https|release|deadline|version|v\d+|\.py|\.rs|bot|builder|github|telethon)",
    re.IGNORECASE,
)

# Pattern detecting pure punctuation or repeated symbols
_PUNCTUATION_ONLY = re.compile(r"^[\W_]+$")


def compute_content_quality_penalty(text: str, query: str = "") -> float:
    """
    Compute explainable cosine similarity delta penalty for low-information text.
    Returns negative float (e.g. -0.12) to penalize, or 0.0 for substantive text.
    Preserves exact keyword match when users intentionally search for commands.
    """
    if not text or not text.strip():
        return -0.20

    cleaned = text.strip()
    q_clean = query.strip().lower() if query else ""

    # Preserve exact command or short identifier queries
    if q_clean:
        if q_clean == cleaned.lower() or q_clean == cleaned.lower().lstrip("/") or ("/" + q_clean) == cleaned.lower():
            return 0.0
        if cleaned.lower() in q_clean.split():
            return 0.0
        if ("command" in q_clean or "கட்டளை" in q_clean or "cmd" in q_clean) and _COMMAND_PATTERN.match(cleaned):
            return 0.0
        if ("command" in q_clean or "கட்டளை" in q_clean or "cmd" in q_clean) and _COMMAND_PATTERN.match(cleaned):
            return 0.0

    # Isolated bot command (/start, /help) without conversational context
    if _COMMAND_PATTERN.match(cleaned):
        return -0.12

    # Pure punctuation or emoji/symbols only
    if _PUNCTUATION_ONLY.match(cleaned):
        return -0.15

    # Ultra-short low-information filler (<= 2 words and in filler set or <= 3 chars)
    words = cleaned.lower().split()
    if len(words) <= 2:
        if any(w in _FILLER_WORDS for w in words) or len(cleaned) <= 3:
            return -0.10

    return 0.0


def compute_quality_adjustment(
    text: str,
    enabled: bool = False,
    query: str = "",
) -> float:
    """
    Compute a conservative, bounded score adjustment delta for a message in RRF.

    Adjustment rules:
    - If disabled: 0.0.
    - If user intentionally queries command/keyword: 0.0.
    - If text is an isolated command (/start, /help): -0.015.
    - If text is pure punctuation or repeated symbols: -0.010.
    - If text is ultra-short (< 3 words) filler without technical terms or URLs: -0.008.
    - Otherwise: 0.0.
    """
    if not enabled or not text or not text.strip():
        return 0.0

    cleaned = text.strip()
    q_clean = query.strip().lower() if query else ""

    if q_clean:
        if q_clean == cleaned.lower() or q_clean == cleaned.lower().lstrip("/") or ("/" + q_clean) == cleaned.lower():
            return 0.0
        if cleaned.lower() in q_clean.split():
            return 0.0
        if ("command" in q_clean or "கட்டளை" in q_clean or "cmd" in q_clean) and _COMMAND_PATTERN.match(cleaned):
            return 0.0

    if _COMMAND_PATTERN.match(cleaned):
        return -0.015

    if _PUNCTUATION_ONLY.match(cleaned):
        return -0.010

    words = cleaned.split()
    if len(words) < 3:
        if _TECHNICAL_INDICATORS.search(cleaned) or any(c.isdigit() for c in cleaned):
            return 0.0
        return -0.008

    return 0.0


def apply_quality_adjustments(
    documents: Sequence[ScoredDocument],
    text_map: dict[str, str],
    enabled: bool = False,
    query: str = "",
) -> list[ScoredDocument]:
    """
    Apply quality score deltas to a list of ScoredDocument items.
    """
    if not enabled or not documents:
        return list(documents)

    updated_docs: list[ScoredDocument] = []
    for doc in documents:
        text = text_map.get(doc.document_id, "")
        delta = compute_quality_adjustment(text, enabled=True, query=query)
        doc.quality_adjustment = delta
        doc.adjusted_score = doc.fusion_score + delta
        updated_docs.append(doc)

    def _sort_key(d: ScoredDocument) -> tuple[float, float, str]:
        return (-d.adjusted_score, -d.fusion_score, d.document_id)

    return sorted(updated_docs, key=_sort_key)
