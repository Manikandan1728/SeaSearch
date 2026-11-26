"""
SeaSearch — Text Normalization and Duplicate Fingerprinting.

Provides deterministic, idempotent text normalization routines:
  1. Original text: untouched raw input.
  2. Normalized text: Unicode-normalized, line-ending standardized, whitespace-cleaned.
  3. Duplicate fingerprint: canonical hash for exact-content matching.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

# Regex to collapse multiple consecutive horizontal spaces/tabs without destroying newlines
_HORIZONTAL_WHITESPACE_RE = re.compile(r"[^\S\r\n]+")

# Regex to collapse 3 or more consecutive newlines into 2 (paragraph break)
_CONSECUTIVE_NEWLINES_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """
    Deterministically normalize text for search indexing and display.

    Operations:
      - NFKC Unicode normalization.
      - Line ending standardization (CRLF / CR -> LF).
      - Horizontal whitespace runs collapsed to single space.
      - Excessive blank lines (>= 3) collapsed to double newline.
      - Leading and trailing whitespace stripped.

    Preserves:
      - URLs, email addresses, @mentions, #hashtags.
      - Technical terms (e.g. C++, .NET, Python-3.11).
      - Multilingual characters and punctuation.
    """
    if not text:
        return ""

    # 1. Unicode normalization (compatibility decomposition followed by canonical composition)
    normalized = unicodedata.normalize("NFKC", text)

    # 2. Standardize line endings to LF
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    # 3. Standardize lines: collapse horizontal spaces and strip line edges
    lines = [
        _HORIZONTAL_WHITESPACE_RE.sub(" ", line).strip()
        for line in normalized.split("\n")
    ]
    normalized = "\n".join(lines)

    # 4. Collapse runs of 3+ newlines to max 2 newlines (preserve paragraphs)
    normalized = _CONSECUTIVE_NEWLINES_RE.sub("\n\n", normalized)

    # 5. Trim leading and trailing whitespace
    return normalized.strip()


def compute_content_hash(text: str) -> str:
    """
    Compute a deterministic SHA-256 hexadecimal hash of the normalized text.

    This serves as the exact content identifier stored in the database.
    """
    norm = normalize_text(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def compute_duplicate_fingerprint(text: str) -> str:
    """
    Compute a normalized fingerprint specifically tuned for exact-duplicate detection.

    Case-folded and collapses all whitespace into single spaces to detect
    messages with identical words but differing capitalizations or line breaks.
    """
    norm = normalize_text(text)
    # Case fold and collapse all whitespace to single spaces
    canonical = " ".join(norm.casefold().split())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def is_valid_message_text(text: str, min_chars: int = 2) -> bool:
    """
    Validate that text contains meaningful content beyond purely whitespace.
    """
    if not text:
        return False
    norm = normalize_text(text)
    return len(norm) >= min_chars
