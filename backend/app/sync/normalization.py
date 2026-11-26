"""
backend/app/sync/normalization.py — Message Text Normalization & Deterministic Content Hashing.

Transforms raw Telegram text and captions into clean, standardized strings for indexing,
and generates deterministic SHA-256 content hashes to detect duplicate or unmodified messages.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import re
import unicodedata

# Regex for non-printable control characters excluding common whitespace (\n, \r, \t)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\ufeff]")

# Regex to collapse multiple horizontal spaces while preserving line breaks
_HORIZONTAL_SPACES_RE = re.compile(r"[^\S\r\n]+")

# Regex to collapse 3+ consecutive newlines down to 2 (paragraph break)
_CONSECUTIVE_NEWLINES_RE = re.compile(r"\n{3,}")


def normalize_message(text: str | None, caption: str | None = None) -> str:
    """
    Combine and normalize message body and optional caption into clean search text.

    Steps:
    1. Merge text and caption cleanly.
    2. Apply Unicode NFKC normalization.
    3. Strip zero-width and invisible control characters.
    4. Collapse excess horizontal whitespace and excess blank lines.
    5. Strip leading and trailing whitespace.
    """
    parts: list[str] = []
    if text and text.strip():
        parts.append(text.strip())
    if caption and caption.strip():
        parts.append(caption.strip())

    if not parts:
        return ""

    raw_combined = "\n\n".join(parts)

    # Unicode NFKC normalization (composes compatibility characters and canonical equivalents)
    normalized = unicodedata.normalize("NFKC", raw_combined)

    # Strip control and invisible characters
    cleaned = _CONTROL_CHAR_RE.sub("", normalized)

    # Normalize horizontal whitespace
    cleaned = _HORIZONTAL_SPACES_RE.sub(" ", cleaned)

    # Collapse excess newlines to at most 2
    cleaned = _CONSECUTIVE_NEWLINES_RE.sub("\n\n", cleaned)

    return cleaned.strip()


def compute_content_hash(
    text: str | None,
    caption: str | None = None,
    sender_id: int | None = None,
    message_date: datetime | None = None,
) -> str:
    """
    Generate a deterministic SHA-256 hash representing message content identity.
    Used for duplicate detection and idempotent synchronization.
    """
    normalized = normalize_message(text, caption)
    date_str = message_date.isoformat() if message_date else ""
    sender_str = str(sender_id) if sender_id is not None else ""

    payload = f"{normalized}|{sender_str}|{date_str}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
