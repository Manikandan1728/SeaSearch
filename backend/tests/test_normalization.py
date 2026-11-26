"""
backend/tests/test_normalization.py — Tests for text normalization and deduplication hashing.
"""

from __future__ import annotations

from backend.app.ingestion.normalization import (
    compute_content_hash,
    compute_duplicate_fingerprint,
    is_valid_message_text,
    normalize_text,
)


class TestTextNormalization:
    def test_whitespace_and_newlines_normalized(self) -> None:
        raw = "  Hello   world!  \r\n\r\n\r\n\r\nNew paragraph   here.  "
        norm = normalize_text(raw)
        assert norm == "Hello world!\n\nNew paragraph here."

    def test_unicode_nfkc_normalized(self) -> None:
        # Fullwidth Latin letters vs standard Latin
        raw = "Ｐｙｔｈｏｎ"
        norm = normalize_text(raw)
        assert norm == "Python"

    def test_normalization_is_idempotent(self) -> None:
        raw = "Specialized #tag at https://example.com/api?q=1 with C++ & Python-3.11."
        first = normalize_text(raw)
        second = normalize_text(first)
        assert first == second

    def test_punctuation_and_urls_preserved(self) -> None:
        raw = "Contact info@example.org or visit https://fastapi.tiangolo.com/v1?ref=test"
        norm = normalize_text(raw)
        assert "https://fastapi.tiangolo.com/v1?ref=test" in norm
        assert "info@example.org" in norm

    def test_empty_detection(self) -> None:
        assert not is_valid_message_text("")
        assert not is_valid_message_text("   \n\t  ")
        assert not is_valid_message_text("a", min_chars=2)
        assert is_valid_message_text("OK")


class TestContentHashing:
    def test_content_hash_deterministic(self) -> None:
        text = "Search engine message indexing test."
        hash1 = compute_content_hash(text)
        hash2 = compute_content_hash(text)
        assert hash1 == hash2
        assert len(hash1) == 64

    def test_whitespace_differences_yield_same_hash(self) -> None:
        text1 = "Python developer internship in Bangalore"
        text2 = "  Python   developer   internship   in   Bangalore  \n"
        assert compute_content_hash(text1) == compute_content_hash(text2)

    def test_fingerprint_case_insensitivity(self) -> None:
        text1 = "Python Developer Internship"
        text2 = "python developer internship"
        # duplicate fingerprint is case folded
        fp1 = compute_duplicate_fingerprint(text1)
        fp2 = compute_duplicate_fingerprint(text2)
        assert fp1 == fp2
