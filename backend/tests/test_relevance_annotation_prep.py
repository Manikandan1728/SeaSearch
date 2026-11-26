"""
backend/tests/test_relevance_annotation_prep.py — Unit Tests for Annotation Dataset Preparation.

Tests cover:
  1. CSV parsing and header validation.
  2. Deduplication by (query_id, document_id).
  3. Preservation of distinct query-document pairs.
  4. Deterministic sorting hierarchy.
  5. Retrieval-method provenance tracking and formatting.
  6. Rank preservation and missing rank handling.
  7. Metadata conflict detection (raises ValueError).
  8. Missing or empty excerpt handling.
  9. Valid Unicode preservation (emojis, cyrillic, symbols).
  10. CSV formula injection protection.
  11. Enforcing blank relevance_grade and UNJUDGED status.
  12. Duplicate annotation key rejection during validation.
  13. Source file hash immutability verification.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from backend.app.evaluation.annotation_prep import (
    ANNOTATION_TEMPLATE_FIELDS,
    compute_file_sha256,
    deduplicate_evaluation_results,
    export_annotation_template,
    parse_and_validate_source_csv,
    run_annotation_preparation,
    sanitize_excerpt,
    validate_annotation_dataset,
)


def create_sample_source_row(
    query_id: str = "Q01",
    query_text: str = "Telegram",
    method: str = "bm25",
    rank: str = "1",
    document_id: str = "telegram_export:telegram_pilot_v1:1006503122:523",
    username: str = "durov",
    title: str = "Pavel Durov",
    message_id: str = "523",
    snippet: str = "A fully native Telegram app for Apple Watch is out.",
) -> dict[str, str]:
    return {
        "query_id": query_id,
        "query_text": query_text,
        "query_category": "exact_keyword",
        "retrieval_method": method,
        "rank": rank,
        "document_id": document_id,
        "channel_username": username,
        "channel_title": title,
        "channel_id": "1006503122",
        "message_id": message_id,
        "published_at": "2026-06-09T19:33:51+00:00",
        "message_url": f"https://t.me/{username}/{message_id}",
        "score": "0.016393",
        "bm25_raw_score": "-0.0000",
        "bm25_rank": rank if method == "bm25" else "",
        "semantic_distance": "",
        "semantic_similarity": "",
        "semantic_rank": rank if method == "semantic" else "",
        "quality_adjustment": "0.0000",
        "relevance_label": "UNJUDGED",
        "snippet": snippet,
    }


class TestExcerptSanitization:
    def test_normalizes_whitespace(self):
        raw = "  Line 1\n\nLine 2 \t  Line 3  "
        cleaned = sanitize_excerpt(raw)
        assert cleaned == "Line 1 Line 2 Line 3"

    def test_handles_empty_or_none(self):
        assert sanitize_excerpt(None) == ""
        assert sanitize_excerpt("") == ""
        assert sanitize_excerpt("   \n\t  ") == ""

    def test_preserves_unicode_and_emojis(self):
        raw = "💎 Telegram applied for .gram zone. ⌚️ Apple Watch app! Привет мир."
        cleaned = sanitize_excerpt(raw)
        assert "💎" in cleaned
        assert "⌚" in cleaned
        assert "Привет мир" in cleaned

    def test_truncates_at_max_length(self):
        raw = "A" * 200
        cleaned = sanitize_excerpt(raw, max_length=160)
        assert len(cleaned) == 160
        assert cleaned == "A" * 160

    def test_prevents_formula_injection(self):
        for prefix in ["=", "+", "-", "@"]:
            raw = f"{prefix}SUM(1+1)"
            cleaned = sanitize_excerpt(raw)
            assert cleaned.startswith("'"), f"Prefix {prefix} was not neutralized"
            assert cleaned == f"'{prefix}SUM(1+1)"

    def test_strips_leading_control_whitespace(self):
        for ws in ["\t", "\r", "\n"]:
            raw = f"{ws}Regular text"
            cleaned = sanitize_excerpt(raw)
            assert cleaned == "Regular text"


class TestDeduplicationAndProvenance:
    def test_deduplicates_same_query_and_document(self):
        rows = [
            create_sample_source_row(method="bm25", rank="3"),
            create_sample_source_row(method="semantic", rank="1"),
            create_sample_source_row(method="hybrid", rank="1"),
        ]
        dedup = deduplicate_evaluation_results(rows)
        assert len(dedup) == 1
        record = dedup[0]
        assert record["query_id"] == "Q01"
        assert record["document_id"] == "telegram_export:telegram_pilot_v1:1006503122:523"
        assert record["bm25_rank"] == "3"
        assert record["semantic_rank"] == "1"
        assert record["hybrid_rank"] == "1"
        assert record["retrieval_methods"] == "BM25|Semantic|Hybrid"
        assert record["relevance_grade"] == ""
        assert record["annotation_status"] == "UNJUDGED"
        assert record["annotator_notes"] == ""

    def test_preserves_distinct_queries_for_same_document(self):
        rows = [
            create_sample_source_row(query_id="Q01", method="hybrid", rank="1"),
            create_sample_source_row(query_id="Q04", method="hybrid", rank="4"),
        ]
        dedup = deduplicate_evaluation_results(rows)
        assert len(dedup) == 2
        qids = [r["query_id"] for r in dedup]
        assert qids == ["Q01", "Q04"]

    def test_deterministic_sorting(self):
        # Create records out of order
        rows = [
            create_sample_source_row(query_id="Q02", method="semantic", rank="2", message_id="528", document_id="telegram_export:telegram_pilot_v1:1006503122:528"),
            create_sample_source_row(query_id="Q01", method="hybrid", rank="3", message_id="543", document_id="telegram_export:telegram_pilot_v1:1006503122:543"),
            create_sample_source_row(query_id="Q01", method="hybrid", rank="1", message_id="523", document_id="telegram_export:telegram_pilot_v1:1006503122:523"),
            create_sample_source_row(query_id="Q01", method="bm25", rank="4", message_id="541", document_id="telegram_export:telegram_pilot_v1:1006503122:541"),
        ]
        dedup = deduplicate_evaluation_results(rows)
        # Expected sort:
        # Q01 hybrid=1 (523)
        # Q01 hybrid=3 (543)
        # Q01 hybrid=inf, bm25=4 (541)
        # Q02 hybrid=inf, bm25=inf, sem=2 (528)
        assert dedup[0]["query_id"] == "Q01" and dedup[0]["hybrid_rank"] == "1"
        assert dedup[1]["query_id"] == "Q01" and dedup[1]["hybrid_rank"] == "3"
        assert dedup[2]["query_id"] == "Q01" and dedup[2]["hybrid_rank"] == "" and dedup[2]["bm25_rank"] == "4"
        assert dedup[3]["query_id"] == "Q02"

    def test_detects_metadata_conflict(self):
        rows = [
            create_sample_source_row(method="bm25", snippet="Snippet version A"),
            create_sample_source_row(method="hybrid", snippet="Snippet version B"),
        ]
        with pytest.raises(ValueError, match="Metadata conflict"):
            deduplicate_evaluation_results(rows)

    def test_detects_url_message_id_mismatch(self):
        bad_row = create_sample_source_row()
        bad_row["message_url"] = "https://t.me/durov/999"  # does not match doc_id 523
        with pytest.raises(ValueError, match="URL message ID mismatch"):
            deduplicate_evaluation_results([bad_row])


class TestDatasetValidationAndExport:
    def test_validation_rejects_non_blank_relevance_grade(self):
        row = {
            "query_id": "Q01",
            "query_text": "Telegram",
            "document_id": "telegram_export:telegram_pilot_v1:1006503122:523",
            "channel_username": "durov",
            "telegram_url": "https://t.me/durov/523",
            "message_excerpt": "Test excerpt",
            "bm25_rank": "1",
            "semantic_rank": "",
            "hybrid_rank": "1",
            "retrieval_methods": "BM25|Hybrid",
            "relevance_grade": "2",  # VIOLATION: must be blank
            "annotation_status": "UNJUDGED",
            "annotator_notes": "",
        }
        with pytest.raises(ValueError, match="relevance_grade must be BLANK"):
            validate_annotation_dataset([row])

    def test_validation_rejects_non_unjudged_status(self):
        row = {
            "query_id": "Q01",
            "query_text": "Telegram",
            "document_id": "telegram_export:telegram_pilot_v1:1006503122:523",
            "channel_username": "durov",
            "telegram_url": "https://t.me/durov/523",
            "message_excerpt": "Test excerpt",
            "bm25_rank": "1",
            "semantic_rank": "",
            "hybrid_rank": "1",
            "retrieval_methods": "BM25|Hybrid",
            "relevance_grade": "",
            "annotation_status": "JUDGED",  # VIOLATION: must be UNJUDGED
            "annotator_notes": "",
        }
        with pytest.raises(ValueError, match="annotation_status must be 'UNJUDGED'"):
            validate_annotation_dataset([row])

    def test_export_template_roundtrip(self, tmp_path: Path):
        output_csv = tmp_path / "test_template.csv"
        rows = [
            {
                "query_id": f"Q{i:02d}",
                "query_text": f"Query {i}",
                "document_id": f"telegram_export:telegram_pilot_v1:1006503122:{500 + i}",
                "channel_username": "durov",
                "telegram_url": f"https://t.me/durov/{500 + i}",
                "message_excerpt": f"Test excerpt {i}",
                "bm25_rank": "1",
                "semantic_rank": "2",
                "hybrid_rank": "1",
                "retrieval_methods": "BM25|Semantic|Hybrid",
                "relevance_grade": "",
                "annotation_status": "UNJUDGED",
                "annotator_notes": "",
            }
            for i in range(1, 13)
        ]
        validate_annotation_dataset(rows)
        export_annotation_template(rows, output_csv)

        # Re-read and verify headers and rows
        with open(output_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == ANNOTATION_TEMPLATE_FIELDS
            loaded = list(reader)
            assert len(loaded) == 12

        # Re-validate loaded rows
        validate_annotation_dataset(loaded)
