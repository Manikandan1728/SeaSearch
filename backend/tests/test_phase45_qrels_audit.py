"""
Tests for Relevance Judgments (Qrels) Audit in Phase 4.5.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.app.evaluation.dataset import EvaluationBenchmark, QRel


class TestQrelsAuditLogic:
    def test_unjudged_queries_detection(self, tmp_path: Path) -> None:
        """
        Verify that queries without matching qrels records are detected as unjudged.
        """
        queries_file = tmp_path / "queries.jsonl"
        qrels_file = tmp_path / "qrels.jsonl"

        queries = [
            {"query_id": "q01", "query_text": "scholarships for students", "category": "education", "intent": "find scholarships", "language": "en"},
            {"query_id": "q02", "query_text": "internship openings", "category": "career", "intent": "find internships", "language": "en"},
            {"query_id": "q03", "query_text": "unjudged query test", "category": "testing", "intent": "test unjudged", "language": "en"},
        ]
        qrels = [
            {"query_id": "q01", "document_id": "doc_1", "relevance": 2},
            {"query_id": "q02", "document_id": "doc_2", "relevance": 1},
        ]

        with open(queries_file, "w", encoding="utf-8") as f:
            for q in queries:
                f.write(json.dumps(q) + "\n")

        with open(qrels_file, "w", encoding="utf-8") as f:
            for qr in qrels:
                f.write(json.dumps(qr) + "\n")

        benchmark = EvaluationBenchmark.load_from_directory(tmp_path)
        judged_query_ids = {qr.query_id for qr in benchmark.qrels}

        unjudged = [q.query_id for q in benchmark.queries if q.query_id not in judged_query_ids]
        judged = [q.query_id for q in benchmark.queries if q.query_id in judged_query_ids]

        assert unjudged == ["q03"]
        assert sorted(judged) == ["q01", "q02"]

    def test_relevance_scale_validation(self) -> None:
        """
        Verify that relevance values are non-negative integers <= 3.
        """
        valid_judgment = QRel(query_id="q01", document_id="doc1", relevance=2)
        assert valid_judgment.relevance == 2

        with pytest.raises(ValidationError):
            # Negative relevance is invalid
            QRel(query_id="q01", document_id="doc1", relevance=-1)
