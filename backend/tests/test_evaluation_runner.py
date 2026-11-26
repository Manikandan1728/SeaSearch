"""
Tests for Evaluation Runner and Report Generation.
"""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime
from unittest.mock import MagicMock

from backend.app.evaluation.dataset import EvaluationBenchmark, EvaluationQuery, QRel
from backend.app.evaluation.report import format_markdown_report, save_evaluation_report
from backend.app.evaluation.runner import EvaluationRunner
from backend.app.retrieval.schemas import HybridSearchResponse, HybridSearchResult, SearchMode


def _mock_doc(doc_id: str) -> HybridSearchResult:
    return HybridSearchResult(
        document_id=doc_id,
        rank=1,
        fusion_score=0.03,
        final_score=0.03,
        original_text="text",
        published_at=datetime.now(UTC),
        source_type="test",
        source_dataset="test",
    )


class TestEvaluationBenchmark:
    def test_save_and_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            queries = [
                EvaluationQuery(query_id="q1", query_text="python async", category="code"),
                EvaluationQuery(query_id="q2", query_text="fastapi", category="web"),
            ]
            qrels = [
                QRel(query_id="q1", document_id="doc1", relevance=3),
                QRel(query_id="q2", document_id="doc2", relevance=2),
            ]
            bench = EvaluationBenchmark(queries=queries, qrels=qrels)
            bench.save_to_directory(tmp_dir)

            loaded = EvaluationBenchmark.load_from_directory(tmp_dir)
            assert len(loaded.queries) == 2
            assert len(loaded.qrels) == 2
            assert loaded.queries[0].query_id == "q1"
            assert loaded.get_qrels_for_query("q1") == {"doc1": 3}


class TestEvaluationRunner:
    def test_runner_evaluates_mode(self) -> None:
        mock_service = MagicMock()
        mock_service.search.return_value = HybridSearchResponse(
            query="python async",
            mode="bm25",
            mode_executed="bm25",
            total_candidates=1,
            returned_count=1,
            latency_ms=10.0,
            results=[_mock_doc("doc1")],
            index_coverage_status="operational",
            degraded=False,
        )

        benchmark = EvaluationBenchmark(
            queries=[EvaluationQuery(query_id="q1", query_text="python async")],
            qrels=[QRel(query_id="q1", document_id="doc1", relevance=3)],
        )

        runner = EvaluationRunner(
            search_service=mock_service,
            benchmark=benchmark,
            cutoffs=(5, 10),
            relevance_threshold=1,
        )

        summary = runner.evaluate_mode(SearchMode.BM25, top_k=5)
        assert summary.mode == SearchMode.BM25
        assert summary.total_queries == 1
        assert summary.mean_metrics["P@5"] == 0.2  # 1 relevant in top 5 -> 1/5 = 0.2
        assert summary.mean_metrics["Hit@5"] == 1.0
        assert summary.mean_metrics["MRR@5"] == 1.0
        assert summary.mean_metrics["nDCG@5"] == 1.0

    def test_comparative_benchmark_and_reporting(self) -> None:
        mock_service = MagicMock()
        mock_service.search.return_value = HybridSearchResponse(
            query="test",
            mode="hybrid",
            mode_executed="hybrid",
            total_candidates=1,
            returned_count=1,
            latency_ms=15.0,
            results=[_mock_doc("doc1")],
            index_coverage_status="operational",
            degraded=False,
        )

        benchmark = EvaluationBenchmark(
            queries=[EvaluationQuery(query_id="q1", query_text="test")],
            qrels=[QRel(query_id="q1", document_id="doc1", relevance=3)],
        )

        runner = EvaluationRunner(search_service=mock_service, benchmark=benchmark)
        report = runner.run_comparative_benchmark(modes=[SearchMode.HYBRID])

        assert len(report.modes_evaluated) == 1
        md_text = format_markdown_report(report)
        assert "# SeaSearch Retrieval Relevance Evaluation Report" in md_text
        assert "| **HYBRID** |" in md_text

        with tempfile.TemporaryDirectory() as tmp_dir:
            md_path, json_path = save_evaluation_report(report, tmp_dir)
            assert md_path.exists()
            assert json_path.exists()
