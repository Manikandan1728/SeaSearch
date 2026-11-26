"""
SeaSearch — Evaluation Runner.

Executes benchmark query sets across retrieval configurations (BM25, Semantic, Hybrid RRF)
and calculates comparative relevance metrics and latency statistics.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections.abc import Sequence

from pydantic import BaseModel, Field

from backend.app.evaluation.dataset import EvaluationBenchmark
from backend.app.evaluation.metrics import compute_all_metrics_at_k
from backend.app.retrieval.hybrid import HybridSearchService
from backend.app.retrieval.schemas import SearchMode

logger = logging.getLogger(__name__)


class QueryEvaluationResult(BaseModel):
    """Evaluation result for an individual query under a specific search mode."""

    query_id: str
    query_text: str
    category: str
    mode: str
    is_judged: bool = True
    retrieved_count: int
    latency_ms: float
    metrics: dict[str, float]
    top_retrieved_doc_ids: list[str]


class ModeEvaluationSummary(BaseModel):
    """Aggregated evaluation metrics for a search mode across benchmark queries."""

    mode: str
    total_queries: int
    judged_queries_count: int = 0
    unjudged_queries_count: int = 0
    average_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float
    judged_mean_metrics: dict[str, float] = Field(default_factory=dict)
    mean_metrics: dict[str, float] = Field(default_factory=dict)
    per_query_results: list[QueryEvaluationResult] = Field(default_factory=list)


class BenchmarkEvaluationReport(BaseModel):
    """Full comparative evaluation report across multiple retrieval modes."""

    benchmark_name: str = "SeaSearch Retrieval Benchmark"
    timestamp: float = Field(default_factory=time.time)
    modes_evaluated: list[ModeEvaluationSummary] = Field(default_factory=list)


class EvaluationRunner:
    """Orchestrates running benchmark queries against HybridSearchService."""

    def __init__(
        self,
        search_service: HybridSearchService,
        benchmark: EvaluationBenchmark,
        cutoffs: Sequence[int] = (5, 10, 20, 50),
        relevance_threshold: int = 1,
    ) -> None:
        self.search_service = search_service
        self.benchmark = benchmark
        self.cutoffs = cutoffs
        self.relevance_threshold = relevance_threshold

    def evaluate_mode(
        self,
        mode: SearchMode | str,
        top_k: int = 50,
        allow_degraded: bool = True,
        collapse_duplicates: bool = True,
        quality_adjustment: bool = False,
        rerank: bool | None = None,
        rerank_pool_size: int = 50,
    ) -> ModeEvaluationSummary:
        """Run all benchmark queries under the specified retrieval mode and aggregate results."""
        mode_str = mode.value if isinstance(mode, SearchMode) else str(mode)
        is_rerank = rerank if rerank is not None else (mode_str == "hybrid_rerank")
        search_mode = SearchMode.HYBRID if (mode_str == "hybrid_rerank" or mode_str == "hybrid") else SearchMode(mode_str)

        per_query_results: list[QueryEvaluationResult] = []
        latencies: list[float] = []

        for q in self.benchmark.queries:
            qrels_map = self.benchmark.get_qrels_for_query(q.query_id)
            is_judged = len(qrels_map) > 0

            t0 = time.perf_counter()
            try:
                response = self.search_service.search(
                    query=q.query_text,
                    mode=search_mode,
                    top_k=top_k,
                    allow_degraded=allow_degraded,
                    collapse_duplicates=collapse_duplicates,
                    quality_adjustment=quality_adjustment,
                    rerank=is_rerank,
                    rerank_pool_size=rerank_pool_size,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                retrieved_doc_ids = [res.document_id for res in response.results]
            except Exception as exc:
                logger.warning("Query '%s' failed in mode %s: %s", q.query_id, mode_str, exc)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                retrieved_doc_ids = []

            latencies.append(latency_ms)

            query_metrics = compute_all_metrics_at_k(
                retrieved_docs=retrieved_doc_ids,
                qrels=qrels_map,
                k_cutoffs=self.cutoffs,
                relevance_threshold=self.relevance_threshold,
            )

            per_query_results.append(
                QueryEvaluationResult(
                    query_id=q.query_id,
                    query_text=q.query_text,
                    category=q.category,
                    mode=mode_str,
                    is_judged=is_judged,
                    retrieved_count=len(retrieved_doc_ids),
                    latency_ms=latency_ms,
                    metrics=query_metrics,
                    top_retrieved_doc_ids=retrieved_doc_ids[:5],
                )
            )

        # Aggregate mean metrics for all queries and judged-only queries
        mean_metrics: dict[str, float] = {}
        judged_mean_metrics: dict[str, float] = {}
        judged_results = [res for res in per_query_results if res.is_judged]

        if per_query_results:
            metric_keys = per_query_results[0].metrics.keys()
            for key in metric_keys:
                mean_metrics[key] = statistics.mean(res.metrics[key] for res in per_query_results)

        if judged_results:
            metric_keys = judged_results[0].metrics.keys()
            for key in metric_keys:
                judged_mean_metrics[key] = statistics.mean(res.metrics[key] for res in judged_results)

        avg_lat = statistics.mean(latencies) if latencies else 0.0
        med_lat = statistics.median(latencies) if latencies else 0.0
        p95_lat = (
            sorted(latencies)[int(len(latencies) * 0.95)]
            if len(latencies) >= 20
            else max(latencies) if latencies else 0.0
        )

        return ModeEvaluationSummary(
            mode=mode_str,
            total_queries=len(self.benchmark.queries),
            judged_queries_count=len(judged_results),
            unjudged_queries_count=len(self.benchmark.queries) - len(judged_results),
            average_latency_ms=round(avg_lat, 2),
            median_latency_ms=round(med_lat, 2),
            p95_latency_ms=round(p95_lat, 2),
            judged_mean_metrics={k: round(v, 4) for k, v in judged_mean_metrics.items()},
            mean_metrics={k: round(v, 4) for k, v in mean_metrics.items()},
            per_query_results=per_query_results,
        )

    def run_comparative_benchmark(
        self,
        modes: Sequence[SearchMode | str] = (
            SearchMode.BM25,
            SearchMode.SEMANTIC,
            SearchMode.HYBRID,
            "hybrid_rerank",
        ),
        top_k: int = 50,
        allow_degraded: bool = True,
        collapse_duplicates: bool = True,
        quality_adjustment: bool = False,
    ) -> BenchmarkEvaluationReport:
        """Run comparative evaluation across multiple retrieval modes."""
        mode_summaries: list[ModeEvaluationSummary] = []
        for mode in modes:
            mode_name = mode.value if isinstance(mode, SearchMode) else str(mode)
            logger.info("Evaluating mode: %s ...", mode_name)
            summary = self.evaluate_mode(
                mode=mode,
                top_k=top_k,
                allow_degraded=allow_degraded,
                collapse_duplicates=collapse_duplicates,
                quality_adjustment=quality_adjustment,
            )
            mode_summaries.append(summary)

        return BenchmarkEvaluationReport(
            modes_evaluated=mode_summaries,
        )
