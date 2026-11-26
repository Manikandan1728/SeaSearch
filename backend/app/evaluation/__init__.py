"""
SeaSearch — Information Retrieval Evaluation Subsystem.
"""

from backend.app.evaluation.dataset import EvaluationBenchmark, EvaluationQuery, QRel
from backend.app.evaluation.metrics import (
    average_precision_at_k,
    compute_all_metrics_at_k,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from backend.app.evaluation.report import (
    format_markdown_report,
    save_evaluation_report,
)
from backend.app.evaluation.runner import (
    BenchmarkEvaluationReport,
    EvaluationRunner,
    ModeEvaluationSummary,
    QueryEvaluationResult,
)

__all__ = [
    "EvaluationBenchmark",
    "EvaluationQuery",
    "QRel",
    "precision_at_k",
    "recall_at_k",
    "hit_rate_at_k",
    "reciprocal_rank_at_k",
    "average_precision_at_k",
    "ndcg_at_k",
    "compute_all_metrics_at_k",
    "EvaluationRunner",
    "BenchmarkEvaluationReport",
    "ModeEvaluationSummary",
    "QueryEvaluationResult",
    "format_markdown_report",
    "save_evaluation_report",
]
