"""
SeaSearch — Evaluation Report Formatter.

Generates human-readable Markdown tables and JSON exports from benchmark evaluation runs.
"""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.evaluation.runner import BenchmarkEvaluationReport


def format_markdown_report(report: BenchmarkEvaluationReport) -> str:
    """Format benchmark evaluation results into a GitHub-flavored Markdown report."""
    lines: list[str] = [
        "# SeaSearch Retrieval Relevance Evaluation Report",
        "",
        f"**Benchmark:** {report.benchmark_name}",
        "",
        "## 1. Judged Query Benchmark Performance (N=20)",
        "",
        "Evaluation over verified relevant qrels (q01-q20: 10 exact targets + 10 semantic synonyms).",
        "",
        "| Retrieval Mode | Avg Latency (ms) | P95 Latency (ms) | P@10 | R@10 | Recall@50 | MRR@10 | nDCG@10 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for mode_summary in report.modes_evaluated:
        mode_name = mode_summary.mode.upper() if isinstance(mode_summary.mode, str) else mode_summary.mode.value.upper()
        avg_lat = f"{mode_summary.average_latency_ms:.1f}"
        p95_lat = f"{mode_summary.p95_latency_ms:.1f}"
        m = mode_summary.judged_mean_metrics or mode_summary.mean_metrics

        p10 = f"{m.get('P@10', 0.0):.4f}"
        r10 = f"{m.get('R@10', 0.0):.4f}"
        r50 = f"{m.get('R@50', 0.0):.4f}"
        mrr10 = f"{m.get('MRR@10', 0.0):.4f}"
        ndcg10 = f"{m.get('nDCG@10', 0.0):.4f}"

        lines.append(
            f"| **{mode_name}** | {avg_lat} | {p95_lat} | {p10} | {r10} | {r50} | {mrr10} | {ndcg10} |"
        )

    lines.extend([
        "",
        "## 2. Overall Macro Performance (All N=30 Queries)",
        "",
        "| Retrieval Mode | P@10 (Macro) | R@10 (Macro) | MRR@10 (Macro) | nDCG@10 (Macro) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])

    for mode_summary in report.modes_evaluated:
        mode_name = mode_summary.mode.upper() if isinstance(mode_summary.mode, str) else mode_summary.mode.value.upper()
        m = mode_summary.mean_metrics
        p10 = f"{m.get('P@10', 0.0):.4f}"
        r10 = f"{m.get('R@10', 0.0):.4f}"
        mrr10 = f"{m.get('MRR@10', 0.0):.4f}"
        ndcg10 = f"{m.get('nDCG@10', 0.0):.4f}"
        lines.append(f"| **{mode_name}** | {p10} | {r10} | {mrr10} | {ndcg10} |")

    lines.extend([
        "",
        "## 2. Metric Descriptions",
        "",
        "- **P@K (Precision at K):** Fraction of top-K results that are relevant.",
        "- **R@K (Recall at K):** Fraction of all known relevant items found in top-K.",
        "- **Hit@K:** Binary indicator if at least one relevant document was found in top-K.",
        "- **MRR@K (Mean Reciprocal Rank):** Reciprocal rank of the first relevant document.",
        "- **MAP@K (Mean Average Precision):** Mean of average precisions at rank positions.",
        "- **nDCG@K (Normalized Discounted Cumulative Gain):** Position-discounted measure of relevance with exponential gain.",
        "",
        "## 3. Per-Query Analysis",
        "",
    ])

    for mode_summary in report.modes_evaluated:
        mode_name = mode_summary.mode.upper() if isinstance(mode_summary.mode, str) else mode_summary.mode.value.upper()
        lines.extend([
            f"### Mode: {mode_name}",
            "",
            "| Query ID | Category | Query Text | Retrieved | Latency (ms) | P@10 | MRR@10 | nDCG@10 |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for qres in mode_summary.per_query_results:
            p10 = f"{qres.metrics.get('P@10', 0.0):.4f}"
            mrr10 = f"{qres.metrics.get('MRR@10', 0.0):.4f}"
            ndcg10 = f"{qres.metrics.get('nDCG@10', 0.0):.4f}"
            q_clean = qres.query_text.replace("|", "\\|")
            lines.append(
                f"| `{qres.query_id}` | {qres.category} | {q_clean} | {qres.retrieved_count} | {qres.latency_ms:.1f} | {p10} | {mrr10} | {ndcg10} |"
            )
        lines.append("")

    return "\n".join(lines)


def save_evaluation_report(
    report: BenchmarkEvaluationReport,
    output_dir: Path | str,
) -> tuple[Path, Path]:
    """Save both Markdown and JSON evaluation reports to disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "evaluation_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report.model_dump(), f, indent=2, ensure_ascii=False)

    md_path = out / "evaluation_report.md"
    markdown_content = format_markdown_report(report)
    with md_path.open("w", encoding="utf-8") as f:
        f.write(markdown_content)

    return md_path, json_path
