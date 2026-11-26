"""
SeaSearch — Evaluation Dataset and Ground Truth (Qrels) Management.

Handles loading, validating, and saving benchmark query sets and relevance judgments (qrels).
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class EvaluationQuery(BaseModel):
    """A benchmark query for relevance evaluation."""

    query_id: str = Field(description="Unique query identifier (e.g. 'q01').")
    query_text: str = Field(description="The natural language or keyword query string.")
    category: str = Field(
        default="general",
        description="Query category (e.g. 'exact_keyword', 'semantic_synonym', 'technical', 'long_phrase').",
    )
    description: str = Field(
        default="",
        description="Intent or context of the query.",
    )


class QRel(BaseModel):
    """Relevance judgment for a (query, document) pair."""

    query_id: str = Field(description="Query identifier.")
    document_id: str = Field(description="Canonical document identifier.")
    relevance: int = Field(
        ge=0,
        le=3,
        description="Graded relevance score: 0 (not relevant), 1 (partially), 2 (relevant), 3 (highly relevant).",
    )


class EvaluationBenchmark(BaseModel):
    """Benchmark dataset containing queries and ground-truth relevance judgments."""

    queries: list[EvaluationQuery] = Field(default_factory=list)
    qrels: list[QRel] = Field(default_factory=list)

    def get_qrels_for_query(self, query_id: str) -> dict[str, int]:
        """Return a mapping of document_id -> relevance score for a given query."""
        return {
            q.document_id: q.relevance
            for q in self.qrels
            if q.query_id == query_id
        }

    def save_to_directory(self, output_dir: Path | str) -> None:
        """Save queries.jsonl and qrels.jsonl to the specified directory."""
        dir_path = Path(output_dir)
        dir_path.mkdir(parents=True, exist_ok=True)

        queries_file = dir_path / "queries.jsonl"
        with queries_file.open("w", encoding="utf-8") as f:
            for q in self.queries:
                f.write(json.dumps(q.model_dump(), ensure_ascii=False) + "\n")

        qrels_file = dir_path / "qrels.jsonl"
        with qrels_file.open("w", encoding="utf-8") as f:
            for qr in self.qrels:
                f.write(json.dumps(qr.model_dump(), ensure_ascii=False) + "\n")

    @classmethod
    def load_from_directory(cls, dir_path: Path | str) -> EvaluationBenchmark:
        """Load benchmark queries and qrels from a directory containing jsonl files."""
        path = Path(dir_path)
        queries_file = path / "queries.jsonl"
        qrels_file = path / "qrels.jsonl"

        queries: list[EvaluationQuery] = []
        if queries_file.exists():
            with queries_file.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        queries.append(EvaluationQuery.model_validate_json(line))

        qrels: list[QRel] = []
        if qrels_file.exists():
            with qrels_file.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        qrels.append(QRel.model_validate_json(line))

        return cls(queries=queries, qrels=qrels)
