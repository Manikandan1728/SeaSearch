"""
backend/app/evaluation/annotation_prep.py — SeaSearch Human Relevance Annotation Dataset Preparation.

Transforms raw Phase 7D-B3 multi-method retrieval outputs into a clean, deduplicated,
human-reviewable annotation template without generating automatic judgments or altering
underlying search behavior.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Constants and invariants
EXPECTED_NUM_QUERIES = 12
EXPECTED_SOURCE_ROW_COUNT = 139
MAX_EXCERPT_LENGTH = 160

# Canonical document ID and URL patterns
DOC_ID_REGEX = re.compile(r"^telegram_export:telegram_pilot_v1:(\d+):(\d+)$")
TELEGRAM_URL_REGEX = re.compile(r"^https://t\.me/([a-zA-Z0-9_]+)/(\d+)$")

# Formula injection prefixes in spreadsheets
FORMULA_PREFIXES = ("=", "+", "-", "@")

# Canonical field names for annotation template
ANNOTATION_TEMPLATE_FIELDS = [
    "query_id",
    "query_text",
    "document_id",
    "channel_username",
    "telegram_url",
    "message_excerpt",
    "bm25_rank",
    "semantic_rank",
    "hybrid_rank",
    "retrieval_methods",
    "relevance_grade",
    "annotation_status",
    "annotator_notes",
]

# Standard method display mapping and priority order
METHOD_DISPLAY_MAP = {
    "bm25": "BM25",
    "semantic": "Semantic",
    "hybrid": "Hybrid",
}
METHOD_ORDER = ["BM25", "Semantic", "Hybrid"]


def compute_file_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 hash of a file."""
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def sanitize_excerpt(raw_text: str | None, max_length: int = MAX_EXCERPT_LENGTH) -> str:
    """
    Sanitize review excerpt for safe human annotation.

    Guarantees:
      - Normalizes whitespace (collapses newlines, tabs, and duplicate spaces).
      - Strips invisible control characters while preserving valid Unicode (letters, emojis, punctuation).
      - Defends against CSV formula injection by quoting / escaping dangerous initial characters.
      - Bounded length up to max_length (default 160 chars).
      - Returns empty string for None or empty inputs.
    """
    if not raw_text or not raw_text.strip():
        return ""

    # Normalize whitespace
    collapsed = " ".join(raw_text.strip().split())

    # Remove non-printable control characters (categories starting with 'C', e.g. Cc, Cf, Cs, Co, Cn)
    # while preserving printable characters
    clean_chars = [
        c for c in collapsed if not unicodedata.category(c).startswith("C") or c == " "
    ]
    cleaned = "".join(clean_chars)

    # Truncate if exceeds max length
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip()

    # Prevent CSV formula injection if first character is in ('=', '+', '-', '@', '\t', '\r')
    if cleaned.startswith(FORMULA_PREFIXES):
        cleaned = "'" + cleaned

    return cleaned


def parse_and_validate_source_csv(source_csv_path: Path) -> list[dict[str, str]]:
    """
    Read and validate Phase 7D-B3 evaluation results CSV.

    Raises:
        FileNotFoundError: If source CSV is missing.
        ValueError: If row count, queries, or headers do not match expected baselines.
    """
    if not source_csv_path.exists():
        raise FileNotFoundError(f"Source evaluation CSV not found: {source_csv_path}")

    with open(source_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        rows = list(reader)

    if len(rows) != EXPECTED_SOURCE_ROW_COUNT:
        raise ValueError(
            f"Source row count mismatch: expected {EXPECTED_SOURCE_ROW_COUNT}, got {len(rows)} in {source_csv_path}"
        )

    unique_query_ids = set(r["query_id"] for r in rows)
    if len(unique_query_ids) != EXPECTED_NUM_QUERIES:
        raise ValueError(
            f"Source query count mismatch: expected {EXPECTED_NUM_QUERIES}, got {len(unique_query_ids)} in {source_csv_path}"
        )

    required_headers = [
        "query_id",
        "query_text",
        "retrieval_method",
        "rank",
        "document_id",
        "channel_username",
        "message_id",
        "message_url",
        "snippet",
    ]
    for rh in required_headers:
        if rh not in headers:
            raise ValueError(f"Missing required header '{rh}' in {source_csv_path}")

    return rows


def deduplicate_evaluation_results(
    rows: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    """
    Deduplicate retrieval results by (query_id, document_id) into canonical annotation rows.

    Sorting hierarchy:
      1. query_id ascending
      2. hybrid_rank ascending (missing ranks sort last)
      3. bm25_rank ascending (missing ranks sort last)
      4. semantic_rank ascending (missing ranks sort last)
      5. document_id ascending

    Raises:
        ValueError: If metadata conflicts are detected among occurrences of the same pair.
    """
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        key = (r["query_id"], r["document_id"])
        grouped[key].append(r)

    deduplicated: list[dict[str, str]] = []

    for (qid, did), pair_rows in grouped.items():
        base = pair_rows[0]

        # Verify metadata consistency across all appearances of this (query_id, document_id)
        for other in pair_rows[1:]:
            for field in ["query_text", "channel_username", "channel_title", "message_url", "snippet"]:
                if base.get(field, "") != other.get(field, ""):
                    raise ValueError(
                        f"Metadata conflict for ({qid}, {did}) in field '{field}': "
                        f"'{base.get(field)}' vs '{other.get(field)}'"
                    )

        # Validate canonical document ID structure
        m = DOC_ID_REGEX.match(did)
        if not m:
            raise ValueError(f"Invalid canonical document_id format: '{did}'")
        _, mid = m.groups()

        # Validate message URL matches document message ID
        url_match = TELEGRAM_URL_REGEX.match(base["message_url"])
        if not url_match:
            raise ValueError(f"Invalid Telegram public URL format: '{base['message_url']}'")
        url_username, url_mid = url_match.groups()
        if url_mid != mid:
            raise ValueError(
                f"URL message ID mismatch for {did}: URL has '{url_mid}', document ID has '{mid}'"
            )
        if url_username != base["channel_username"]:
            raise ValueError(
                f"URL username mismatch for {did}: URL has '{url_username}', metadata has '{base['channel_username']}'"
            )

        # Collect ranks and method provenance
        methods_found = set()
        bm25_rank = ""
        semantic_rank = ""
        hybrid_rank = ""

        for r in pair_rows:
            method_raw = r["retrieval_method"].lower()
            rank_str = r.get("rank", "").strip()

            if method_raw == "bm25":
                methods_found.add("BM25")
                bm25_rank = rank_str
            elif method_raw == "semantic":
                methods_found.add("Semantic")
                semantic_rank = rank_str
            elif method_raw == "hybrid":
                methods_found.add("Hybrid")
                hybrid_rank = rank_str

        # Format retrieval_methods ordered canonically: BM25 | Semantic | Hybrid
        ordered_methods = [m for m in METHOD_ORDER if m in methods_found]
        retrieval_methods_str = "|".join(ordered_methods)

        # Sanitize message excerpt
        excerpt = sanitize_excerpt(base.get("snippet", ""))

        deduplicated.append({
            "query_id": qid,
            "query_text": base["query_text"],
            "document_id": did,
            "channel_username": base["channel_username"],
            "telegram_url": base["message_url"],
            "message_excerpt": excerpt,
            "bm25_rank": bm25_rank,
            "semantic_rank": semantic_rank,
            "hybrid_rank": hybrid_rank,
            "retrieval_methods": retrieval_methods_str,
            "relevance_grade": "",
            "annotation_status": "UNJUDGED",
            "annotator_notes": "",
        })

    # Sort deterministically
    def sort_key(item: dict[str, str]) -> tuple[str, float, float, float, str]:
        qid = item["query_id"]
        h_rank = float(item["hybrid_rank"]) if item["hybrid_rank"] else float("inf")
        b_rank = float(item["bm25_rank"]) if item["bm25_rank"] else float("inf")
        s_rank = float(item["semantic_rank"]) if item["semantic_rank"] else float("inf")
        did = item["document_id"]
        return (qid, h_rank, b_rank, s_rank, did)

    deduplicated.sort(key=sort_key)
    return deduplicated


def validate_annotation_dataset(rows: Sequence[dict[str, str]]) -> None:
    """
    Perform rigorous offline validation of the annotation dataset.

    Raises:
        ValueError: If any annotation invariant is violated.
    """
    if not rows:
        raise ValueError("Annotation dataset is empty.")

    seen_keys: set[tuple[str, str]] = set()
    unique_queries: set[str] = set()

    for idx, r in enumerate(rows, start=1):
        # 1. Missing or blank keys
        qid = r.get("query_id", "").strip()
        did = r.get("document_id", "").strip()
        qtext = r.get("query_text", "").strip()

        if not qid:
            raise ValueError(f"Row {idx}: Missing query_id")
        if not did:
            raise ValueError(f"Row {idx}: Missing document_id")
        if not qtext:
            raise ValueError(f"Row {idx}: Missing query_text")

        unique_queries.add(qid)

        key = (qid, did)
        if key in seen_keys:
            raise ValueError(f"Row {idx}: Duplicate annotation key {key}")
        seen_keys.add(key)

        # 2. Document ID and URL structure
        m = DOC_ID_REGEX.match(did)
        if not m:
            raise ValueError(f"Row {idx}: Invalid document_id '{did}'")
        _, mid = m.groups()

        url = r.get("telegram_url", "").strip()
        url_match = TELEGRAM_URL_REGEX.match(url)
        if not url_match:
            raise ValueError(f"Row {idx}: Invalid telegram_url '{url}'")
        url_username, url_mid = url_match.groups()
        if url_mid != mid:
            raise ValueError(f"Row {idx}: URL message ID mismatch: {url_mid} vs {mid}")
        if url_username != r.get("channel_username", "").strip():
            raise ValueError(f"Row {idx}: URL channel mismatch: {url_username} vs {r.get('channel_username')}")

        # 3. Excerpt validation
        excerpt = r.get("message_excerpt", "")
        if len(excerpt) > MAX_EXCERPT_LENGTH:
            raise ValueError(f"Row {idx}: Excerpt length {len(excerpt)} exceeds limit {MAX_EXCERPT_LENGTH}")

        # 4. Annotation fields must be blank or UNJUDGED
        grade = r.get("relevance_grade", "")
        if grade != "":
            raise ValueError(f"Row {idx}: relevance_grade must be BLANK; found '{grade}'")

        status = r.get("annotation_status", "")
        if status != "UNJUDGED":
            raise ValueError(f"Row {idx}: annotation_status must be 'UNJUDGED'; found '{status}'")

        notes = r.get("annotator_notes", "")
        if notes != "":
            raise ValueError(f"Row {idx}: annotator_notes must be BLANK; found '{notes}'")

        # 5. Method provenance validation
        methods = r.get("retrieval_methods", "").split("|")
        for m_name in methods:
            if m_name not in METHOD_ORDER:
                raise ValueError(f"Row {idx}: Invalid retrieval method '{m_name}' in '{r.get('retrieval_methods')}'")

    if len(unique_queries) != EXPECTED_NUM_QUERIES:
        raise ValueError(
            f"Annotation dataset has {len(unique_queries)} unique queries; expected {EXPECTED_NUM_QUERIES}"
        )


def export_annotation_template(
    rows: Sequence[dict[str, str]],
    output_path: Path,
    overwrite: bool = False,
) -> Path:
    """
    Write deduplicated annotation rows to CSV with strict schema.

    Raises:
        FileExistsError: If output_path exists and overwrite is False.
    """
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Target annotation template already exists: {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_TEMPLATE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return output_path


def run_annotation_preparation(
    source_csv_path: Path,
    output_csv_path: Path,
    report_reference_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Execute end-to-end annotation dataset preparation pipeline with pre/post integrity checks.
    """
    # 1. Preflight source hash computation
    pre_source_hash = compute_file_sha256(source_csv_path)
    pre_report_hash = compute_file_sha256(report_reference_path) if report_reference_path else None

    # 2. Parse and validate source CSV
    source_rows = parse_and_validate_source_csv(source_csv_path)

    # 3. Deduplicate
    dedup_rows = deduplicate_evaluation_results(source_rows)

    # 4. Validate deduplicated dataset
    validate_annotation_dataset(dedup_rows)

    # 5. Export template
    export_annotation_template(dedup_rows, output_csv_path, overwrite=overwrite)

    # 6. Re-read and independently re-validate exported file
    with open(output_csv_path, "r", encoding="utf-8") as f:
        reloaded_rows = list(csv.DictReader(f))
    validate_annotation_dataset(reloaded_rows)

    # 7. Postflight source hash verification (guarantee immutability)
    post_source_hash = compute_file_sha256(source_csv_path)
    if post_source_hash != pre_source_hash:
        raise RuntimeError(
            f"CRITICAL INTEGRITY VIOLATION: Source CSV modified! Pre: {pre_source_hash}, Post: {post_source_hash}"
        )

    if report_reference_path:
        post_report_hash = compute_file_sha256(report_reference_path)
        if post_report_hash != pre_report_hash:
            raise RuntimeError(
                f"CRITICAL INTEGRITY VIOLATION: Source report modified! Pre: {pre_report_hash}, Post: {post_report_hash}"
            )

    # Compute summary statistics
    unique_docs_all_queries = len(set(r["document_id"] for r in dedup_rows))
    per_query_counts = defaultdict(int)
    for r in dedup_rows:
        per_query_counts[r["query_id"]] += 1

    methods_breakdown = defaultdict(int)
    for r in dedup_rows:
        methods_breakdown[r["retrieval_methods"]] += 1

    multi_method_count = sum(cnt for m, cnt in methods_breakdown.items() if "|" in m)
    single_method_count = sum(cnt for m, cnt in methods_breakdown.items() if "|" not in m)

    return {
        "source_rows": len(source_rows),
        "unique_annotation_rows": len(dedup_rows),
        "duplicates_removed": len(source_rows) - len(dedup_rows),
        "unique_queries": len(per_query_counts),
        "unique_docs_all_queries": unique_docs_all_queries,
        "per_query_counts": dict(sorted(per_query_counts.items())),
        "methods_breakdown": dict(sorted(methods_breakdown.items())),
        "multi_method_count": multi_method_count,
        "single_method_count": single_method_count,
        "source_csv_sha256": post_source_hash,
        "source_report_sha256": post_report_hash,
        "output_csv_sha256": compute_file_sha256(output_csv_path),
    }
