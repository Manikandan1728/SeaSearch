"""
backend/app/tenants/search_adapter.py — Tenant-Scoped Hybrid Retrieval Adapter.

Enforces strict tenant isolation before executing any lexical, semantic, or hybrid search.
Guarantees that:
1. Search queries are bound to an authenticated TenantContext.
2. Lexical candidates are fetched exclusively from the tenant's own messages.
3. Semantic candidates are fetched exclusively from the tenant's isolated vector partition.
4. Candidates are fused via Reciprocal Rank Fusion (k=60).
5. Output documents are validated to ensure no cross-tenant leakage.
6. Absolutely no queries fall back to development benchmarks or pilot datasets.
"""

from __future__ import annotations

from datetime import datetime
import logging
import re
import sqlite3
from typing import Any

from backend.app.api.contracts import TenantSearchResultDTO
from backend.app.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from backend.app.retrieval.quality import apply_quality_adjustments, compute_content_quality_penalty
from backend.app.retrieval.schemas import RetrievalCandidate
from backend.app.tenants.context import TenantContext
from backend.app.tenants.repository import SQLiteTenantRepository
from backend.app.tenants.vector_store import ITenantVectorStore

logger = logging.getLogger(__name__)


def sanitize_fts_query(query: str) -> str:
    """
    Sanitize raw query string into safe SQLite FTS5 MATCH expression.
    Strips special characters that cause FTS5 syntax errors and appends prefix asterisks.
    """
    cleaned = re.sub(r"[^\w\s]", " ", query)
    words = [w.strip() for w in cleaned.split() if w.strip()]
    if not words:
        return ""
    # Prefix match on each token: "word"*
    return " ".join(f'"{w}"*' for w in words)


class TenantSearchService:
    """
    Tenant-isolated search orchestrator executing hybrid retrieval over
    a single tenant's authorized messages.
    """

    def __init__(
        self,
        tenant_repo: SQLiteTenantRepository,
        vector_store: ITenantVectorStore,
    ) -> None:
        self._repo = tenant_repo
        self._vector_store = vector_store

    def search_lexical(
        self,
        context: TenantContext,
        query: str,
        limit: int = 20,
        chat_id: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list[RetrievalCandidate]:
        """
        Execute tenant-scoped lexical search using SQLite FTS5 BM25.
        Falls back to LIKE queries if FTS5 yields no results or encounters an issue.
        Filters by chat_id, start_date, and end_date BEFORE candidate truncation (CONF-9E-01).
        """
        words = [w.strip() for w in query.split() if w.strip()]
        if not words:
            return []

        fts_query = sanitize_fts_query(query)
        candidates: list[RetrievalCandidate] = []

        if fts_query:
            try:
                tenant_fts_table = self._repo._get_or_create_tenant_fts_table(context.tenant_id)
                conditions = [
                    f"{tenant_fts_table} MATCH ?",
                    "m.tenant_id = ?",
                    "c.consent_revoked_at IS NULL",
                ]
                params: list[Any] = [fts_query, context.tenant_id]

                if chat_id:
                    conditions.append("m.chat_id = ?")
                    params.append(chat_id)
                if start_date:
                    conditions.append("m.message_date >= ?")
                    params.append(start_date.isoformat() if hasattr(start_date, "isoformat") else str(start_date))
                if end_date:
                    conditions.append("m.message_date <= ?")
                    params.append(end_date.isoformat() if hasattr(end_date, "isoformat") else str(end_date))

                where_clause = " AND ".join(conditions)
                sql = f"""
                    SELECT m.id, bm25({tenant_fts_table}) AS rank_score
                    FROM {tenant_fts_table} fts
                    JOIN telegram_messages m ON fts.message_id = m.id AND m.tenant_id = ?
                    JOIN telegram_chats c ON m.chat_id = c.id AND m.tenant_id = c.tenant_id
                    WHERE {where_clause}
                    ORDER BY rank_score ASC
                    LIMIT ?
                """
                exec_params = [context.tenant_id, *params, limit]
                cursor = self._repo._conn.execute(sql, exec_params)
                for rank, row in enumerate(cursor.fetchall()):
                    candidates.append(
                        RetrievalCandidate(
                            document_id=row["id"],
                            retrieval_source="bm25",
                            rank=rank + 1,
                            raw_score=1.0 / (rank + 1),
                            score_semantics="higher_is_better",
                        )
                    )
            except Exception as exc:
                logger.debug("FTS5 query failed, falling back to LIKE: %s", exc)

        if not candidates:
            # Fallback to substring matching
            conditions = [
                "m.tenant_id = ?",
                "c.consent_revoked_at IS NULL",
            ]
            params: list[Any] = [context.tenant_id]
            if chat_id:
                conditions.append("m.chat_id = ?")
                params.append(chat_id)
            if start_date:
                conditions.append("m.message_date >= ?")
                params.append(start_date.isoformat() if hasattr(start_date, "isoformat") else str(start_date))
            if end_date:
                conditions.append("m.message_date <= ?")
                params.append(end_date.isoformat() if hasattr(end_date, "isoformat") else str(end_date))

            for word in words:
                conditions.append("(m.normalized_text LIKE ? OR m.text LIKE ?)")
                params.extend([f"%{word}%", f"%{word}%"])

            where_clause = " AND ".join(conditions)
            sql = f"""
                SELECT m.id
                FROM telegram_messages m
                JOIN telegram_chats c ON m.chat_id = c.id AND m.tenant_id = c.tenant_id
                WHERE {where_clause}
                ORDER BY m.message_date DESC
                LIMIT ?
            """
            params.append(limit)

            cursor = self._repo._conn.execute(sql, params)
            for rank, row in enumerate(cursor.fetchall()):
                candidates.append(
                    RetrievalCandidate(
                        document_id=row["id"],
                        retrieval_source="bm25",
                        rank=rank + 1,
                        raw_score=1.0 / (rank + 1),
                        score_semantics="higher_is_better",
                    )
                )

        return candidates

    def search_semantic(
        self,
        context: TenantContext,
        query_embedding: list[float],
        limit: int = 20,
        query: str = "",
        chat_id: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list[RetrievalCandidate]:
        """
        Execute tenant-scoped dense vector search.
        Queries strictly inside the tenant's isolated vector partition,
        filtering by chat_id, start_date, and end_date before candidate truncation (CONF-9E-01),
        and validates candidate vector identities against authoritative SQLite index state (CONS-9D-01).
        Applies explainable content-quality penalty for isolated commands and low-information messages
        while preserving exact keyword retrieval for intentional command/identifier searches.
        """
        candidates: list[RetrievalCandidate] = []
        max_candidate_budget = 500
        current_depth = max(50, limit * 4)

        is_incomplete = False
        while len(candidates) < limit and current_depth <= max_candidate_budget:
            results = self._vector_store.query_vectors(
                context=context,
                query_embedding=query_embedding,
                limit=current_depth,
                chat_id=chat_id,
                start_date=start_date,
                end_date=end_date,
            )
            if not results:
                break

            # Validate candidate vector IDs against authoritative SQLite index state and filters
            msg_ids = [res.message_id for res in results]
            placeholders = ",".join("?" for _ in msg_ids)

            conditions = [
                "m.tenant_id = ?",
                f"m.id IN ({placeholders})",
                "c.consent_revoked_at IS NULL",
            ]
            params: list[Any] = [context.tenant_id, *msg_ids]
            if chat_id:
                conditions.append("m.chat_id = ?")
                params.append(chat_id)
            if start_date:
                conditions.append("m.message_date >= ?")
                params.append(start_date.isoformat() if hasattr(start_date, "isoformat") else str(start_date))
            if end_date:
                conditions.append("m.message_date <= ?")
                params.append(end_date.isoformat() if hasattr(end_date, "isoformat") else str(end_date))

            cur = self._repo._conn.execute(
                f"""
                SELECT m.id AS message_id, m.text, s.vector_id, s.embedding_status, c.selected_for_sync, c.consent_revoked_at
                FROM telegram_messages m
                JOIN telegram_chats c ON m.chat_id = c.id AND m.tenant_id = c.tenant_id
                LEFT JOIN message_index_state s ON m.id = s.message_id AND m.tenant_id = s.tenant_id
                WHERE {" AND ".join(conditions)}
                """,
                params,
            )
            msg_auth_map = {row["message_id"]: row for row in cur.fetchall()}

            collected: list[tuple[float, RetrievalCandidate]] = []
            for res in results:
                auth_info = msg_auth_map.get(res.message_id)
                if not auth_info:
                    continue
                if auth_info["consent_revoked_at"] is not None:
                    continue
                if auth_info["embedding_status"] is not None:
                    if auth_info["embedding_status"] != "indexed":
                        continue
                    if res.vector_id and auth_info["vector_id"] and res.vector_id != auth_info["vector_id"]:
                        continue

                msg_text = str(auth_info["text"] or "")
                penalty = compute_content_quality_penalty(msg_text, query=query)
                effective_distance = max(0.0, res.distance - penalty)

                collected.append((
                    effective_distance,
                    RetrievalCandidate(
                        document_id=res.message_id,
                        retrieval_source="semantic",
                        rank=1,
                        raw_score=res.distance,
                        score_semantics="cosine_distance_lower_is_better",
                    )
                ))

            # Sort by effective_distance ascending with penalty applied
            collected.sort(key=lambda x: x[0])
            candidates = [
                RetrievalCandidate(
                    document_id=c.document_id,
                    retrieval_source=c.retrieval_source,
                    rank=r + 1,
                    raw_score=c.raw_score,
                    score_semantics=c.score_semantics,
                )
                for r, (_, c) in enumerate(collected)
            ]

            if len(candidates) >= limit or len(results) < current_depth:
                break

            if current_depth >= max_candidate_budget:
                is_incomplete = True
                break

            current_depth = min(current_depth * 2, max_candidate_budget + 1)

        return candidates[:limit]

    def search_hybrid(
        self,
        context: TenantContext,
        query: str,
        query_embedding: list[float] | None = None,
        limit: int = 20,
        rrf_k: int = DEFAULT_RRF_K,
        collapse_duplicates: bool = True,
        quality_adjustments: bool = False,
        chat_id: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list[TenantSearchResultDTO]:
        """
        Execute hybrid search merging tenant lexical and semantic candidate lists via RRF.
        Validates all retrieved records against the tenant boundary and chat consent.
        Pre-filters lexical and semantic branches by chat_id, start_date, and end_date (CONF-9E-01).
        Populates authoritative duplicate counts across all matching in-range corpus messages (FIND-9E-04).
        """
        candidate_branches: list[list[RetrievalCandidate]] = []

        # 1. Lexical branch (pre-filtered by date and chat)
        lexical_cands = self.search_lexical(
            context,
            query,
            limit=limit * 2,
            chat_id=chat_id,
            start_date=start_date,
            end_date=end_date,
        )
        if lexical_cands:
            candidate_branches.append(lexical_cands)

        # 2. Semantic branch (pre-filtered by date and chat)
        if query_embedding:
            semantic_cands = self.search_semantic(
                context,
                query_embedding,
                limit=limit * 2,
                query=query,
                chat_id=chat_id,
                start_date=start_date,
                end_date=end_date,
            )
            if semantic_cands:
                candidate_branches.append(semantic_cands)

        if not candidate_branches:
            return []

        # 3. Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion(candidate_branches, k=rrf_k)

        # 4. Content quality adjustment with query awareness
        if quality_adjustments:
            doc_ids = [d.document_id for d in fused[: limit * 2]]
            msgs = self._repo.get_messages_by_ids(context, doc_ids)
            text_map = {m.id: m.text for m in msgs}
            fused = apply_quality_adjustments(fused, text_map, enabled=True, query=query)

        top_fused = fused[: limit * 2]

        # 5. Hydrate message details, filter by chat_id/date defensively, and verify active consent
        hydrated_items: list[tuple[Any, Any, str, float]] = []
        seen_hashes: set[str] = set()
        chat_cache: dict[str, Any] = {}

        for scored_doc in top_fused:
            msg = self._repo.get_message(context, scored_doc.document_id)
            if not msg:
                continue

            if chat_id and msg.chat_id != chat_id:
                continue

            if start_date and msg.message_date < start_date:
                continue
            if end_date and msg.message_date > end_date:
                continue

            # Check chat consent revalidation
            if msg.chat_id not in chat_cache:
                chat = self._repo.get_chat(context, msg.chat_id)
                chat_cache[msg.chat_id] = chat
            else:
                chat = chat_cache[msg.chat_id]

            if chat and chat.consent_revoked_at is not None:
                # Chat consent has been revoked: skip
                continue

            # Duplicate collapse check: keep the first representative in ranking order
            c_hash = msg.content_hash
            if collapse_duplicates and c_hash:
                if c_hash in seen_hashes:
                    continue
                seen_hashes.add(c_hash)

            sources = []
            if scored_doc.bm25_rank is not None:
                sources.append("bm25")
            if scored_doc.semantic_rank is not None:
                sources.append("semantic")
            source_str = "+".join(sources) if sources else "hybrid"

            final_score = getattr(scored_doc, "adjusted_score", scored_doc.fusion_score)
            hydrated_items.append((msg, chat, source_str, final_score))

            if len(hydrated_items) >= limit:
                break

        # 6. Authoritative duplicate count resolution (FIND-9E-04)
        content_hashes = [item[0].content_hash for item in hydrated_items if item[0].content_hash]
        dup_counts = self._repo.get_authoritative_duplicate_counts(
            context=context,
            content_hashes=content_hashes,
            chat_id=chat_id,
            start_date=start_date,
            end_date=end_date,
        )

        results: list[TenantSearchResultDTO] = []
        for msg, chat, source_str, final_score in hydrated_items:
            authoritative_count = dup_counts.get(msg.content_hash, 1) if msg.content_hash else 1
            results.append(
                TenantSearchResultDTO(
                    message_id=msg.id,
                    telegram_message_id=msg.telegram_message_id,
                    chat_id=msg.chat_id,
                    chat_title=chat.title if chat else "Telegram Chat",
                    message_preview=msg.text[:200],
                    message_date=msg.message_date,
                    original_telegram_link=msg.original_link,
                    retrieval_score=final_score,
                    retrieval_source=source_str,
                    duplicate_count=max(1, authoritative_count),
                )
            )

        return results
