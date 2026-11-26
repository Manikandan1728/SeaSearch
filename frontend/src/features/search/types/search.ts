/**
 * TypeScript types matching FastAPI Pydantic models in backend/app/retrieval/schemas.py
 */

export type SearchMode = 'hybrid' | 'bm25' | 'semantic';

export interface SearchQueryParams {
  q: string;
  mode?: SearchMode;
  top_k?: number;
  allow_degraded?: boolean;
  collapse_duplicates?: boolean;
  quality_adjustment?: boolean;
  rerank?: boolean | null;
  rerank_pool_size?: number | null;
  channel_id?: string | null;
}

export interface HybridSearchResult {
  document_id: string;
  rank: number;
  fusion_score: number;
  bm25_rank: number | null;
  semantic_rank: number | null;
  bm25_raw_score: number | null;
  semantic_distance: number | null;
  semantic_similarity: number | null;
  quality_adjustment: number;
  final_score: number;
  rerank_score: number | null;
  rerank_rank: number | null;
  duplicate_group_size: number;
  original_text: string;
  channel_title: string | null;
  channel_username: string | null;
  published_at: string;
  source_type: string;
  source_dataset: string;
  message_url: string | null;
  metadata: Record<string, unknown>;
}

export interface HybridSearchResponse {
  query: string;
  mode: string;
  mode_executed: string;
  total_candidates: number;
  returned_count: number;
  results: HybridSearchResult[];
  latency_ms: number;
  index_coverage_status: string;
  index_coverage_ratio: number;
  index_status: string;
  reranked: boolean;
  rerank_diagnostics: Record<string, unknown> | null;
  degraded: boolean;
  degradation_reason: string | null;
  surviving_branch: string | null;
}

export interface ApiErrorResponse {
  detail: string | { loc: string[]; msg: string; type: string }[];
}

export interface TenantSearchResultItem {
  message_id: string;
  telegram_message_id: number;
  chat_id: string;
  chat_title: string;
  message_preview: string;
  message_date: string;
  original_telegram_link: string | null;
  retrieval_score: number;
  retrieval_source: string;
  duplicate_count?: number;
}

export interface TenantSearchResponse {
  query: string;
  total_results: number;
  results: TenantSearchResultItem[];
  is_incomplete?: boolean;
}

export interface TenantSearchRequest {
  query: string;
  chat_id?: string | null;
  limit?: number;
  mode?: 'hybrid' | 'lexical' | 'semantic';
  collapse_duplicates?: boolean;
  quality_adjustments?: boolean;
  start_date?: string | null;
  end_date?: string | null;
}

export interface IndexingStatusResponse {
  total_messages: number;
  keyword_indexed: number;
  semantic_indexed: number;
  pending_outbox: number;
  failed_outbox: number;
  is_indexing: boolean;
  total_chats?: number;
  backfill_status?: string;
  continuous_sync_status?: string;
  storage_bytes?: number;
  last_synced_at?: string | null;
}

