/**
 * Search API client module.
 */

import { apiClient } from '../../../lib/api/client';
import {
  HybridSearchResponse,
  IndexingStatusResponse,
  SearchQueryParams,
  TenantSearchRequest,
  TenantSearchResponse,
} from '../types/search';

export async function searchMessages(
  params: SearchQueryParams,
  signal?: AbortSignal
): Promise<HybridSearchResponse> {
  const queryParams: Record<string, string | number | boolean | null | undefined> = {
    q: params.q,
    mode: params.mode ?? 'hybrid',
    top_k: params.top_k ?? 10,
    allow_degraded: params.allow_degraded ?? false,
    collapse_duplicates: params.collapse_duplicates ?? true,
    quality_adjustment: params.quality_adjustment ?? false,
  };

  if (params.rerank !== undefined && params.rerank !== null) {
    queryParams.rerank = params.rerank;
  }
  if (params.rerank_pool_size !== undefined && params.rerank_pool_size !== null) {
    queryParams.rerank_pool_size = params.rerank_pool_size;
  }
  if (params.channel_id) {
    queryParams.channel_id = params.channel_id;
  }

  return apiClient<HybridSearchResponse>('/api/v1/search', {
    method: 'GET',
    params: queryParams,
    signal,
  });
}

export async function executeTenantSearch(
  request: TenantSearchRequest,
  signal?: AbortSignal
): Promise<TenantSearchResponse> {
  return apiClient<TenantSearchResponse>('/api/search', {
    method: 'POST',
    body: JSON.stringify(request),
    signal,
  });
}

export async function fetchIndexingStatus(
  signal?: AbortSignal
): Promise<IndexingStatusResponse> {
  return apiClient<IndexingStatusResponse>('/api/indexing/status', {
    method: 'GET',
    signal,
  });
}
