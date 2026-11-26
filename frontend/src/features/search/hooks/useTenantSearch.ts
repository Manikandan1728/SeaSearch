/**
 * frontend/src/features/search/hooks/useTenantSearch.ts
 *
 * Dedicated hook for executing tenant-isolated hybrid, semantic, and keyword search.
 * Enforces Part 19 request lifecycle:
 * - Request cancellation via AbortController.
 * - Stale-response protection via monotonic request IDs.
 * - Account-bound isolation: clears private results on user/tenant switch.
 * - Zero query or result persistence in local/session storage or URLs.
 */

import { useState, useRef, useCallback, useEffect } from 'react';
import { executeTenantSearch } from '../api/searchApi';
import {
  TenantSearchRequest,
  TenantSearchResultItem,
  TenantSearchResponse,
} from '../types/search';
import { ApiClientError } from '../../../lib/api/client';

export type SearchModeOption = 'hybrid' | 'lexical' | 'semantic';

export interface DateRangeState {
  preset: 'any' | '7d' | '30d' | 'custom';
  startDate: string | null;
  endDate: string | null;
}

export interface UseTenantSearchState {
  query: string;
  mode: SearchModeOption;
  chatId: string | null;
  dateRange: DateRangeState;
  limit: number;
  collapseDuplicates: boolean;
  results: TenantSearchResultItem[];
  totalResults: number;
  isLoading: boolean;
  error: string | null;
  hasSearched: boolean;
  degradedNotice: string | null;
}

export function useTenantSearch(accountIdentifier?: string | number | null, defaultMode: SearchModeOption = 'hybrid') {
  const [state, setState] = useState<UseTenantSearchState>({
    query: '',
    mode: defaultMode,
    chatId: null,
    dateRange: { preset: 'any', startDate: null, endDate: null },
    limit: 20,
    collapseDuplicates: true,
    results: [],
    totalResults: 0,
    isLoading: false,
    error: null,
    hasSearched: false,
    degradedNotice: null,
  });

  const abortControllerRef = useRef<AbortController | null>(null);
  const requestIdRef = useRef<number>(0);
  const lastAccountRef = useRef<string | number | null | undefined>(accountIdentifier);

  // Account-switch isolation: purge all private state when user/tenant changes
  useEffect(() => {
    if (lastAccountRef.current !== accountIdentifier) {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
        abortControllerRef.current = null;
      }
      requestIdRef.current++;
      lastAccountRef.current = accountIdentifier;
      setState({
        query: '',
        mode: 'semantic',
        chatId: null,
        dateRange: { preset: 'any', startDate: null, endDate: null },
        limit: 20,
        collapseDuplicates: true,
        results: [],
        totalResults: 0,
        isLoading: false,
        error: null,
        hasSearched: false,
        degradedNotice: null,
      });
    }
  }, [accountIdentifier]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }
    };
  }, []);

  const executeSearch = useCallback(
    async (overrideParams?: Partial<TenantSearchRequest>) => {
      const currentQuery = overrideParams?.query !== undefined ? overrideParams.query : state.query;
      const trimmedQuery = currentQuery.trim();

      if (!trimmedQuery) {
        setState((prev) => ({
          ...prev,
          query: currentQuery,
          error: 'Please enter a search query.',
          isLoading: false,
        }));
        return;
      }

      if (trimmedQuery.length > 500) {
        setState((prev) => ({
          ...prev,
          query: currentQuery,
          error: 'Search query must be 500 characters or fewer.',
          isLoading: false,
        }));
        return;
      }

      // Validate custom date range if present
      const startDate = overrideParams?.start_date !== undefined ? overrideParams.start_date : state.dateRange.startDate;
      const endDate = overrideParams?.end_date !== undefined ? overrideParams.end_date : state.dateRange.endDate;
      if (startDate && endDate && new Date(startDate) > new Date(endDate)) {
        setState((prev) => ({
          ...prev,
          error: 'Start date cannot be after end date.',
          isLoading: false,
        }));
        return;
      }

      // Abort in-flight request
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }

      const controller = new AbortController();
      abortControllerRef.current = controller;
      const thisRequestId = ++requestIdRef.current;

      const targetMode = overrideParams?.mode || state.mode;
      const targetChatId = overrideParams?.chat_id !== undefined ? overrideParams.chat_id : state.chatId;
      const targetLimit = overrideParams?.limit || state.limit;
      const targetCollapse = overrideParams?.collapse_duplicates !== undefined ? overrideParams.collapse_duplicates : state.collapseDuplicates;

      setState((prev) => ({
        ...prev,
        query: trimmedQuery,
        mode: targetMode,
        chatId: targetChatId,
        limit: targetLimit,
        collapseDuplicates: targetCollapse,
        isLoading: true,
        error: null,
        degradedNotice: null,
        hasSearched: true,
      }));

      const reqPayload: TenantSearchRequest = {
        query: trimmedQuery,
        mode: targetMode,
        chat_id: targetChatId,
        limit: targetLimit,
        collapse_duplicates: targetCollapse,
        start_date: startDate,
        end_date: endDate,
      };

      try {
        const resp: TenantSearchResponse = await executeTenantSearch(reqPayload, controller.signal);

        // Stale-response protection: ignore response if a newer search has started
        if (thisRequestId !== requestIdRef.current) {
          return;
        }

        setState((prev) => ({
          ...prev,
          results: resp.results || [],
          totalResults: resp.total_results || 0,
          isLoading: false,
          error: null,
          degradedNotice: resp.is_incomplete ? 'Search ceiling reached (500 candidate vectors inspected). Some older results may be omitted.' : null,
        }));
      } catch (err: unknown) {
        // Ignore aborted requests
        if (thisRequestId !== requestIdRef.current) {
          return;
        }

        if (err instanceof DOMException && err.name === 'AbortError') {
          return;
        }

        let userMsg = 'Search failed. Please try again.';
        if (err instanceof ApiClientError) {
          if (err.status === 401) {
            userMsg = 'Session expired. Please sign in again.';
          } else if (err.status === 403) {
            userMsg = 'You are not authorized to search this chat.';
          } else if (err.status === 503) {
            userMsg = 'Semantic search is temporarily unavailable. Try keyword mode.';
          } else if (err.message) {
            userMsg = err.message;
          }
        } else if (err instanceof Error) {
          userMsg = err.message;
        }

        setState((prev) => ({
          ...prev,
          results: [],
          totalResults: 0,
          isLoading: false,
          error: userMsg,
        }));
      }
    },
    [state]
  );

  const setQuery = useCallback((q: string) => {
    setState((prev) => ({ ...prev, query: q, error: null }));
  }, []);

  const setMode = useCallback((m: SearchModeOption) => {
    setState((prev) => ({ ...prev, mode: m }));
  }, []);

  const setChatId = useCallback((c: string | null) => {
    setState((prev) => ({ ...prev, chatId: c }));
  }, []);

  const setDateRange = useCallback((dr: DateRangeState) => {
    setState((prev) => ({ ...prev, dateRange: dr }));
  }, []);

  const setLimit = useCallback((l: number) => {
    setState((prev) => ({ ...prev, limit: l }));
  }, []);

  const resetSearch = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    requestIdRef.current++;
    setState({
      query: '',
      mode: 'hybrid',
      chatId: null,
      dateRange: { preset: 'any', startDate: null, endDate: null },
      limit: 20,
      collapseDuplicates: true,
      results: [],
      totalResults: 0,
      isLoading: false,
      error: null,
      hasSearched: false,
      degradedNotice: null,
    });
  }, []);

  return {
    ...state,
    setQuery,
    setMode,
    setChatId,
    setDateRange,
    setLimit,
    executeSearch,
    resetSearch,
  };
}
