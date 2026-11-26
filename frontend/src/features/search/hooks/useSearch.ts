/**
 * Custom React hook for managing search state and executing queries.
 */

import { useState, useRef, useCallback, useEffect } from 'react';
import { searchMessages } from '../api/searchApi';
import { HybridSearchResponse, SearchMode, SearchQueryParams } from '../types/search';
import { ApiClientError } from '../../../lib/api/client';

export interface UseSearchState {
  query: string;
  mode: SearchMode;
  channelId: string | null;
  topK: number;
  response: HybridSearchResponse | null;
  isLoading: boolean;
  error: string | null;
  hasSearched: boolean;
}

export function useSearch(initialMode: SearchMode = 'hybrid', initialTopK: number = 10) {
  const [state, setState] = useState<UseSearchState>({
    query: '',
    mode: initialMode,
    channelId: null,
    topK: initialTopK,
    response: null,
    isLoading: false,
    error: null,
    hasSearched: false,
  });

  const abortControllerRef = useRef<AbortController | null>(null);
  const requestIdRef = useRef<number>(0);

  // Cleanup abort controller on unmount
  useEffect(() => {
    return () => {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }
    };
  }, []);

  const executeSearch = useCallback(
    async (
      searchQuery: string,
      searchMode: SearchMode = state.mode,
      channelId: string | null = state.channelId,
      topK: number = state.topK,
      extraParams: Partial<SearchQueryParams> = {}
    ) => {
      const trimmedQuery = searchQuery.trim();

      if (!trimmedQuery) {
        setState((prev) => ({
          ...prev,
          query: searchQuery,
          error: 'Please enter a search query.',
          isLoading: false,
        }));
        return;
      }

      if (trimmedQuery.length > 500) {
        setState((prev) => ({
          ...prev,
          query: searchQuery,
          error: 'Search query must be 500 characters or fewer.',
          isLoading: false,
        }));
        return;
      }

      // Abort any preceding in-flight request
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }

      const controller = new AbortController();
      abortControllerRef.current = controller;
      const currentRequestId = ++requestIdRef.current;

      setState((prev) => ({
        ...prev,
        query: trimmedQuery,
        mode: searchMode,
        channelId,
        topK,
        isLoading: true,
        error: null,
        hasSearched: true,
      }));

      try {
        const resp = await searchMessages(
          {
            q: trimmedQuery,
            mode: searchMode,
            top_k: topK,
            channel_id: channelId || undefined,
            collapse_duplicates: true,
            ...extraParams,
          },
          controller.signal
        );

        if (currentRequestId !== requestIdRef.current) {
          return; // Discard superseded request
        }

        setState((prev) => ({
          ...prev,
          response: resp,
          isLoading: false,
          error: null,
        }));
      } catch (err: unknown) {
        if (currentRequestId !== requestIdRef.current) {
          return; // Discard superseded error
        }

        // If aborted, ignore
        if (err instanceof ApiClientError && err.status === 499) {
          return;
        }

        const message = err instanceof Error ? err.message : 'An unexpected error occurred while searching.';
        setState((prev) => ({
          ...prev,
          response: null,
          isLoading: false,
          error: message,
        }));
      }
    },
    [state.mode, state.channelId, state.topK]
  );

  const setMode = useCallback((newMode: SearchMode) => {
    setState((prev) => ({ ...prev, mode: newMode }));
  }, []);

  const setChannelId = useCallback((newChannelId: string | null) => {
    setState((prev) => ({ ...prev, channelId: newChannelId }));
  }, []);

  const setTopK = useCallback((newTopK: number) => {
    setState((prev) => ({ ...prev, topK: newTopK }));
  }, []);

  const clearSearch = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    setState((prev) => ({
      ...prev,
      query: '',
      response: null,
      isLoading: false,
      error: null,
      hasSearched: false,
    }));
  }, []);

  return {
    ...state,
    executeSearch,
    setMode,
    setChannelId,
    setTopK,
    clearSearch,
  };
}
