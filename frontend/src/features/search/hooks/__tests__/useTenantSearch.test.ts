import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { renderHook, act } from '@testing-library/react';
import { useTenantSearch } from '../useTenantSearch';
import * as searchApi from '../../api/searchApi';
import { ApiClientError } from '../../../../lib/api/client';

describe('useTenantSearch hook', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('initializes with default search state', () => {
    const { result } = renderHook(() => useTenantSearch(1001));

    expect(result.current.query).toBe('');
    expect(result.current.mode).toBe('hybrid');
    expect(result.current.chatId).toBeNull();
    expect(result.current.limit).toBe(20);
    expect(result.current.results).toEqual([]);
    expect(result.current.totalResults).toBe(0);
    expect(result.current.isLoading).toBe(false);
    expect(result.current.error).toBeNull();
    expect(result.current.hasSearched).toBe(false);
  });

  it('rejects empty and whitespace-only queries without making API calls', async () => {
    const searchSpy = vi.spyOn(searchApi, 'executeTenantSearch');
    const { result } = renderHook(() => useTenantSearch(1001));

    await act(async () => {
      await result.current.executeSearch({ query: '   ' });
    });

    expect(searchSpy).not.toHaveBeenCalled();
    expect(result.current.error).toBe('Please enter a search query.');
    expect(result.current.isLoading).toBe(false);
  });

  it('rejects queries exceeding 500 characters', async () => {
    const searchSpy = vi.spyOn(searchApi, 'executeTenantSearch');
    const { result } = renderHook(() => useTenantSearch(1001));

    await act(async () => {
      await result.current.executeSearch({ query: 'a'.repeat(501) });
    });

    expect(searchSpy).not.toHaveBeenCalled();
    expect(result.current.error).toBe('Search query must be 500 characters or fewer.');
  });

  it('rejects reversed date range where start date is after end date', async () => {
    const searchSpy = vi.spyOn(searchApi, 'executeTenantSearch');
    const { result } = renderHook(() => useTenantSearch(1001));

    await act(async () => {
      await result.current.executeSearch({
        query: 'test query',
        start_date: '2026-11-20T00:00:00Z',
        end_date: '2026-11-10T00:00:00Z',
      });
    });

    expect(searchSpy).not.toHaveBeenCalled();
    expect(result.current.error).toBe('Start date cannot be after end date.');
  });

  it('successfully executes search and populates results', async () => {
    const mockResults = [
      {
        message_id: 'msg_1',
        telegram_message_id: 101,
        chat_id: 'chat_1',
        chat_title: 'Engineering Updates',
        message_preview: 'Distributed consensus implementation',
        message_date: '2026-11-24T12:00:00Z',
        original_telegram_link: 'https://t.me/c/12345/101',
        retrieval_score: 0.95,
        retrieval_source: 'hybrid',
        duplicate_count: 1,
      },
    ];

    vi.spyOn(searchApi, 'executeTenantSearch').mockResolvedValueOnce({
      query: 'consensus',
      total_results: 1,
      results: mockResults,
    });

    const { result } = renderHook(() => useTenantSearch(1001));

    await act(async () => {
      result.current.setQuery('consensus');
    });

    await act(async () => {
      await result.current.executeSearch();
    });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.error).toBeNull();
    expect(result.current.totalResults).toBe(1);
    expect(result.current.results).toEqual(mockResults);
    expect(result.current.hasSearched).toBe(true);
  });

  it('stale-response protection: Search A does not overwrite newer Search B', async () => {
    let resolveSearchA: (val: any) => void = () => {};
    let resolveSearchB: (val: any) => void = () => {};

    const promiseA = new Promise((res) => {
      resolveSearchA = res;
    });
    const promiseB = new Promise((res) => {
      resolveSearchB = res;
    });

    const searchSpy = vi.spyOn(searchApi, 'executeTenantSearch');
    searchSpy.mockImplementationOnce(() => promiseA as any);
    searchSpy.mockImplementationOnce(() => promiseB as any);

    const { result } = renderHook(() => useTenantSearch(1001));

    // Start Search A
    act(() => {
      result.current.executeSearch({ query: 'Search A' });
    });

    // Start Search B immediately afterward
    act(() => {
      result.current.executeSearch({ query: 'Search B' });
    });

    // Resolve Search B first
    await act(async () => {
      resolveSearchB({
        query: 'Search B',
        total_results: 1,
        results: [
          {
            message_id: 'b_1',
            telegram_message_id: 2,
            chat_id: 'c_1',
            chat_title: 'Chat B',
            message_preview: 'Result B',
            message_date: '2026-11-24T12:00:00Z',
            original_telegram_link: null,
            retrieval_score: 0.8,
            retrieval_source: 'semantic',
          },
        ],
      });
    });

    expect(result.current.results[0].message_id).toBe('b_1');

    // Now resolve Search A late
    await act(async () => {
      resolveSearchA({
        query: 'Search A',
        total_results: 1,
        results: [
          {
            message_id: 'a_1',
            telegram_message_id: 1,
            chat_id: 'c_1',
            chat_title: 'Chat A',
            message_preview: 'Result A (Out of order)',
            message_date: '2026-11-24T11:00:00Z',
            original_telegram_link: null,
            retrieval_score: 0.9,
            retrieval_source: 'bm25',
          },
        ],
      });
    });

    // Verify Search A was rejected; Search B remains authoritative
    expect(result.current.results[0].message_id).toBe('b_1');
  });

  it('account-switch isolation: switches accounts and clears private search state', async () => {
    const { result, rerender } = renderHook(({ accountId }) => useTenantSearch(accountId), {
      initialProps: { accountId: 1001 },
    });

    vi.spyOn(searchApi, 'executeTenantSearch').mockResolvedValueOnce({
      query: 'private notes',
      total_results: 1,
      results: [
        {
          message_id: 'priv_1',
          telegram_message_id: 1,
          chat_id: 'c_priv',
          chat_title: 'Private Chat',
          message_preview: 'Secret Alice Content',
          message_date: '2026-11-24T12:00:00Z',
          original_telegram_link: null,
          retrieval_score: 0.99,
          retrieval_source: 'hybrid',
        },
      ],
    });

    await act(async () => {
      await result.current.executeSearch({ query: 'private notes' });
    });

    expect(result.current.results.length).toBe(1);

    // Switch account to Bob (2002)
    rerender({ accountId: 2002 });

    // Assert all private state from Account Alice was wiped
    expect(result.current.results).toEqual([]);
    expect(result.current.query).toBe('');
    expect(result.current.totalResults).toBe(0);
    expect(result.current.hasSearched).toBe(false);
  });

  it('handles backend error status codes gracefully', async () => {
    vi.spyOn(searchApi, 'executeTenantSearch').mockRejectedValueOnce(
      new ApiClientError('Semantic search is temporarily unavailable.', 503, 'Service Unavailable')
    );

    const { result } = renderHook(() => useTenantSearch(1001));

    await act(async () => {
      await result.current.executeSearch({ query: 'error test' });
    });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.error).toBe('Semantic search is temporarily unavailable. Try keyword mode.');
    expect(result.current.results).toEqual([]);
  });
});
