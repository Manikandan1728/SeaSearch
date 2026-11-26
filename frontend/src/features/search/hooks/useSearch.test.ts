import { describe, it, expect, vi, beforeEach } from 'vitest';
import { renderHook, act } from '@testing-library/react';
import { useSearch } from './useSearch';
import * as searchApi from '../api/searchApi';
import { mockSearchResponse } from '../../../test/mocks/searchMockData';

describe('useSearch', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('initializes with default state', () => {
    const { result } = renderHook(() => useSearch('hybrid'));
    expect(result.current.query).toBe('');
    expect(result.current.mode).toBe('hybrid');
    expect(result.current.isLoading).toBe(false);
    expect(result.current.error).toBeNull();
    expect(result.current.response).toBeNull();
    expect(result.current.hasSearched).toBe(false);
  });

  it('rejects empty query with an error message', async () => {
    const { result } = renderHook(() => useSearch());
    await act(async () => {
      await result.current.executeSearch('   ');
    });

    expect(result.current.error).toBe('Please enter a search query.');
    expect(result.current.isLoading).toBe(false);
  });

  it('successfully fetches and updates search results', async () => {
    vi.spyOn(searchApi, 'searchMessages').mockResolvedValueOnce(mockSearchResponse);

    const { result } = renderHook(() => useSearch());

    await act(async () => {
      await result.current.executeSearch('Python asyncio');
    });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.error).toBeNull();
    expect(result.current.hasSearched).toBe(true);
    expect(result.current.response).toEqual(mockSearchResponse);
  });

  it('handles API errors properly', async () => {
    vi.spyOn(searchApi, 'searchMessages').mockRejectedValueOnce(new Error('Backend connection failed'));

    const { result } = renderHook(() => useSearch());

    await act(async () => {
      await result.current.executeSearch('docker');
    });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.error).toBe('Backend connection failed');
    expect(result.current.response).toBeNull();
  });
});
