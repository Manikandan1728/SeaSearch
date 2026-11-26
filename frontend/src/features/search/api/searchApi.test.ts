import { describe, it, expect, vi, beforeEach } from 'vitest';
import { searchMessages } from './searchApi';
import { mockSearchResponse } from '../../../test/mocks/searchMockData';

describe('searchMessages', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('calls /api/v1/search with default hybrid parameters', async () => {
    const fetchSpy = vi.spyOn(global, 'fetch').mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => mockSearchResponse,
    } as Response);

    const result = await searchMessages({ q: 'asyncio' });

    expect(result).toEqual(mockSearchResponse);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    const calledUrl = fetchSpy.mock.calls[0][0] as string;
    expect(calledUrl).toContain('q=asyncio');
    expect(calledUrl).toContain('mode=hybrid');
    expect(calledUrl).toContain('top_k=10');
    expect(calledUrl).toContain('collapse_duplicates=true');
  });

  it('passes channel_id and custom search mode when specified', async () => {
    const fetchSpy = vi.spyOn(global, 'fetch').mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => mockSearchResponse,
    } as Response);

    await searchMessages({ q: 'docker', mode: 'bm25', top_k: 25, channel_id: 'chan_devops' });

    const calledUrl = fetchSpy.mock.calls[0][0] as string;
    expect(calledUrl).toContain('mode=bm25');
    expect(calledUrl).toContain('top_k=25');
    expect(calledUrl).toContain('channel_id=chan_devops');
  });
});
