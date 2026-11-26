import { describe, it, expect, vi, beforeEach } from 'vitest';
import { apiClient, ApiClientError } from './client';

describe('apiClient', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('constructs correct query parameters and parses JSON', async () => {
    const mockData = { message: 'hello' };
    const fetchSpy = vi.spyOn(global, 'fetch').mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => mockData,
    } as Response);

    const result = await apiClient<typeof mockData>('/api/v1/test', {
      params: { q: 'python', limit: 10, flag: true, empty: null },
    });

    expect(result).toEqual(mockData);
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    const calledUrl = fetchSpy.mock.calls[0][0] as string;
    expect(calledUrl).toContain('/api/v1/test?');
    expect(calledUrl).toContain('q=python');
    expect(calledUrl).toContain('limit=10');
    expect(calledUrl).toContain('flag=true');
    expect(calledUrl).not.toContain('empty');
  });

  it('throws ApiClientError with server detail message on non-200 status', async () => {
    vi.spyOn(global, 'fetch').mockResolvedValueOnce({
      ok: false,
      status: 400,
      statusText: 'Bad Request',
      headers: new Headers({ 'content-type': 'application/json' }),
      json: async () => ({ detail: 'Query cannot be empty' }),
    } as Response);

    await expect(apiClient('/api/v1/search')).rejects.toThrow('Query cannot be empty');
  });

  it('handles network errors correctly', async () => {
    vi.spyOn(global, 'fetch').mockRejectedValueOnce(new TypeError('Failed to fetch'));

    await expect(apiClient('/api/v1/health')).rejects.toThrow(ApiClientError);
  });
});
