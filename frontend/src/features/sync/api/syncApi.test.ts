import { describe, it, expect, vi, beforeEach } from 'vitest';
import { syncApi } from './syncApi';

describe('syncApi', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('getChats calls GET /api/chats', async () => {
    const mockData = { total_chats: 1, chats: [] };
    const fetchSpy = vi.spyOn(global, 'fetch').mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => mockData,
    } as Response);

    const res = await syncApi.getChats();
    expect(res).toEqual(mockData);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    const calledUrl = fetchSpy.mock.calls[0][0] as string;
    expect(calledUrl).toContain('/api/chats');
  });

  it('discoverChats calls POST /api/chats/discover', async () => {
    const mockData = { total_chats: 2, chats: [] };
    const fetchSpy = vi.spyOn(global, 'fetch').mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => mockData,
    } as Response);

    const res = await syncApi.discoverChats();
    expect(res).toEqual(mockData);
    const calledUrl = fetchSpy.mock.calls[0][0] as string;
    expect(calledUrl).toContain('/api/chats/discover');
  });

  it('updateSelection calls POST /api/chats/selection with payload', async () => {
    const mockData = { updated_count: 2, status: 'ok' };
    const fetchSpy = vi.spyOn(global, 'fetch').mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => mockData,
    } as Response);

    const res = await syncApi.updateSelection(['chat-1', 'chat-2'], true);
    expect(res).toEqual(mockData);
    const options = fetchSpy.mock.calls[0][1] as RequestInit;
    expect(options.method).toBe('POST');
    expect(JSON.parse(options.body as string)).toEqual({
      chat_ids: ['chat-1', 'chat-2'],
      selected: true,
    });
  });

  it('startSync calls POST /api/sync/start', async () => {
    const mockData = {
      job: { job_id: 'j-1', status: 'completed', started_at: '2026-11-23', finished_at: '2026-11-23', error_code: null },
      message: 'Completed',
    };
    const fetchSpy = vi.spyOn(global, 'fetch').mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => mockData,
    } as Response);

    const res = await syncApi.startSync(true);
    expect(res).toEqual(mockData);
    const options = fetchSpy.mock.calls[0][1] as RequestInit;
    expect(JSON.parse(options.body as string)).toEqual({
      force_full_sync: true,
    });
  });

  it('getSyncStatus calls GET /api/sync/status', async () => {
    const mockData = { is_syncing: false, current_job: null, recent_jobs: [] };
    vi.spyOn(global, 'fetch').mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => mockData,
    } as Response);

    const res = await syncApi.getSyncStatus();
    expect(res.is_syncing).toBe(false);
  });

  it('cancelSync calls POST /api/sync/cancel with job_id', async () => {
    const mockData = { job_id: 'j-1', status: 'cancelled' };
    const fetchSpy = vi.spyOn(global, 'fetch').mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => mockData,
    } as Response);

    const res = await syncApi.cancelSync('j-1');
    expect(res.status).toBe('cancelled');
    const options = fetchSpy.mock.calls[0][1] as RequestInit;
    expect(JSON.parse(options.body as string)).toEqual({ job_id: 'j-1' });
  });
});
