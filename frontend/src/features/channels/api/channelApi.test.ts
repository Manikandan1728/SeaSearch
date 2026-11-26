import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fetchChannels } from './channelApi';

describe('fetchChannels', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('calls /api/v1/channels and returns list of channels', async () => {
    const mockChannelsResponse = {
      total_channels: 2,
      channels: [
        {
          channel_id: 'chan_python_dev',
          channel_title: 'Python Developers',
          channel_username: 'python_dev',
          message_count: 1200,
        },
        {
          channel_id: 'chan_devops',
          channel_title: 'DevOps News',
          channel_username: 'devops_news',
          message_count: 850,
        },
      ],
    };

    const fetchSpy = vi.spyOn(global, 'fetch').mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => mockChannelsResponse,
    } as Response);

    const result = await fetchChannels();

    expect(result).toEqual(mockChannelsResponse);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    const calledUrl = fetchSpy.mock.calls[0][0] as string;
    expect(calledUrl).toContain('/api/v1/channels');
  });
});
