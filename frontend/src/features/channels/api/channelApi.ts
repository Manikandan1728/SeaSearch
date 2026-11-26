/**
 * Channels API module for discovering indexed Telegram channels.
 */

import { apiClient } from '../../../lib/api/client';
import { ChannelListResponse } from '../types/channel';

export async function fetchChannels(signal?: AbortSignal): Promise<ChannelListResponse> {
  return apiClient<ChannelListResponse>('/api/v1/channels', {
    method: 'GET',
    signal,
  });
}
