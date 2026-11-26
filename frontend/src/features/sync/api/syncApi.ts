/**
 * API client methods for chat discovery, consent management, and sync operations.
 */

import { apiClient } from '../../../lib/api/client';
import type {
  ChatListResponse,
  ChatSelectionRequest,
  ChatSelectionResponse,
  SyncCancelRequest,
  SyncCancelResponse,
  SyncJobResponse,
  SyncStartRequest,
  SyncStatusResponse,
} from '../types/sync';

export const syncApi = {
  /**
   * List all Telegram chats discovered for the tenant.
   */
  async getChats(): Promise<ChatListResponse> {
    return apiClient<ChatListResponse>('/api/chats', { method: 'GET' });
  },

  /**
   * Trigger discovery of accessible Telegram chats.
   */
  async discoverChats(): Promise<ChatListResponse> {
    return apiClient<ChatListResponse>('/api/chats/discover', { method: 'POST' });
  },

  /**
   * Update chat selection consent.
   */
  async updateSelection(chatIds: string[], selected: boolean): Promise<ChatSelectionResponse> {
    return apiClient<ChatSelectionResponse>('/api/chats/selection', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        chat_ids: chatIds,
        selected,
      } as ChatSelectionRequest),
    });
  },

  /**
   * Start automatic account-wide synchronization.
   */
  async autoStartSync(): Promise<SyncJobResponse> {
    return apiClient<SyncJobResponse>('/api/sync/auto-start', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
    });
  },

  /**
   * Start a synchronization job for selected chats.
   */
  async startSync(forceFullSync = false): Promise<SyncJobResponse> {
    return apiClient<SyncJobResponse>('/api/sync/start', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        force_full_sync: forceFullSync,
      } as SyncStartRequest),
    });
  },

  /**
   * Get ongoing and recent synchronization job status.
   */
  async getSyncStatus(): Promise<SyncStatusResponse> {
    return apiClient<SyncStatusResponse>('/api/sync/status', { method: 'GET' });
  },

  /**
   * Cancel an ongoing sync job.
   */
  async cancelSync(jobId: string): Promise<SyncCancelResponse> {
    return apiClient<SyncCancelResponse>('/api/sync/cancel', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        job_id: jobId,
      } as SyncCancelRequest),
    });
  },
};
