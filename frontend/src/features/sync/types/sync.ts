/**
 * Typed contracts for Telegram Chat Discovery, User Consent, and Synchronization.
 */

export interface TelegramChatDTO {
  chat_id: string;
  telegram_chat_id: number;
  title: string;
  chat_type: 'channel' | 'supergroup' | 'group' | 'private' | string;
  selected_for_sync: boolean;
  last_synced_at: string | null;
  status: 'pending' | 'syncing' | 'synced' | 'failed' | 'disabled' | string;
}

export interface ChatListResponse {
  total_chats: number;
  chats: TelegramChatDTO[];
}

export interface ChatSelectionRequest {
  chat_ids: string[];
  selected: boolean;
}

export interface ChatSelectionResponse {
  updated_count: number;
  status: string;
}

export interface SyncJobDTO {
  job_id: string;
  status:
    | 'pending'
    | 'running'
    | 'completed'
    | 'failed'
    | 'cancelled'
    | 'waiting_rate_limit'
    | 'waiting_retry'
    | 'cancelling'
    | string;
  started_at: string;
  finished_at: string | null;
  error_code: string | null;
  selected_chat_count?: number;
  completed_chat_count?: number;
  committed_message_count?: number;
  next_retry_at?: string | null;
  retry_count?: number;
  updated_at?: string | null;
  flood_retry_count?: number;
  transient_retry_count?: number;
  max_retries?: number;
  recovery_count?: number;
  lease_expires_at?: string | null;
}

export interface SyncStartRequest {
  force_full_sync?: boolean;
}

export interface SyncJobResponse {
  job: SyncJobDTO;
  message: string;
}

export interface SyncStatusResponse {
  is_syncing: boolean;
  current_job: SyncJobDTO | null;
  recent_jobs: SyncJobDTO[];
}

export interface SyncCancelRequest {
  job_id: string;
}

export interface SyncCancelResponse {
  job_id: string;
  status: string;
}
