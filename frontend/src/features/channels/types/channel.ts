/**
 * TypeScript types for Channels API matching backend/app/api/routes/channels.py
 */

export interface ChannelItem {
  channel_id: string;
  channel_title: string | null;
  channel_username: string | null;
  message_count: number;
}

export interface ChannelListResponse {
  total_channels: number;
  channels: ChannelItem[];
}
