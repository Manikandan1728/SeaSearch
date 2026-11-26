import React from 'react';
import { ChannelItem } from '../types/channel';
import { Radio } from 'lucide-react';

export interface ChannelFilterSelectProps {
  channels: ChannelItem[];
  selectedChannelId: string | null;
  onSelectChannel: (channelId: string | null) => void;
  isLoading?: boolean;
  disabled?: boolean;
}

export const ChannelFilterSelect: React.FC<ChannelFilterSelectProps> = ({
  channels,
  selectedChannelId,
  onSelectChannel,
  isLoading = false,
  disabled = false,
}) => {
  return (
    <div className="flex items-center gap-2">
      <label htmlFor="channel-filter-select" className="text-xs font-semibold text-text-muted uppercase tracking-wider flex items-center gap-1.5">
        <Radio className="h-3.5 w-3.5 text-text-muted" />
        <span>Channel:</span>
      </label>
      <select
        id="channel-filter-select"
        value={selectedChannelId || ''}
        onChange={(e) => onSelectChannel(e.target.value ? e.target.value : null)}
        disabled={disabled || isLoading}
        aria-label="Filter by Telegram channel"
        className="text-xs rounded-lg border border-border-strong bg-surface px-2.5 py-1.5 font-medium text-text-main shadow-xs focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary disabled:opacity-50"
      >
        <option value="">All Channels (10,000 messages)</option>
        {channels.map((ch) => (
          <option key={ch.channel_id} value={ch.channel_id}>
            {ch.channel_title || `@${ch.channel_username}`} ({ch.message_count.toLocaleString()})
          </option>
        ))}
      </select>
    </div>
  );
};
