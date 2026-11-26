/**
 * frontend/src/features/search/components/ChatFilter.tsx
 * Styled with Rose + Warm White theme tokens:
 * Subtle warm-neutral chips, rose-tinted selected chips, consistent dropdown styling.
 */

import React, { useEffect, useState } from 'react';
import { MessageSquare } from 'lucide-react';
import { syncApi } from '../../sync/api/syncApi';
import type { TelegramChatDTO } from '../../sync/types/sync';

export interface ChatFilterProps {
  selectedChatId: string | null;
  onChange: (chatId: string | null) => void;
  disabled?: boolean;
}

export const ChatFilter: React.FC<ChatFilterProps> = ({
  selectedChatId,
  onChange,
  disabled = false,
}) => {
  const [chats, setChats] = useState<TelegramChatDTO[]>([]);
  const [typeFilter, setTypeFilter] = useState<string>('all');
  const [isLoading, setIsLoading] = useState<boolean>(true);

  useEffect(() => {
    let isMounted = true;
    setIsLoading(true);

    syncApi
      .getChats()
      .then((res) => {
        if (!isMounted) return;
        const allChats = res.chats || [];
        setChats(allChats);

        // If the previously selected chat is no longer present, clear it
        if (selectedChatId && !allChats.some((c) => c.chat_id === selectedChatId)) {
          onChange(null);
        }
      })
      .catch(() => {
        if (isMounted) setChats([]);
      })
      .finally(() => {
        if (isMounted) setIsLoading(false);
      });

    return () => {
      isMounted = false;
    };
  }, [selectedChatId, onChange]);

  const filteredChats = chats.filter((c) => {
    if (typeFilter === 'all') return true;
    if (typeFilter === 'saved') return c.title.toLowerCase().includes('saved messages');
    return c.chat_type === typeFilter;
  });

  return (
    <div className="relative inline-flex items-center gap-2">
      {/* Category Filter Pills */}
      <div className="hidden sm:inline-flex items-center bg-surface-subtle border border-border rounded-xl p-0.5 text-[11px]">
        {(['all', 'channel', 'group', 'private', 'saved'] as const).map((t) => (
          <button
            key={t}
            type="button"
            onClick={() => setTypeFilter(t)}
            disabled={disabled}
            className={`px-2.5 py-1 rounded-lg font-medium transition ${
              typeFilter === t
                ? 'bg-primary-tint text-primary font-semibold border border-rose-200 shadow-xs'
                : 'text-text-muted hover:text-text-main'
            }`}
          >
            {t === 'all'
              ? 'All'
              : t === 'channel'
              ? 'Channels'
              : t === 'group'
              ? 'Groups'
              : t === 'private'
              ? 'Private'
              : 'Saved'}
          </button>
        ))}
      </div>

      {/* Dropdown Selector */}
      <div className="flex items-center gap-1.5 px-3 py-1.5 bg-surface border border-border-strong rounded-xl text-xs text-text-main shadow-xs">
        <MessageSquare className="w-3.5 h-3.5 text-primary shrink-0" />
        <select
          id="chat-filter-select"
          value={selectedChatId || ''}
          onChange={(e) => onChange(e.target.value ? e.target.value : null)}
          disabled={disabled || isLoading}
          className="bg-transparent text-text-main text-xs font-medium focus:outline-none cursor-pointer pr-4 disabled:opacity-50 disabled:cursor-not-allowed max-w-[200px] truncate"
        >
          <option value="" className="bg-surface text-text-main">
            {typeFilter === 'all' ? `All Chats (${chats.length})` : `Filtered Chats (${filteredChats.length})`}
          </option>
          {filteredChats.map((c) => (
            <option key={c.chat_id} value={c.chat_id} className="bg-surface text-text-main">
              {c.title}
            </option>
          ))}
        </select>
      </div>
    </div>
  );
};
