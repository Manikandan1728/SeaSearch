/**
 * SeaSearch Chat Selection & Consent Page (/chats).
 * Enables users to discover accessible Telegram channels/groups and explicitly
 * authorize which chats are synchronized. Enforces fail-closed consent.
 * Styled with Rose + Warm White theme.
 */

import React, { useEffect, useState } from 'react';
import { syncApi } from '../features/sync/api/syncApi';
import type { TelegramChatDTO } from '../features/sync/types/sync';
import { Button } from '../components/ui/Button';
import { Spinner } from '../components/ui/Spinner';
import {
  ArrowLeft,
  ArrowRight,
  Bookmark,
  CheckCircle2,
  CheckSquare,
  Compass,
  Lock,
  MessageSquare,
  Radio,
  Search,
  ShieldCheck,
  Square,
  Users,
  X,
} from 'lucide-react';

interface ChatSelectionPageProps {
  onNavigate: (to: string) => void;
}

export const ChatSelectionPage: React.FC<ChatSelectionPageProps> = ({ onNavigate }) => {
  const [chats, setChats] = useState<TelegramChatDTO[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [isDiscovering, setIsDiscovering] = useState<boolean>(false);
  const [isUpdating, setIsUpdating] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);

  // Search and filter state
  const [searchTerm, setSearchTerm] = useState<string>('');
  const [typeFilter, setTypeFilter] = useState<'all' | 'private' | 'channel' | 'group'>('all');

  const fetchChats = async () => {
    try {
      setIsLoading(true);
      setError(null);
      const res = await syncApi.getChats();
      setChats(res.chats);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to load chats.');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    fetchChats();
  }, []);

  const handleDiscover = async () => {
    try {
      setIsDiscovering(true);
      setError(null);
      setFeedback(null);
      const res = await syncApi.discoverChats();
      setChats(res.chats);
      setFeedback(`Discovered ${res.total_chats} Telegram chats.`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Discovery failed.');
    } finally {
      setIsDiscovering(false);
    }
  };

  const handleToggleChat = async (chat: TelegramChatDTO) => {
    const nextSelected = !chat.selected_for_sync;
    try {
      setIsUpdating(true);
      setError(null);
      setFeedback(null);

      // In 1-chat pilot mode: if selecting a new chat, deselect any currently selected chat first
      if (nextSelected) {
        const currentlySelected = chats.filter((c) => c.selected_for_sync && c.chat_id !== chat.chat_id);
        for (const prev of currentlySelected) {
          await syncApi.updateSelection([prev.chat_id], false);
        }
      }

      await syncApi.updateSelection([chat.chat_id], nextSelected);
      setChats((prev) =>
        prev.map((c) => {
          if (c.chat_id === chat.chat_id) {
            return { ...c, selected_for_sync: nextSelected };
          }
          if (nextSelected && c.selected_for_sync) {
            return { ...c, selected_for_sync: false };
          }
          return c;
        })
      );

      if (nextSelected) {
        setFeedback(`Authorized "${chat.title}" for synchronization.`);
      } else {
        setFeedback(`Deselected "${chat.title}".`);
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to update selection.');
    } finally {
      setIsUpdating(false);
    }
  };

  const handleBulkSelection = async (selected: boolean) => {
    if (chats.length === 0) return;
    try {
      setIsUpdating(true);
      setError(null);
      setFeedback(null);

      if (selected) {
        const firstChat = chats[0];
        await syncApi.updateSelection([firstChat.chat_id], true);
        setChats((prev) =>
          prev.map((c, idx) => ({ ...c, selected_for_sync: idx === 0 }))
        );
        setFeedback(`Selected "${firstChat.title}" (Pilot limit: 1 chat).`);
      } else {
        const selectedIds = chats.filter((c) => c.selected_for_sync).map((c) => c.chat_id);
        if (selectedIds.length > 0) {
          await syncApi.updateSelection(selectedIds, false);
        }
        setChats((prev) => prev.map((c) => ({ ...c, selected_for_sync: false })));
        setFeedback('All chats deselected.');
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Selection update failed.');
    } finally {
      setIsUpdating(false);
    }
  };

  const selectedCount = chats.filter((c) => c.selected_for_sync).length;

  const renderChatTypeIcon = (type: string) => {
    switch (type.toLowerCase()) {
      case 'channel':
        return <Radio className="w-4 h-4 text-primary" />;
      case 'supergroup':
      case 'group':
        return <Users className="w-4 h-4 text-text-secondary" />;
      default:
        return <Lock className="w-4 h-4 text-success" />;
    }
  };

  // Filtered and sorted list
  const filteredChats = chats
    .filter((c) => {
      if (typeFilter === 'private' && c.chat_type !== 'private') return false;
      if (typeFilter === 'channel' && c.chat_type !== 'channel') return false;
      if (typeFilter === 'group' && c.chat_type !== 'group' && c.chat_type !== 'supergroup') return false;

      if (searchTerm.trim()) {
        const query = searchTerm.toLowerCase().trim();
        return c.title.toLowerCase().includes(query);
      }
      return true;
    })
    .sort((a, b) => {
      if (a.selected_for_sync && !b.selected_for_sync) return -1;
      if (!a.selected_for_sync && b.selected_for_sync) return 1;

      const aSaved = a.title.toLowerCase().includes('saved messages');
      const bSaved = b.title.toLowerCase().includes('saved messages');
      if (aSaved && !bSaved) return -1;
      if (!aSaved && bSaved) return 1;

      return a.title.localeCompare(b.title);
    });

  return (
    <div className="min-h-screen flex flex-col bg-background text-text-main font-sans">
      {/* Top Header */}
      <header className="border-b border-border bg-surface/90 backdrop-blur sticky top-0 z-20 px-4 sm:px-8 py-3.5 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <button
            onClick={() => onNavigate('/dashboard')}
            className="p-1.5 rounded-lg text-text-muted hover:text-text-main hover:bg-surface-subtle transition"
            title="Back to Dashboard"
          >
            <ArrowLeft className="w-5 h-5" />
          </button>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-bold text-base text-text-main tracking-tight">Telegram Chat Discovery</span>
              <span className="text-[10px] uppercase font-semibold px-1.5 py-0.5 rounded bg-primary-tint text-primary border border-rose-200">
                Consent Required
              </span>
            </div>
            <span className="text-xs text-text-muted">
              Select 1 channel or chat to synchronize during pilot
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant="secondary"
            size="sm"
            onClick={handleDiscover}
            isLoading={isDiscovering}
            className="flex items-center gap-1.5 text-xs"
          >
            <Compass className="w-3.5 h-3.5 text-primary" />
            <span>Discover Chats</span>
          </Button>

          <Button
            variant="primary"
            size="sm"
            onClick={() => onNavigate('/sync')}
            disabled={selectedCount === 0 || isUpdating}
            className="flex items-center gap-1.5 text-xs"
          >
            <span>Proceed to Sync ({selectedCount})</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </Button>
        </div>
      </header>

      {/* Main Container */}
      <main className="flex-1 max-w-5xl w-full mx-auto px-4 sm:px-8 py-8 flex flex-col gap-6">
        {/* User Consent & Privacy Notice */}
        <div className="p-4 rounded-xl bg-surface border border-border flex items-start gap-3 text-text-secondary text-xs shadow-xs">
          <ShieldCheck className="w-5 h-5 shrink-0 text-primary mt-0.5" />
          <div className="flex-1">
            <span className="font-semibold text-text-main block text-sm">
              Strict User Consent Enforcement
            </span>
            <p className="mt-0.5 text-text-muted leading-relaxed">
              SeaSearch strictly respects your privacy. No messages or channels are accessed, synchronized, or indexed without your explicit opt-in. Only the chat selected below will have its messages downloaded into your personal tenant storage. Revoking consent at any time immediately stops synchronization.
            </p>
          </div>
        </div>

        {/* Feedback / Error Alerts */}
        {error && (
          <div className="p-3.5 rounded-lg bg-rose-50 border border-rose-200 text-error text-xs flex items-center justify-between shadow-xs">
            <span>{error}</span>
            <button onClick={() => setError(null)} className="text-error hover:text-red-800 ml-2 font-bold">&times;</button>
          </div>
        )}
        {feedback && (
          <div className="p-3.5 rounded-lg bg-success-tint border border-teal-200 text-success text-xs flex items-center justify-between shadow-xs">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 text-success" />
              <span>{feedback}</span>
            </div>
            <button onClick={() => setFeedback(null)} className="text-success hover:text-teal-800 ml-2 font-bold">&times;</button>
          </div>
        )}

        {/* Action Controls & Stats */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 bg-surface p-4 rounded-xl border border-border shadow-xs">
          <div>
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold text-text-main">Discovered Chats ({chats.length})</span>
              <span className="text-[10px] uppercase font-semibold px-2 py-0.5 rounded bg-primary-tint text-primary border border-rose-200">
                Pilot: 1 Chat Max
              </span>
            </div>
            <p className="text-xs text-text-muted mt-0.5">
              {selectedCount === 1 ? (
                <span className="text-primary font-medium">1 chat authorized for sync</span>
              ) : (
                <span>No chat selected. Select 1 chat below to proceed to synchronization.</span>
              )}
            </p>
          </div>

          <div className="flex items-center gap-2">
            {selectedCount > 0 && (
              <button
                onClick={() => handleBulkSelection(false)}
                disabled={isUpdating}
                className="text-xs px-3 py-1.5 rounded-lg bg-surface hover:bg-surface-subtle text-text-secondary transition disabled:opacity-50 flex items-center gap-1.5 border border-border-strong"
              >
                <Square className="w-3.5 h-3.5" />
                <span>Deselect All</span>
              </button>
            )}
          </div>
        </div>

        {/* Search & Filters */}
        {chats.length > 0 && (
          <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3">
            {/* Search Input */}
            <div className="relative flex-1">
              <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-text-muted" />
              <input
                type="text"
                placeholder="Search chats by name..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className="w-full pl-9 pr-8 py-2 bg-surface border border-border-strong rounded-lg text-xs text-text-main placeholder-text-muted focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary transition shadow-xs"
              />
              {searchTerm && (
                <button
                  onClick={() => setSearchTerm('')}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-text-muted hover:text-text-main"
                  title="Clear search"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>

            {/* Type Filter Buttons */}
            <div className="flex items-center gap-1.5 overflow-x-auto pb-1 sm:pb-0">
              {(['all', 'private', 'channel', 'group'] as const).map((t) => (
                <button
                  key={t}
                  onClick={() => setTypeFilter(t)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium transition capitalize whitespace-nowrap ${
                    typeFilter === t
                      ? 'bg-primary-tint text-primary border border-rose-200 font-semibold shadow-xs'
                      : 'bg-surface hover:bg-surface-subtle text-text-muted hover:text-text-main border border-border'
                  }`}
                >
                  {t === 'all' ? 'All Types' : t === 'private' ? 'Private' : t === 'channel' ? 'Channels' : 'Groups'}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Chats List Table / View */}
        {isLoading ? (
          <div className="py-16 flex flex-col items-center justify-center text-text-muted">
            <Spinner size="lg" />
            <span className="mt-3 text-xs">Loading discovered Telegram chats...</span>
          </div>
        ) : chats.length === 0 ? (
          <div className="bg-surface border border-border rounded-2xl p-12 text-center flex flex-col items-center shadow-xs">
            <div className="w-12 h-12 rounded-xl bg-primary-tint border border-rose-200 flex items-center justify-center text-primary mb-3">
              <MessageSquare className="w-6 h-6" />
            </div>
            <h3 className="text-sm font-semibold text-text-main">No Telegram Chats Discovered Yet</h3>
            <p className="text-xs text-text-muted max-w-sm mt-1 mb-5">
              Click &quot;Discover Chats&quot; to fetch the list of channels and discussion groups accessible by your account.
            </p>
            <Button
              variant="primary"
              size="sm"
              onClick={handleDiscover}
              isLoading={isDiscovering}
              className="text-xs"
            >
              Discover Accessible Chats
            </Button>
          </div>
        ) : filteredChats.length === 0 ? (
          <div className="bg-surface border border-border rounded-2xl p-8 text-center text-text-muted text-xs shadow-xs">
            No chats matched your search filter &quot;{searchTerm}&quot;.
          </div>
        ) : (
          <div className="flex flex-col gap-2.5">
            {filteredChats.map((chat) => {
              const isSavedMessages = chat.title.toLowerCase().includes('saved messages');
              return (
                <div
                  key={chat.chat_id}
                  onClick={() => handleToggleChat(chat)}
                  className={`p-4 rounded-xl border transition-all cursor-pointer flex items-center justify-between gap-4 shadow-xs ${
                    chat.selected_for_sync
                      ? 'bg-primary-tint/30 border-primary ring-1 ring-primary/30'
                      : isSavedMessages
                      ? 'bg-surface border-amber-200/80 hover:bg-surface-subtle'
                      : 'bg-surface border-border hover:bg-surface-subtle hover:border-border-strong'
                  }`}
                >
                  {/* Left: Checkbox + Title & Type */}
                  <div className="flex items-center gap-3.5 min-w-0">
                    <div className="text-primary shrink-0">
                      {chat.selected_for_sync ? (
                        <CheckSquare className="w-5 h-5 text-primary" />
                      ) : (
                        <Square className="w-5 h-5 text-border-strong" />
                      )}
                    </div>
                    <div className="min-w-0">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="font-semibold text-sm text-text-main truncate">{chat.title}</span>
                        {isSavedMessages && (
                          <span className="flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-full bg-amber-50 text-amber-700 border border-amber-200 font-medium">
                            <Bookmark className="w-3 h-3" />
                            <span>Recommended for Pilot</span>
                          </span>
                        )}
                        <span className="flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-full bg-surface-subtle border border-border text-text-secondary">
                          {renderChatTypeIcon(chat.chat_type)}
                          <span className="capitalize">{chat.chat_type}</span>
                        </span>
                      </div>
                    </div>
                  </div>

                  {/* Right: Status & Last Synced */}
                  <div className="flex items-center gap-3 shrink-0 text-right">
                    <div>
                      <span
                        className={`text-[10px] uppercase font-bold px-2 py-0.5 rounded ${
                          chat.status === 'synced'
                            ? 'bg-success-tint text-success border border-teal-200'
                            : chat.status === 'syncing'
                            ? 'bg-primary-tint text-primary border border-rose-200'
                            : chat.status === 'failed'
                            ? 'bg-rose-50 text-error border border-rose-200'
                            : 'bg-surface-subtle text-text-muted border border-border'
                        }`}
                      >
                        {chat.status}
                      </span>
                      {chat.last_synced_at && (
                        <span className="block text-[10px] text-text-muted mt-0.5">
                          Synced {new Date(chat.last_synced_at).toLocaleDateString()}
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </main>
    </div>
  );
};
