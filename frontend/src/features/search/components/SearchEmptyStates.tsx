/**
 * frontend/src/features/search/components/SearchEmptyStates.tsx
 *
 * Dedicated user-facing states for SeaSearch with Rose + Warm White theme:
 * - Idle / Guidance state
 * - Loading Skeletons
 * - No Authorized Chats
 * - No Synchronized Messages
 * - No Matching Results
 * - Error & Recovery States
 */

import React from 'react';
import {
  Search,
  MessageSquare,
  RefreshCw,
  AlertTriangle,
  HelpCircle,
  RotateCcw,
} from 'lucide-react';
import { Button } from '../../../components/ui/Button';

export const SearchIdleState: React.FC = () => {
  return (
    <div className="p-10 rounded-2xl bg-surface border border-border text-center flex flex-col items-center max-w-xl mx-auto my-4 shadow-xs">
      <div className="w-14 h-14 rounded-2xl bg-primary-tint border border-rose-200 flex items-center justify-center text-primary mb-4">
        <Search className="w-7 h-7" />
      </div>
      <h3 className="text-base font-bold text-text-main tracking-tight">Search Your Telegram Knowledge</h3>
      <p className="text-xs text-text-muted mt-1.5 leading-relaxed max-w-md">
        Enter a query above to search your explicitly authorized Telegram messages. SeaSearch evaluates natural-language meaning via vector embeddings and exact keywords via SQLite FTS5 BM25.
      </p>

      <div className="mt-6 flex flex-wrap justify-center gap-2">
        <span className="text-[11px] text-text-muted font-medium self-center">Example queries:</span>
        {['deployment pipeline', 'database transactions', 'meeting notes', 'கணினி'].map((ex) => (
          <span
            key={ex}
            className="px-2.5 py-1 rounded-lg bg-surface-subtle border border-border text-text-secondary text-xs font-mono"
          >
            {ex}
          </span>
        ))}
      </div>
    </div>
  );
};

export const SearchLoadingSkeleton: React.FC = () => {
  return (
    <div className="flex flex-col gap-3.5 w-full animate-pulse" aria-live="polite" aria-busy="true">
      <div className="h-4 w-48 bg-surface-subtle rounded mb-2 border border-border" />
      {[1, 2, 3].map((i) => (
        <div key={i} className="p-5 rounded-xl border border-border bg-surface flex flex-col gap-3 shadow-xs">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="w-6 h-6 rounded-lg bg-primary-tint/50" />
              <div className="h-4 w-32 bg-surface-subtle rounded" />
            </div>
            <div className="h-3 w-20 bg-surface-subtle rounded" />
          </div>
          <div className="space-y-2 p-3 bg-surface-subtle rounded-lg border border-border/50">
            <div className="h-3.5 bg-border rounded w-full" />
            <div className="h-3.5 bg-border rounded w-4/5" />
          </div>
          <div className="flex justify-between items-center pt-1">
            <div className="h-4 w-24 bg-surface-subtle rounded-full" />
            <div className="h-4 w-28 bg-surface-subtle rounded" />
          </div>
        </div>
      ))}
      <span className="sr-only">Loading search results...</span>
    </div>
  );
};

export interface NoChatsStateProps {
  onNavigateChats: () => void;
}

export const NoChatsState: React.FC<NoChatsStateProps> = ({ onNavigateChats }) => {
  return (
    <div className="p-10 rounded-2xl bg-surface border border-border text-center flex flex-col items-center max-w-xl mx-auto my-4 shadow-xs">
      <div className="w-14 h-14 rounded-2xl bg-primary-tint border border-rose-200 flex items-center justify-center text-primary mb-4">
        <MessageSquare className="w-7 h-7" />
      </div>
      <h3 className="text-base font-bold text-text-main tracking-tight">No Telegram Chats Authorized</h3>
      <p className="text-xs text-text-muted mt-1.5 leading-relaxed max-w-md">
        You have not authorized any Telegram chats for synchronization yet. Before you can search, discover your accessible chats and grant explicit consent.
      </p>
      <div className="mt-6">
        <Button
          variant="primary"
          size="sm"
          onClick={onNavigateChats}
          className="text-xs px-4 py-2"
        >
          Select Telegram Chats
        </Button>
      </div>
    </div>
  );
};

export interface NoMessagesStateProps {
  onNavigateSync: () => void;
}

export const NoMessagesState: React.FC<NoMessagesStateProps> = ({ onNavigateSync }) => {
  return (
    <div className="p-10 rounded-2xl bg-surface border border-border text-center flex flex-col items-center max-w-xl mx-auto my-4 shadow-xs">
      <div className="w-14 h-14 rounded-2xl bg-primary-tint border border-rose-200 flex items-center justify-center text-primary mb-4">
        <RefreshCw className="w-7 h-7" />
      </div>
      <h3 className="text-base font-bold text-text-main tracking-tight">Messages Not Yet Synchronized</h3>
      <p className="text-xs text-text-muted mt-1.5 leading-relaxed max-w-md">
        You have authorized chats, but no messages have been synchronized into your personal tenant database. Start a sync job to index your messages.
      </p>
      <div className="mt-6">
        <Button
          variant="primary"
          size="sm"
          onClick={onNavigateSync}
          className="text-xs px-4 py-2"
        >
          Go to Synchronization Center
        </Button>
      </div>
    </div>
  );
};

export interface NoResultsStateProps {
  query: string;
  onResetFilters: () => void;
}

export const NoResultsState: React.FC<NoResultsStateProps> = ({ query, onResetFilters }) => {
  return (
    <div className="p-10 rounded-2xl bg-surface border border-border text-center flex flex-col items-center max-w-xl mx-auto my-4 shadow-xs">
      <div className="w-14 h-14 rounded-2xl bg-surface-subtle border border-border flex items-center justify-center text-text-muted mb-4">
        <HelpCircle className="w-7 h-7" />
      </div>
      <h3 className="text-base font-bold text-text-main tracking-tight">No Matching Messages Found</h3>
      <p className="text-xs text-text-muted mt-1.5 leading-relaxed max-w-md">
        No authorized messages matched &ldquo;<span className="text-text-main font-medium">{query}</span>&rdquo;.
        Try searching for different keywords, expanding your chat filter, or clearing date constraints.
      </p>
      <div className="mt-6">
        <Button
          variant="secondary"
          size="sm"
          onClick={onResetFilters}
          className="text-xs px-4 py-2 flex items-center gap-1.5"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          <span>Reset Search & Filters</span>
        </Button>
      </div>
    </div>
  );
};

export interface SearchErrorStateProps {
  errorMessage: string;
  onRetry: () => void;
}

export const SearchErrorState: React.FC<SearchErrorStateProps> = ({ errorMessage, onRetry }) => {
  return (
    <div
      className="p-8 rounded-2xl bg-rose-50/70 border border-rose-200 text-center flex flex-col items-center max-w-xl mx-auto my-4 shadow-xs"
      role="alert"
    >
      <div className="w-12 h-12 rounded-xl bg-rose-100 border border-rose-200 flex items-center justify-center text-error mb-3">
        <AlertTriangle className="w-6 h-6" />
      </div>
      <h3 className="text-sm font-bold text-error tracking-tight">Search Request Failed</h3>
      <p className="text-xs text-text-secondary mt-1 max-w-md leading-relaxed">{errorMessage}</p>
      <div className="mt-5">
        <Button
          variant="outline"
          size="sm"
          onClick={onRetry}
          className="border-rose-300 hover:bg-rose-100 text-error text-xs px-4 py-1.5 flex items-center gap-1.5"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          <span>Retry Search</span>
        </Button>
      </div>
    </div>
  );
};
