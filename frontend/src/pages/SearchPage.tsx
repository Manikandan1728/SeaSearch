/**
 * frontend/src/pages/SearchPage.tsx
 *
 * Dedicated Search Page for SeaSearch.
 * Uses Rose + Warm White professional design system.
 */

import React from 'react';
import { useAuth } from '../features/auth/context/AuthContext';
import { AppShell } from '../components/layout/AppShell';
import { useTenantSearch } from '../features/search/hooks/useTenantSearch';
import { SearchBar } from '../features/search/components/SearchBar';
import { SearchModeSelector } from '../features/search/components/SearchModeSelector';
import { ChatFilter } from '../features/search/components/ChatFilter';
import { DateRangeFilter } from '../features/search/components/DateRangeFilter';
import { SearchResults } from '../features/search/components/SearchResults';
import { IndexingStatusPanel } from '../features/search/components/IndexingStatusPanel';
import {
  SearchIdleState,
  SearchLoadingSkeleton,
  SearchErrorState,
  NoResultsState,
  NoChatsState,
  NoMessagesState,
} from '../features/search/components/SearchEmptyStates';

export interface SearchPageProps {
  onNavigate: (to: string) => void;
}

export const SearchPage: React.FC<SearchPageProps> = ({ onNavigate }) => {
  const { user, profile } = useAuth();
  const {
    query,
    mode,
    chatId,
    dateRange,
    limit,
    results,
    totalResults,
    isLoading,
    error,
    hasSearched,
    setQuery,
    setMode,
    setChatId,
    setDateRange,
    setLimit,
    executeSearch,
    resetSearch,
  } = useTenantSearch(user?.telegram_user_id, 'semantic');

  const handleModeChange = (newMode: typeof mode) => {
    setMode(newMode);
    if (hasSearched && query.trim()) {
      executeSearch({ mode: newMode });
    }
  };

  const handleChatFilterChange = (newChatId: string | null) => {
    setChatId(newChatId);
    if (hasSearched && query.trim()) {
      executeSearch({ chat_id: newChatId });
    }
  };

  const handleDateRangeChange = (newRange: typeof dateRange) => {
    setDateRange(newRange);
    if (hasSearched && query.trim()) {
      executeSearch({
        start_date: newRange.startDate,
        end_date: newRange.endDate,
      });
    }
  };

  return (
    <AppShell currentPath="/search" onNavigate={onNavigate}>
      {/* Top Section: Title & Indexing Status Panel */}
      <div className="flex flex-col gap-4">
        <div>
          <h1 className="text-xl font-bold text-text-main tracking-tight">Search Messages</h1>
          <p className="text-xs text-text-muted mt-1">
            Search synchronized messages across your authorized Telegram chats using natural language or exact keywords.
          </p>
        </div>

        {/* Live Indexing Metrics & Status */}
        <IndexingStatusPanel accountIdentifier={user?.telegram_user_id} />
      </div>

      {/* Search Input Section */}
      <div className="bg-surface border border-border rounded-2xl p-4 sm:p-5 flex flex-col gap-4 shadow-xs">
        <SearchBar
          query={query}
          onChange={setQuery}
          onSubmit={() => executeSearch()}
          isLoading={isLoading}
        />

        {/* Search Controls: Mode, Chat, Date Range Filters */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-border">
          <div className="flex flex-wrap items-center gap-2 sm:gap-3">
            <SearchModeSelector
              selectedMode={mode}
              onChange={handleModeChange}
              disabled={isLoading}
            />

            <ChatFilter
              selectedChatId={chatId}
              onChange={handleChatFilterChange}
              disabled={isLoading}
            />

            <DateRangeFilter
              value={dateRange}
              onChange={handleDateRangeChange}
              disabled={isLoading}
            />
          </div>

          {(chatId || dateRange.preset !== 'any' || hasSearched) && (
            <button
              type="button"
              onClick={resetSearch}
              className="text-xs text-text-muted hover:text-text-main underline focus:outline-none"
            >
              Reset Filters
            </button>
          )}
        </div>
      </div>

      {/* Main Results / State Area */}
      <div className="w-full flex flex-col items-center">
        {isLoading && <SearchLoadingSkeleton />}

        {!isLoading && error && (
          <SearchErrorState errorMessage={error} onRetry={() => executeSearch()} />
        )}

        {!isLoading && !error && !hasSearched && <SearchIdleState />}

        {!isLoading && !error && hasSearched && results.length === 0 && (
          <>
            {profile?.total_indexed_chats === 0 ? (
              <NoChatsState onNavigateChats={() => onNavigate('/chats')} />
            ) : profile?.total_indexed_messages === 0 ? (
              <NoMessagesState onNavigateSync={() => onNavigate('/sync')} />
            ) : (
              <NoResultsState query={query} onResetFilters={resetSearch} />
            )}
          </>
        )}

        {!isLoading && !error && hasSearched && results.length > 0 && (
          <SearchResults
            results={results}
            totalResults={totalResults}
            query={query}
            limit={limit}
            onLimitChange={(newLimit) => {
              setLimit(newLimit);
              executeSearch({ limit: newLimit });
            }}
          />
        )}
      </div>
    </AppShell>
  );
};
