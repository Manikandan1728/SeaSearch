import React, { useState, useEffect } from 'react';
import { HybridSearchResult, SearchMode } from '../types/search';
import { SearchResultItem } from './SearchResultItem';
import { Spinner } from '../../../components/ui/Spinner';
import { Search, Inbox, Cpu } from 'lucide-react';

export interface SearchResultsListProps {
  results: HybridSearchResult[];
  isLoading: boolean;
  hasSearched: boolean;
  query: string;
  mode: SearchMode;
}

export const SearchResultsList: React.FC<SearchResultsListProps> = ({
  results,
  isLoading,
  hasSearched,
  query,
  mode,
}) => {
  const [isExtendedLoading, setIsExtendedLoading] = useState(false);

  useEffect(() => {
    let timer: NodeJS.Timeout | undefined;
    if (isLoading) {
      timer = setTimeout(() => {
        setIsExtendedLoading(true);
      }, 3000);
    } else {
      setIsExtendedLoading(false);
    }

    return () => {
      if (timer) clearTimeout(timer);
    };
  }, [isLoading]);

  if (isLoading) {
    return (
      <div className="py-16 text-center max-w-lg mx-auto" aria-live="polite">
        <Spinner size="lg" label="Searching indexed Telegram messages..." />
        <p className="mt-2 text-xs text-text-muted">
          Executing {mode.toUpperCase()} retrieval across indexed messages
        </p>

        {isExtendedLoading && (
          <div className="mt-6 p-4 rounded-xl bg-surface border border-border text-text-secondary text-xs text-left shadow-xs">
            <div className="flex items-start gap-2.5">
              <Cpu className="h-4 w-4 text-primary mt-0.5 flex-shrink-0" />
              <div>
                <p className="font-semibold text-text-main">Retrieval in progress...</p>
                <p className="mt-1 text-text-muted leading-relaxed">
                  Executing search across lexical and vector indexes. Comprehensive multi-branch ranking and duplicate grouping may take a few moments.
                </p>
              </div>
            </div>
          </div>
        )}
      </div>
    );
  }

  if (hasSearched && results.length === 0) {
    return (
      <div className="py-16 text-center rounded-2xl border border-dashed border-border-strong bg-surface p-8 my-4">
        <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-surface-subtle text-text-muted border border-border">
          <Inbox className="h-6 w-6" />
        </div>
        <h3 className="mt-3 text-base font-semibold text-text-main">No messages found</h3>
        <p className="mt-1 text-xs text-text-muted max-w-sm mx-auto">
          No indexed Telegram messages matched &ldquo;{query}&rdquo;. Try broader keywords, adjust the channel filter, or switch to BGE-M3 Semantic mode.
        </p>
      </div>
    );
  }

  if (!hasSearched) {
    return (
      <div className="py-16 text-center text-text-muted">
        <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-primary-tint text-primary border border-rose-200">
          <Search className="h-6 w-6" />
        </div>
        <p className="mt-3 text-sm font-medium text-text-main">Search Telegram Knowledge</p>
        <p className="mt-1 text-xs text-text-muted max-w-sm mx-auto">
          Enter a query above to search engineering tips, discussions, and announcements across authorized Telegram chats.
        </p>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-4 my-4" role="feed" aria-label="Search results">
      {results.map((result) => (
        <SearchResultItem key={`${result.document_id}-${result.rank}`} result={result} />
      ))}
    </div>
  );
};
