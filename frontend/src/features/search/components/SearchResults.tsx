/**
 * frontend/src/features/search/components/SearchResults.tsx
 * Styled with Rose + Warm White theme.
 */

import React from 'react';
import { TenantSearchResultItem } from '../types/search';
import { SearchResultCard } from './SearchResultCard';

export interface SearchResultsProps {
  results: TenantSearchResultItem[];
  totalResults: number;
  query: string;
  limit: number;
  onLimitChange: (limit: number) => void;
}

export const SearchResults: React.FC<SearchResultsProps> = ({
  results,
  totalResults,
  query,
  limit,
  onLimitChange,
}) => {
  return (
    <div className="flex flex-col gap-4 w-full">
      {/* Header Bar: Result Count & Limit Selector */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-1">
        <h2 className="text-sm font-semibold text-text-secondary">
          Found <span className="text-text-main font-bold">{totalResults}</span> matching {totalResults === 1 ? 'message' : 'messages'}
          {query && (
            <span className="text-text-muted font-normal"> for &ldquo;<span className="text-text-main font-medium">{query}</span>&rdquo;</span>
          )}
        </h2>

        <div className="flex items-center gap-2 text-xs text-text-muted">
          <label htmlFor="limit-select" className="font-medium text-text-secondary">Results per page:</label>
          <select
            id="limit-select"
            value={limit}
            onChange={(e) => onLimitChange(Number(e.target.value))}
            className="bg-surface border border-border-strong rounded-lg px-2.5 py-1 text-text-main text-xs focus:outline-none focus:ring-1 focus:ring-primary cursor-pointer shadow-xs"
          >
            <option value={10}>10</option>
            <option value={20}>20</option>
            <option value={50}>50</option>
          </select>
        </div>
      </div>

      {/* Results List */}
      <div className="flex flex-col gap-3.5" role="feed" aria-label="Search results feed">
        {results.map((result, idx) => (
          <SearchResultCard
            key={`${result.message_id}-${idx}`}
            result={result}
            rank={idx + 1}
          />
        ))}
      </div>
    </div>
  );
};
