/**
 * frontend/src/features/search/components/SearchBar.tsx
 * Styled with Rose + Warm White theme.
 */

import React, { FormEvent, KeyboardEvent } from 'react';
import { Search, X, Loader2 } from 'lucide-react';
import { Button } from '../../../components/ui/Button';

export interface SearchBarProps {
  query: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  isLoading: boolean;
  disabled?: boolean;
}

export const SearchBar: React.FC<SearchBarProps> = ({
  query,
  onChange,
  onSubmit,
  isLoading,
  disabled = false,
}) => {
  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (query.trim() && !isLoading && !disabled) {
      onSubmit();
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    // Prevent submission during IME composition
    if (e.key === 'Enter' && !e.nativeEvent.isComposing) {
      e.preventDefault();
      if (query.trim() && !isLoading && !disabled) {
        onSubmit();
      }
    }
  };

  const handleClear = () => {
    onChange('');
  };

  return (
    <form onSubmit={handleSubmit} className="w-full flex flex-col gap-1.5" role="search" aria-label="Search Messages">
      <div className="relative flex items-center w-full">
        <label htmlFor="search-input" className="sr-only">
          Search your authorized Telegram messages
        </label>
        <div className="absolute inset-y-0 left-0 pl-3.5 flex items-center pointer-events-none text-text-muted">
          <Search className="h-5 w-5" aria-hidden="true" />
        </div>

        <input
          id="search-input"
          type="text"
          value={query}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={disabled || isLoading}
          maxLength={500}
          placeholder="Search authorized Telegram messages (Tamil, English, keywords, or meaning)..."
          className="w-full pl-11 pr-24 py-3 bg-surface border border-border-strong rounded-xl text-text-main placeholder-text-muted text-sm focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary transition-all shadow-xs disabled:opacity-50 disabled:cursor-not-allowed"
          autoComplete="off"
          autoCorrect="off"
          spellCheck="false"
        />

        <div className="absolute inset-y-0 right-1.5 flex items-center gap-1">
          {query && !isLoading && (
            <button
              type="button"
              onClick={handleClear}
              className="p-1.5 text-text-muted hover:text-text-main rounded-lg hover:bg-surface-subtle transition-colors"
              aria-label="Clear search query"
            >
              <X className="h-4 w-4" />
            </button>
          )}

          <Button
            type="submit"
            variant="primary"
            size="sm"
            aria-label="Submit search"
            disabled={!query.trim() || isLoading || disabled}
            className="h-8 px-3.5 rounded-lg text-xs flex items-center gap-1.5"
          >
            {isLoading ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>Searching</span>
              </>
            ) : (
              <span>Search</span>
            )}
          </Button>
        </div>
      </div>
    </form>
  );
};
