/**
 * frontend/src/features/search/components/SearchResultCard.tsx
 * Styled with Rose + Warm White theme:
 * White background, thin warm-neutral border, 10-12px corner radius, minimal shadow.
 * Clear chat name & message hierarchy, readable message previews, muted timestamps.
 * Rose "Open in Telegram" links, teal semantic match indicators.
 */

import React, { useState } from 'react';
import { ExternalLink, Copy, ChevronDown, Sparkles, Brain, Type } from 'lucide-react';
import { TenantSearchResultItem } from '../types/search';
import { isSafeTelegramLink } from '../utils/safeTelegramLink';
import { formatDate } from '../../../lib/utils/formatters';

export interface SearchResultCardProps {
  result: TenantSearchResultItem;
  rank: number;
}

export const SearchResultCard: React.FC<SearchResultCardProps> = ({ result, rank }) => {
  const [isExpanded, setIsExpanded] = useState<boolean>(false);
  const [isDuplicatesExpanded, setIsDuplicatesExpanded] = useState<boolean>(false);

  const hasSafeLink = isSafeTelegramLink(result.original_telegram_link);
  const duplicateCount = result.duplicate_count || 1;
  const isLongText = result.message_preview && result.message_preview.length > 280;

  const getSourceBadge = () => {
    const src = (result.retrieval_source || '').toLowerCase();
    if (src.includes('hybrid') || (src.includes('bm25') && src.includes('semantic'))) {
      return (
        <span className="inline-flex items-center gap-1 font-medium text-[11px] text-primary bg-primary-tint px-2 py-0.5 rounded-full border border-rose-200">
          <Sparkles className="w-3 h-3 text-primary" />
          <span>Hybrid RRF</span>
        </span>
      );
    }
    if (src.includes('semantic') || src.includes('dense')) {
      return (
        <span className="inline-flex items-center gap-1 font-medium text-[11px] text-success bg-success-tint px-2 py-0.5 rounded-full border border-teal-200">
          <Brain className="w-3 h-3 text-success" />
          <span>Semantic Vector</span>
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 font-medium text-[11px] text-text-secondary bg-surface-subtle px-2 py-0.5 rounded-full border border-border">
        <Type className="w-3 h-3 text-text-muted" />
        <span>Keyword BM25</span>
      </span>
    );
  };

  return (
    <article
      className="p-5 rounded-xl border border-border bg-surface hover:border-border-strong transition-all flex flex-col gap-3 shadow-xs"
      aria-label={`Search result ${rank} from ${result.chat_title}`}
    >
      {/* Header: Rank, Chat, Date, Duplicate Badge */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2.5">
        <div className="flex items-center gap-2.5">
          <span className="flex h-6 w-6 items-center justify-center rounded-lg bg-primary-tint border border-rose-200 text-xs font-bold text-primary font-mono">
            #{rank}
          </span>
          <div className="flex items-center gap-1.5">
            <span className="font-semibold text-sm text-text-main tracking-tight">{result.chat_title}</span>
            <span className="text-[11px] text-text-muted font-mono">ID: {result.telegram_message_id}</span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <time className="text-xs text-text-muted" dateTime={result.message_date}>
            {formatDate(result.message_date)}
          </time>

          {duplicateCount > 1 && (
            <button
              type="button"
              onClick={() => setIsDuplicatesExpanded(!isDuplicatesExpanded)}
              className="inline-flex items-center gap-1 text-[11px] font-medium text-amber-700 bg-amber-50 px-2 py-0.5 rounded-full border border-amber-200 hover:bg-amber-100 transition-colors"
              title="Toggle duplicate group view"
              aria-expanded={isDuplicatesExpanded}
            >
              <Copy className="w-3 h-3" />
              <span>+{duplicateCount - 1} duplicate copies</span>
              <ChevronDown className={`w-3 h-3 transition-transform ${isDuplicatesExpanded ? 'rotate-180' : ''}`} />
            </button>
          )}
        </div>
      </div>

      {/* Message Text Content */}
      <div className="text-sm text-text-main leading-relaxed whitespace-pre-wrap break-words bg-surface-subtle p-4 rounded-lg border border-border font-sans">
        {isLongText && !isExpanded ? (
          <>
            {result.message_preview.slice(0, 280)}...
            <button
              type="button"
              onClick={() => setIsExpanded(true)}
              className="ml-1 text-primary hover:text-primary-hover text-xs font-medium underline focus:outline-none"
            >
              Read full snippet
            </button>
          </>
        ) : (
          result.message_preview
        )}
      </div>

      {/* Footer: Retrieval Branch, Rank Info & Safe Telegram Link */}
      <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
        <div className="flex flex-wrap items-center gap-2">
          {getSourceBadge()}
          {result.retrieval_score !== undefined && (
            <span className="text-[11px] text-text-muted font-mono">
              Score: {result.retrieval_score.toFixed(4)}
            </span>
          )}
        </div>

        {hasSafeLink ? (
          <a
            href={result.original_telegram_link!}
            target="_blank"
            rel="noopener noreferrer"
            aria-label={`Open original Telegram message in channel ${result.chat_title}`}
            className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:text-primary-hover hover:underline transition-colors"
          >
            <span>Open in Telegram</span>
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        ) : (
          <span className="text-xs text-text-muted">Chat message</span>
        )}
      </div>

      {/* Duplicate Copies Expansion Notice */}
      {isDuplicatesExpanded && (
        <div className="mt-2 pt-2 border-t border-border flex flex-col gap-1 text-xs text-text-muted">
          <span className="font-semibold text-text-main">Exact Duplicate Group ({duplicateCount} copies)</span>
          <span>{duplicateCount} copies deduplicated across authorized Telegram dialogs.</span>
        </div>
      )}
    </article>
  );
};
