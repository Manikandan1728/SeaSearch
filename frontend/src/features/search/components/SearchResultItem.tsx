import React from 'react';
import { HybridSearchResult } from '../types/search';
import { formatDate } from '../../../lib/utils/formatters';
import { ExternalLink, Copy, MessageSquare, ChevronDown, Sparkles } from 'lucide-react';
import { Badge } from '../../../components/ui/Badge';
import { isValidTelegramUrl } from '../../../lib/utils/security';

export interface SearchResultItemProps {
  result: HybridSearchResult;
}

export const SearchResultItem: React.FC<SearchResultItemProps> = ({ result }) => {
  const channelDisplay =
    result.channel_title || (result.channel_username ? `@${result.channel_username}` : 'Telegram Channel');
  const hasTelegramLink = isValidTelegramUrl(result.message_url);

  return (
    <article
      className="p-5 rounded-xl border border-border bg-surface hover:border-border-strong hover:shadow-xs transition-all flex flex-col gap-3.5"
      aria-label={`Search result rank ${result.rank} from ${channelDisplay}`}
    >
      {/* Header: Rank, Channel, Date, Duplicate Indicator */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2.5">
        <div className="flex items-center gap-2.5">
          <span className="flex h-6 w-6 items-center justify-center rounded-md bg-primary-tint border border-rose-200 text-xs font-bold text-primary font-mono">
            #{result.rank}
          </span>
          <div className="flex items-center gap-1.5">
            <span className="font-semibold text-sm text-text-main">{channelDisplay}</span>
            {result.channel_username && (
              <span className="text-xs text-text-muted">@{result.channel_username}</span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <time className="text-xs text-text-muted" dateTime={result.published_at}>
            {formatDate(result.published_at)}
          </time>
          {result.duplicate_group_size > 1 && (
            <Badge variant="amber" size="sm" className="gap-1 font-medium">
              <Copy className="h-3 w-3" />
              <span>+{result.duplicate_group_size - 1} duplicates</span>
            </Badge>
          )}
        </div>
      </div>

      {/* Message Body */}
      <div className="text-sm text-text-main leading-relaxed whitespace-pre-wrap break-words bg-surface-subtle p-4 rounded-lg border border-border font-sans">
        {result.original_text}
      </div>

      {/* Footer: Primary Rank Highlights & Telegram Action */}
      <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
        <div className="flex flex-wrap items-center gap-2 text-xs text-text-secondary">
          <span className="inline-flex items-center gap-1 font-medium text-primary bg-primary-tint px-2.5 py-0.5 rounded-full border border-rose-200">
            <Sparkles className="h-3 w-3 text-primary" />
            <span>Hybrid Match</span>
          </span>

          {result.bm25_rank !== null && (
            <span className="text-text-muted">
              Keyword Rank: <strong className="text-text-main font-mono">#{result.bm25_rank}</strong>
            </span>
          )}

          {result.semantic_rank !== null && (
            <span className="text-text-muted">
              Semantic Rank: <strong className="text-text-main font-mono">#{result.semantic_rank}</strong>
            </span>
          )}
        </div>

        <div>
          {hasTelegramLink ? (
            <a
              href={result.message_url!}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 font-medium text-xs sm:text-sm text-primary hover:text-primary-hover hover:underline px-2 py-1 rounded hover:bg-primary-tint transition-colors"
              aria-label={`Open original Telegram message in channel ${channelDisplay}`}
            >
              <span>View in Telegram</span>
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          ) : (
            <span className="inline-flex items-center gap-1 text-text-muted text-xs px-2 py-1">
              <MessageSquare className="h-3.5 w-3.5" />
              <span>Archived Channel Post</span>
            </span>
          )}
        </div>
      </div>

      {/* Optional Debug / Diagnostic Details */}
      <details className="group border-t border-border pt-2 text-[11px] text-text-muted">
        <summary className="cursor-pointer font-medium hover:text-text-main flex items-center gap-1 focus:outline-none focus:ring-1 focus:ring-primary rounded px-1">
          <ChevronDown className="h-3 w-3 transition-transform group-open:rotate-180" />
          <span>Ranking details & diagnostics</span>
        </summary>
        <div className="mt-2 p-3 bg-surface-subtle rounded border border-border font-mono text-[10px] space-y-1">
          <div>Document ID: {result.document_id}</div>
          <div>Combined Final Score: {result.final_score.toFixed(6)}</div>
          <div>Content Length: {result.original_text.length} characters</div>
        </div>
      </details>
    </article>
  );
};
