import React from 'react';
import { HybridSearchResponse } from '../types/search';
import { formatMs } from '../../../lib/utils/formatters';
import { AlertCircle, CheckCircle2 } from 'lucide-react';

export interface SearchStatusProps {
  response: HybridSearchResponse;
}

export const SearchStatus: React.FC<SearchStatusProps> = ({ response }) => {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-text-muted py-2 border-b border-border">
      <div className="flex items-center gap-2">
        <span className="font-medium text-text-main">
          {response.returned_count} {response.returned_count === 1 ? 'result' : 'results'}
        </span>
        <span>for &ldquo;<strong className="text-text-main">{response.query}</strong>&rdquo;</span>
        <span className="text-border-strong">&bull;</span>
        <span>Retrieved in <strong className="text-text-main">{formatMs(response.latency_ms)}</strong></span>
      </div>

      <div className="flex items-center gap-3">
        {response.degraded ? (
          <span className="inline-flex items-center gap-1 text-amber-700 bg-amber-50 px-2 py-0.5 rounded border border-amber-200">
            <AlertCircle className="h-3 w-3" />
            <span>Degraded to {response.surviving_branch?.toUpperCase()}</span>
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 text-success">
            <CheckCircle2 className="h-3 w-3" />
            <span>Mode: {response.mode_executed.toUpperCase()}</span>
          </span>
        )}

        <span className="hidden sm:inline text-text-muted">
          Coverage: {Math.round(response.index_coverage_ratio * 100)}%
        </span>
      </div>
    </div>
  );
};
