/**
 * frontend/src/features/search/components/IndexingStatusPanel.tsx
 * Uses compact, clean statistic cards:
 * Main values: #1C1917 (text-text-main)
 * Supporting labels: #78716C (text-text-muted)
 * Active indexing progress: #E11D48 (text-primary)
 * Completed indexing: #0D9488 (text-success)
 * Warning or paused state: #D97706 (text-warning)
 * Failure state: #DC2626 (text-error)
 */

import React, { useEffect, useState, useCallback, useRef } from 'react';
import { Database, RefreshCw, Layers, MessageSquare, Radio } from 'lucide-react';
import { fetchIndexingStatus } from '../api/searchApi';
import { IndexingStatusResponse } from '../types/search';

export interface IndexingStatusPanelProps {
  accountIdentifier?: string | number | null;
  onRefreshTriggered?: () => void;
}

export const IndexingStatusPanel: React.FC<IndexingStatusPanelProps> = ({
  accountIdentifier,
  onRefreshTriggered,
}) => {
  const [status, setStatus] = useState<IndexingStatusResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [lastRefreshed, setLastRefreshed] = useState<Date>(new Date());
  const abortControllerRef = useRef<AbortController | null>(null);
  const pollTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const loadStatus = useCallback(async () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setIsLoading(true);
    try {
      const data = await fetchIndexingStatus(controller.signal);
      setStatus(data);
      setLastRefreshed(new Date());
      if (onRefreshTriggered) {
        onRefreshTriggered();
      }
    } catch {
      // Tolerate offline / mock errors
    } finally {
      setIsLoading(false);
    }
  }, [onRefreshTriggered]);

  // Account-switch isolation & initial load
  useEffect(() => {
    setStatus(null);
    loadStatus();

    return () => {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }
      if (pollTimerRef.current) {
        clearTimeout(pollTimerRef.current);
      }
    };
  }, [accountIdentifier, loadStatus]);

  // Bounded polling: poll only when indexing is active
  useEffect(() => {
    if (status?.is_indexing) {
      pollTimerRef.current = setTimeout(() => {
        loadStatus();
      }, 5000);
    }
    return () => {
      if (pollTimerRef.current) {
        clearTimeout(pollTimerRef.current);
      }
    };
  }, [status?.is_indexing, loadStatus]);

  if (!status) {
    return null;
  }

  const getStatusDisplay = () => {
    if (status.failed_outbox > 0) {
      return {
        label: 'Indexing Issues Detected',
        dotColor: 'bg-error',
        textColor: 'text-error',
        badgeBg: 'bg-rose-50 border-rose-200',
        pulse: false,
      };
    }
    if (status.is_indexing || status.pending_outbox > 0) {
      return {
        label: status.pending_outbox > 0 ? 'Generating Embeddings' : 'Indexing in Progress',
        dotColor: 'bg-primary',
        textColor: 'text-primary',
        badgeBg: 'bg-primary-tint border-rose-200',
        pulse: true,
      };
    }
    if (status.semantic_indexed > 0 && status.pending_outbox === 0) {
      return {
        label: 'Index Up to Date',
        dotColor: 'bg-success',
        textColor: 'text-success',
        badgeBg: 'bg-success-tint border-teal-200',
        pulse: false,
      };
    }
    if (status.total_messages > 0 && status.semantic_indexed === 0) {
      return {
        label: 'Preparing Embeddings',
        dotColor: 'bg-warning',
        textColor: 'text-warning',
        badgeBg: 'bg-amber-50 border-amber-200',
        pulse: true,
      };
    }
    return {
      label: 'Awaiting Messages',
      dotColor: 'bg-text-muted',
      textColor: 'text-text-muted',
      badgeBg: 'bg-surface-subtle border-border',
      pulse: false,
    };
  };

  const statusInfo = getStatusDisplay();

  return (
    <div className="bg-surface border border-border rounded-xl p-4 shadow-xs flex flex-col gap-3">
      {/* Top row: Status Badge & Live Refresh indicator */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2.5">
        <div className="flex items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold border ${statusInfo.badgeBg} ${statusInfo.textColor}`}
          >
            <span
              className={`w-2 h-2 rounded-full ${statusInfo.dotColor} ${statusInfo.pulse ? 'animate-pulse' : ''}`}
            />
            {statusInfo.label}
          </span>
          {status.is_indexing && (
            <span className="text-xs text-text-muted flex items-center gap-1">
              <RefreshCw className="w-3 h-3 animate-spin text-primary" />
              <span>Syncing with Telegram...</span>
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 text-xs text-text-muted">
          <span>Updated {lastRefreshed.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</span>
          <button
            type="button"
            onClick={loadStatus}
            disabled={isLoading}
            className="p-1 rounded hover:bg-surface-subtle text-text-muted hover:text-text-main transition disabled:opacity-50"
            title="Refresh indexing status"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isLoading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* Metrics Grid */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="p-2.5 rounded-lg bg-surface-subtle border border-border flex flex-col">
          <div className="flex items-center justify-between text-text-muted text-[11px] font-medium">
            <span>Discovered Chats</span>
            <MessageSquare className="w-3.5 h-3.5 text-text-muted" />
          </div>
          <span className="text-xl font-bold text-text-main mt-0.5">{status.total_chats ?? 0}</span>
          <span className="text-[10px] text-text-muted">Accessible dialogs</span>
        </div>

        <div className="p-2.5 rounded-lg bg-surface-subtle border border-border flex flex-col">
          <div className="flex items-center justify-between text-text-muted text-[11px] font-medium">
            <span>Retrieved Messages</span>
            <Database className="w-3.5 h-3.5 text-text-muted" />
          </div>
          <span className="text-xl font-bold text-text-main mt-0.5">{status.total_messages ?? 0}</span>
          <span className="text-[10px] text-text-muted">In tenant storage</span>
        </div>

        <div className="p-2.5 rounded-lg bg-surface-subtle border border-border flex flex-col">
          <div className="flex items-center justify-between text-text-muted text-[11px] font-medium">
            <span>Semantic Indexed</span>
            <Layers className="w-3.5 h-3.5 text-success" />
          </div>
          <span className="text-xl font-bold text-success mt-0.5">{status.semantic_indexed ?? 0}</span>
          <span className="text-[10px] text-text-muted">BGE-M3 dense vectors</span>
        </div>

        <div className="p-2.5 rounded-lg bg-surface-subtle border border-border flex flex-col">
          <div className="flex items-center justify-between text-text-muted text-[11px] font-medium">
            <span>Pending Embeddings</span>
            <Radio className="w-3.5 h-3.5 text-primary" />
          </div>
          <span className={`text-xl font-bold mt-0.5 ${status.pending_outbox > 0 ? 'text-primary' : 'text-text-main'}`}>
            {status.pending_outbox ?? 0}
          </span>
          <span className="text-[10px] text-text-muted">In inference queue</span>
        </div>
      </div>
    </div>
  );
};
