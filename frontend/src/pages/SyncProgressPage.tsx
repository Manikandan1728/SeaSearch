/**
 * SeaSearch Synchronization Center Page (/sync).
 * Manages background message synchronization, tracks resumable checkpoints,
 * handles simulated FloodWait rate limits, and provides real-time job control.
 * Styled with Rose + Warm White theme.
 */

import React, { useEffect, useState } from 'react';
import { syncApi } from '../features/sync/api/syncApi';
import type { SyncJobDTO } from '../features/sync/types/sync';
import { Button } from '../components/ui/Button';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Clock,
  History,
  Play,
  RefreshCw,
  StopCircle,
  XCircle,
} from 'lucide-react';

interface SyncProgressPageProps {
  onNavigate: (to: string) => void;
}

export const SyncProgressPage: React.FC<SyncProgressPageProps> = ({ onNavigate }) => {
  const [currentJob, setCurrentJob] = useState<SyncJobDTO | null>(null);
  const [recentJobs, setRecentJobs] = useState<SyncJobDTO[]>([]);
  const [isSyncing, setIsSyncing] = useState<boolean>(false);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [forceFullSync, setForceFullSync] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);

  const fetchStatus = async () => {
    try {
      const res = await syncApi.getSyncStatus();
      setIsSyncing(res.is_syncing);
      setCurrentJob(res.current_job);
      setRecentJobs(res.recent_jobs);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to fetch sync status.');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    fetchStatus();
  }, []);

  // Poll periodically while a job is actively running or retrying
  useEffect(() => {
    if (!isSyncing && currentJob?.status !== 'waiting_rate_limit' && currentJob?.status !== 'waiting_retry') {
      return;
    }
    const interval = setInterval(() => {
      fetchStatus();
    }, 2000);
    return () => clearInterval(interval);
  }, [isSyncing, currentJob?.status]);

  const handleStartSync = async () => {
    try {
      setIsLoading(true);
      setError(null);
      setFeedback(null);
      const res = await syncApi.startSync(forceFullSync);
      setCurrentJob(res.job);
      setFeedback(res.message);
      await fetchStatus();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to start synchronization.';
      if (msg.includes('already in progress') || msg.includes('409')) {
        setFeedback('An active synchronization job is already running for your account.');
        await fetchStatus();
      } else {
        setError(msg);
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handleCancelSync = async () => {
    if (!currentJob) return;
    try {
      setIsLoading(true);
      setError(null);
      await syncApi.cancelSync(currentJob.job_id);
      setFeedback('Synchronization job cancelled.');
      await fetchStatus();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to cancel synchronization.');
    } finally {
      setIsLoading(false);
    }
  };

  const getStatusBadge = (status: string) => {
    switch (status.toLowerCase()) {
      case 'completed':
        return (
          <span className="flex items-center gap-1 text-xs font-semibold px-2 py-0.5 rounded bg-success-tint text-success border border-teal-200">
            <CheckCircle2 className="w-3.5 h-3.5" />
            Completed
          </span>
        );
      case 'running':
      case 'syncing':
        return (
          <span className="flex items-center gap-1 text-xs font-semibold px-2 py-0.5 rounded bg-primary-tint text-primary border border-rose-200 animate-pulse">
            <RefreshCw className="w-3.5 h-3.5 animate-spin" />
            Syncing
          </span>
        );
      case 'waiting_rate_limit':
        return (
          <span className="flex items-center gap-1 text-xs font-semibold px-2 py-0.5 rounded bg-amber-50 text-warning border border-amber-200">
            <AlertTriangle className="w-3.5 h-3.5" />
            Rate Limited (FloodWait)
          </span>
        );
      case 'waiting_retry':
        return (
          <span className="flex items-center gap-1 text-xs font-semibold px-2 py-0.5 rounded bg-amber-50 text-warning border border-amber-200">
            <AlertTriangle className="w-3.5 h-3.5" />
            Rate Limited (Waiting Retry)
          </span>
        );
      case 'cancelling':
      case 'cancelled':
        return (
          <span className="flex items-center gap-1 text-xs font-semibold px-2 py-0.5 rounded bg-surface-subtle text-text-muted border border-border">
            <StopCircle className="w-3.5 h-3.5" />
            Cancelled
          </span>
        );
      case 'failed':
        return (
          <span className="flex items-center gap-1 text-xs font-semibold px-2 py-0.5 rounded bg-rose-50 text-error border border-rose-200">
            <XCircle className="w-3.5 h-3.5" />
            Failed
          </span>
        );
      default:
        return (
          <span className="flex items-center gap-1 text-xs font-semibold px-2 py-0.5 rounded bg-surface-subtle text-text-muted border border-border">
            <Clock className="w-3.5 h-3.5" />
            {status}
          </span>
        );
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-background text-text-main font-sans">
      {/* Top Header */}
      <header className="border-b border-border bg-surface/90 px-4 sm:px-8 py-3.5 flex items-center justify-between">
        <button
          onClick={() => onNavigate('/dashboard')}
          className="flex items-center gap-2 text-xs font-semibold text-text-secondary hover:text-text-main transition"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Dashboard
        </button>

        <div className="flex items-center gap-2">
          <Button
            variant="secondary"
            size="sm"
            onClick={() => onNavigate('/search')}
            className="text-xs"
          >
            Go to Search
          </Button>
        </div>
      </header>

      {/* Main Container */}
      <main className="flex-1 max-w-4xl w-full mx-auto px-4 sm:px-8 py-8 flex flex-col gap-6">
        <div>
          <h1 className="text-xl font-bold text-text-main tracking-tight">Synchronization Center</h1>
          <p className="text-xs text-text-muted mt-1">
            Manage background Telegram message synchronization into your personal tenant.
          </p>
        </div>

        {/* Rate Limit Warning Banner */}
        {currentJob?.status === 'waiting_rate_limit' && (
          <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 text-warning text-xs flex items-start gap-3 shadow-xs">
            <AlertTriangle className="w-5 h-5 shrink-0 text-warning mt-0.5" />
            <div>
              <span className="font-semibold block text-sm">Simulated Telegram Rate Limit (FloodWait)</span>
              <p className="mt-0.5 text-text-secondary leading-relaxed">
                Telegram rate limit reached (FloodWait). Automatic backoff is active.
              </p>
            </div>
          </div>
        )}

        {/* Feedback / Alert Banners */}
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

        {/* Active Synchronization Job Card */}
        <div className="bg-surface border border-border rounded-2xl p-6 flex flex-col gap-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-border">
            <div className="flex items-center gap-2.5">
              <RefreshCw className={`w-5 h-5 text-primary ${isSyncing ? 'animate-spin' : ''}`} />
              <h2 className="text-sm font-semibold text-text-main">Active Sync Session</h2>
            </div>
            {currentJob ? getStatusBadge(currentJob.status) : (
              <span className="text-xs text-text-muted">No active sync job</span>
            )}
          </div>

          {currentJob ? (
            <div className="flex flex-col gap-4">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="p-3 rounded-xl bg-surface-subtle border border-border">
                  <span className="text-[11px] text-text-muted block">Messages Ingested</span>
                  <span className="text-lg font-bold text-text-main">{currentJob.committed_message_count ?? 0}</span>
                </div>
                <div className="p-3 rounded-xl bg-surface-subtle border border-border">
                  <span className="text-[11px] text-text-muted block">Chats Selected</span>
                  <span className="text-lg font-bold text-text-main">{currentJob.selected_chat_count ?? 0}</span>
                </div>
                <div className="p-3 rounded-xl bg-surface-subtle border border-border">
                  <span className="text-[11px] text-text-muted block">Chats Completed</span>
                  <span className="text-lg font-bold text-success">{currentJob.completed_chat_count ?? 0}</span>
                </div>
                <div className="p-3 rounded-xl bg-surface-subtle border border-border">
                  <span className="text-[11px] text-text-muted block">Retries</span>
                  <span className="text-xs font-semibold text-text-main uppercase">{currentJob.retry_count ?? 0}</span>
                </div>
              </div>

              {isSyncing && (
                <div className="flex justify-end pt-2">
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={handleCancelSync}
                    isLoading={isLoading}
                    className="border-border-strong text-text-secondary hover:text-text-main text-xs flex items-center gap-1.5"
                  >
                    <StopCircle className="w-3.5 h-3.5 text-error" />
                    <span>Stop Synchronization</span>
                  </Button>
                </div>
              )}
            </div>
          ) : (
            <div className="py-6 text-center text-text-muted text-xs">
              <p>Your tenant index is currently up to date. Start a synchronization run to check for new messages.</p>
            </div>
          )}

          {/* Trigger Actions */}
          {!isSyncing && (
            <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-border">
              <label className="flex items-center gap-2 text-xs text-text-secondary cursor-pointer">
                <input
                  type="checkbox"
                  checked={forceFullSync}
                  onChange={(e) => setForceFullSync(e.target.checked)}
                  className="rounded border-border-strong text-primary focus:ring-primary/20 cursor-pointer"
                />
                <span>Force Full Re-sync (Ignore previous checkpoints)</span>
              </label>

              <Button
                variant="primary"
                size="sm"
                onClick={handleStartSync}
                isLoading={isLoading}
                className="flex items-center gap-1.5 text-xs"
              >
                <Play className="w-3.5 h-3.5 fill-current" />
                <span>Start Synchronization</span>
              </Button>
            </div>
          )}
        </div>

        {/* Recent Jobs History Card */}
        {recentJobs.length > 0 && (
          <div className="bg-surface border border-border rounded-2xl p-6 flex flex-col gap-4 shadow-xs">
            <div className="flex items-center gap-2 pb-3 border-b border-border">
              <History className="w-4 h-4 text-text-muted" />
              <h2 className="text-sm font-semibold text-text-main">Recent Sync Jobs</h2>
            </div>

            <div className="space-y-2">
              {recentJobs.map((job) => (
                <div
                  key={job.job_id}
                  className="flex items-center justify-between text-xs p-3 rounded-xl bg-surface-subtle border border-border text-text-secondary"
                >
                  <div className="flex items-center gap-3">
                    {getStatusBadge(job.status)}
                    <span className="font-mono text-[11px] text-text-muted">{job.job_id.slice(0, 8)}...</span>
                    <span>{job.committed_message_count ?? 0} messages</span>
                  </div>

                  <span className="text-[11px] text-text-muted">
                    {job.started_at ? new Date(job.started_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '—'}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </main>
    </div>
  );
};
