/**
 * SeaSearch Authenticated Dashboard Page.
 * Displays tenant account information, honest synchronization empty states,
 * and search preview. Strictly avoids displaying benchmark or unauthenticated data.
 * Styled with Rose + Warm White theme.
 */

import React, { useEffect, useState } from 'react';
import { useAuth } from '../features/auth/context/AuthContext';
import { fetchIndexingStatus } from '../features/search/api/searchApi';
import { IndexingStatusResponse } from '../features/search/types/search';
import { Button } from '../components/ui/Button';
import {
  ShieldCheck,
  Search,
  MessageSquare,
  LogOut,
  Settings as SettingsIcon,
  Database,
  Info,
  Clock,
  Compass,
} from 'lucide-react';

interface DashboardPageProps {
  onNavigate: (to: string) => void;
}

export const DashboardPage: React.FC<DashboardPageProps> = ({ onNavigate }) => {
  const { user, profile, tenantId, logout, isLoading } = useAuth();
  const [indexingStatus, setIndexingStatus] = useState<IndexingStatusResponse | null>(null);

  useEffect(() => {
    let isMounted = true;
    fetchIndexingStatus()
      .then((res) => {
        if (isMounted) setIndexingStatus(res);
      })
      .catch(() => {
        // Tolerated in offline tests
      });
    return () => {
      isMounted = false;
    };
  }, []);

  const hasChats = (profile?.total_indexed_chats ?? 0) > 0;
  const hasMessages = (profile?.total_indexed_messages ?? 0) > 0;

  return (
    <div className="min-h-screen flex flex-col bg-background text-text-main font-sans">
      {/* Top Navigation Bar */}
      <header className="border-b border-border bg-surface/90 backdrop-blur sticky top-0 z-20 px-4 sm:px-8 py-3.5 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-primary-tint border border-rose-200 flex items-center justify-center text-primary">
            <ShieldCheck className="w-5 h-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-bold text-base text-text-main tracking-tight">SeaSearch</span>
              <span className="text-[10px] uppercase font-semibold px-1.5 py-0.5 rounded bg-primary-tint text-primary border border-rose-200">
                Mock Auth Active
              </span>
            </div>
            <span className="text-xs text-text-muted hidden sm:inline">
              Multi-User Search Engine
            </span>
          </div>
        </div>

        {/* User Status & Controls */}
        <div className="flex items-center gap-3">
          <div className="text-right hidden sm:block">
            <div className="text-xs font-semibold text-text-main">
              {profile?.display_name || user?.first_name || 'Telegram User'}
            </div>
            <div className="text-[11px] text-text-muted font-mono">
              ID: {user?.telegram_user_id || '—'}
            </div>
          </div>

          <button
            onClick={() => onNavigate('/settings')}
            className="p-2 rounded-lg text-text-secondary hover:text-text-main hover:bg-surface-subtle transition"
            title="Settings"
          >
            <SettingsIcon className="w-4 h-4" />
          </button>

          <Button
            variant="secondary"
            size="sm"
            onClick={logout}
            isLoading={isLoading}
            className="flex items-center gap-1.5 text-xs"
          >
            <LogOut className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Sign Out</span>
          </Button>
        </div>
      </header>

      {/* Main Dashboard Content */}
      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-8 py-8 flex flex-col gap-6">
        {/* Development Mode Notice Banner */}
        <div className="p-4 rounded-xl bg-surface border border-border flex items-start gap-3 text-text-secondary text-xs shadow-xs">
          <Info className="w-5 h-5 shrink-0 text-primary mt-0.5" />
          <div className="flex-1">
            <span className="font-semibold text-text-main block text-sm">
              Authenticated Session Active (Mock Mode)
            </span>
            <p className="mt-0.5 text-text-muted leading-relaxed">
              You are signed in with Telegram ID{' '}
              <strong className="text-text-main">{user?.telegram_user_id}</strong>, bound to personal tenant{' '}
              <code className="text-primary font-mono bg-primary-tint px-1 py-0.5 rounded text-[11px] border border-rose-100">
                {tenantId || 'personal_tenant'}
              </code>
              . No real Telegram account was accessed.
            </p>
          </div>
        </div>

        {/* Tenant Metrics Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div className="bg-surface border border-border rounded-xl p-5 flex flex-col shadow-xs">
            <div className="flex items-center justify-between text-text-muted mb-2">
              <span className="text-xs font-medium uppercase tracking-wider">Connected Chats</span>
              <MessageSquare className="w-4 h-4 text-primary" />
            </div>
            <div className="text-3xl font-bold text-text-main tracking-tight">
              {profile?.total_indexed_chats || 0}
            </div>
            <span className="text-[11px] text-text-muted mt-1">
              Authorized for indexing
            </span>
          </div>

          <div className="bg-surface border border-border rounded-xl p-5 flex flex-col shadow-xs">
            <div className="flex items-center justify-between text-text-muted mb-2">
              <span className="text-xs font-medium uppercase tracking-wider">Indexed Messages</span>
              <Database className="w-4 h-4 text-success" />
            </div>
            <div className="text-3xl font-bold text-text-main tracking-tight">
              {profile?.total_indexed_messages || 0}
            </div>
            <span className="text-[11px] text-text-muted mt-1">
              BM25 & Vector embeddings
            </span>
          </div>

          <div className="bg-surface border border-border rounded-xl p-5 flex flex-col shadow-xs">
            <div className="flex items-center justify-between text-text-muted mb-2">
              <span className="text-xs font-medium uppercase tracking-wider">Sync Status</span>
              <Clock className="w-4 h-4 text-text-muted" />
            </div>
            <div className="text-3xl font-bold text-text-main tracking-tight capitalize">
              {indexingStatus?.is_indexing ? 'Syncing' : 'Ready'}
            </div>
            <span className="text-[11px] text-text-muted mt-1">
              Continuous background daemon
            </span>
          </div>
        </div>

        {/* Honest Empty State when no chats connected */}
        {!hasChats && (
          <div className="bg-surface border border-border rounded-2xl p-8 text-center flex flex-col items-center shadow-xs">
            <div className="w-12 h-12 rounded-xl bg-primary-tint border border-rose-200 flex items-center justify-center text-primary mb-3">
              <Compass className="w-6 h-6" />
            </div>
            <h3 className="text-base font-bold text-text-main">No Telegram Chats Connected Yet</h3>
            <p className="text-xs text-text-muted max-w-md mt-1 mb-5 leading-relaxed">
              Click below to discover your Telegram channels and select chats to synchronize into your isolated tenant storage.
            </p>
            <Button
              variant="primary"
              size="md"
              onClick={() => onNavigate('/chats')}
              className="flex items-center gap-2"
            >
              <MessageSquare className="w-4 h-4" />
              <span>Connect Telegram Chats</span>
            </Button>
          </div>
        )}

        {/* Search Preview Section */}
        <div className="bg-surface border border-border rounded-2xl p-6 flex flex-col gap-4 shadow-xs">
          <div className="flex items-center justify-between border-b border-border pb-3">
            <div className="flex items-center gap-2">
              <Search className="w-4 h-4 text-primary" />
              <h3 className="text-sm font-semibold text-text-main">Search Preview</h3>
            </div>
            <span className="text-xs text-text-muted">
              {hasMessages ? 'Ready to Search' : 'Awaiting Ingestion'}
            </span>
          </div>

          <p className="text-xs text-text-muted leading-relaxed">
            {hasMessages
              ? 'Your messages are indexed and ready for natural-language semantic, exact keyword, and hybrid search.'
              : 'Search functionality will activate as soon as messages from your connected chats are synchronized.'}
          </p>

          <div>
            <Button
              variant="primary"
              size="sm"
              onClick={() => onNavigate('/search')}
              className="flex items-center gap-2"
            >
              <Search className="w-4 h-4" />
              <span>Open Search Dashboard</span>
            </Button>
          </div>
        </div>
      </main>
    </div>
  );
};
