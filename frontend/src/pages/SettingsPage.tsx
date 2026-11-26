/**
 * SeaSearch Settings Page.
 * Displays internal identity, tenant UUID, session status, and Telegram disconnect options.
 * Styled with Rose + Warm White theme.
 */

import React from 'react';
import { useAuth } from '../features/auth/context/AuthContext';
import { Button } from '../components/ui/Button';
import { ArrowLeft, Shield, User, LogOut, AlertTriangle } from 'lucide-react';

interface SettingsPageProps {
  onNavigate: (to: string) => void;
}

export const SettingsPage: React.FC<SettingsPageProps> = ({ onNavigate }) => {
  const { user, profile, tenantId, logout, isLoading } = useAuth();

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

        <Button
          variant="secondary"
          size="sm"
          onClick={logout}
          isLoading={isLoading}
          className="text-xs flex items-center gap-1.5"
        >
          <LogOut className="w-3.5 h-3.5" />
          Sign Out
        </Button>
      </header>

      {/* Main Settings Container */}
      <main className="flex-1 max-w-3xl w-full mx-auto px-4 sm:px-8 py-8 flex flex-col gap-6">
        <div>
          <h1 className="text-xl font-bold text-text-main tracking-tight">Account & Security Settings</h1>
          <p className="text-xs text-text-muted mt-1">
            Manage your SeaSearch personal tenant and Telegram authentication session.
          </p>
        </div>

        {/* Identity Details Card */}
        <div className="bg-surface border border-border rounded-2xl p-6 flex flex-col gap-4 shadow-xs">
          <div className="flex items-center gap-2.5 pb-3 border-b border-border">
            <User className="w-5 h-5 text-primary" />
            <h2 className="text-sm font-semibold text-text-main">Identity & Personal Tenant</h2>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            <div>
              <span className="text-text-muted block mb-0.5">Telegram User ID</span>
              <span className="font-mono text-text-main font-medium text-sm">
                {user?.telegram_user_id || '—'}
              </span>
            </div>

            <div>
              <span className="text-text-muted block mb-0.5">Display Name</span>
              <span className="text-text-main font-medium">
                {profile?.display_name || user?.first_name || '—'}
              </span>
            </div>

            <div>
              <span className="text-text-muted block mb-0.5">Username</span>
              <span className="text-text-main font-medium">
                {user?.username ? `@${user.username}` : 'No username set'}
              </span>
            </div>

            <div>
              <span className="text-text-muted block mb-0.5">Internal Tenant UUID</span>
              <span className="font-mono text-primary font-medium break-all text-[11px]">
                {tenantId || profile?.tenant_id || '—'}
              </span>
            </div>
          </div>
        </div>

        {/* Session Security Card */}
        <div className="bg-surface border border-border rounded-2xl p-6 flex flex-col gap-4 shadow-xs">
          <div className="flex items-center gap-2.5 pb-3 border-b border-border">
            <Shield className="w-5 h-5 text-success" />
            <h2 className="text-sm font-semibold text-text-main">Security & Encryption</h2>
          </div>

          <div className="space-y-3 text-xs text-text-secondary">
            <div className="flex justify-between items-center py-1">
              <span className="text-text-muted">Website Session Cookie:</span>
              <span className="font-mono text-success font-medium text-[11px]">seasearch_session (HttpOnly)</span>
            </div>
            <div className="flex justify-between items-center py-1">
              <span className="text-text-muted">CSRF Protection:</span>
              <span className="text-success font-medium">Active (Double-Submit Header)</span>
            </div>
            <div className="flex justify-between items-center py-1">
              <span className="text-text-muted">MTProto Session Storage:</span>
              <span className="font-mono text-text-main font-medium text-[11px]">AES-256-GCM Encrypted</span>
            </div>
          </div>
        </div>

        {/* Danger Zone: Data Deletion & Disconnect */}
        <div className="bg-rose-50/50 border border-rose-200 rounded-2xl p-6 flex flex-col gap-4 shadow-xs">
          <div className="flex items-center gap-2.5 pb-3 border-b border-rose-200">
            <AlertTriangle className="w-5 h-5 text-error" />
            <h2 className="text-sm font-semibold text-error">Data Management & Revocation</h2>
          </div>

          <p className="text-xs text-text-secondary leading-relaxed">
            Disconnecting terminates your Telegram MTProto session and invalidates your active web session. Deleting indexed data permanently cascades through all chats, messages, and vector embeddings in your tenant.
          </p>

          <div className="flex flex-wrap gap-3 pt-2">
            <Button
              variant="secondary"
              size="sm"
              onClick={logout}
              className="text-xs border-border-strong text-text-main hover:bg-surface-subtle"
            >
              Disconnect Session & Sign Out
            </Button>
            <Button
              variant="secondary"
              size="sm"
              onClick={async () => {
                if (window.confirm("Are you sure you want to delete all locally indexed messages, vector embeddings, and session data? Remote Telegram messages will remain untouched.")) {
                  try {
                    const { apiClient } = await import('../lib/api/client');
                    await apiClient('/api/auth/delete-data', { method: 'POST' });
                    window.location.href = '/login';
                  } catch {
                    alert("Failed to delete local data.");
                  }
                }
              }}
              className="text-xs bg-error hover:bg-red-700 text-white border-transparent"
            >
              Delete My Data (Purge All Local Records)
            </Button>
          </div>
        </div>
      </main>
    </div>
  );
};
