/**
 * SeaSearch 2FA Cloud Password Verification Page.
 * Displayed only when the Telegram account has Two-Step Verification enabled.
 * Styled with Rose + Warm White theme.
 */

import React, { useState } from 'react';
import { useAuth } from '../features/auth/context/AuthContext';
import { Button } from '../components/ui/Button';
import { Lock, AlertCircle, Eye, EyeOff, ArrowLeft } from 'lucide-react';

interface Verify2FaPageProps {
  onNavigate: (to: string) => void;
}

export const Verify2FaPage: React.FC<Verify2FaPageProps> = ({ onNavigate }) => {
  const { submit2Fa, resetToLogin, isLoading, error, clearError } = useAuth();
  const [password, setPassword] = useState<string>('mock_2fa_secret');
  const [showPassword, setShowPassword] = useState<boolean>(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLocalError(null);
    clearError();

    if (!password) {
      setLocalError('Please enter your 2FA password');
      return;
    }

    const success = await submit2Fa(password);
    if (success) {
      // Trigger background auto-sync across all chats and navigate to search
      try {
        const { syncApi } = await import('../features/sync/api/syncApi');
        syncApi.autoStartSync().catch(() => {});
      } catch {
        // Non-blocking background trigger
      }
      onNavigate('/search');
    }
  };

  const handleBack = () => {
    resetToLogin();
    onNavigate('/login');
  };

  return (
    <div className="min-h-screen flex flex-col justify-center items-center bg-background px-4 py-12 text-text-main font-sans">
      <div className="w-full max-w-md bg-surface border border-border rounded-2xl p-6 sm:p-8 shadow-xs">
        {/* Branding & Icon */}
        <div className="flex flex-col items-center text-center mb-6">
          <div className="w-12 h-12 rounded-xl bg-primary-tint border border-rose-200 flex items-center justify-center text-primary mb-3">
            <Lock className="w-7 h-7" />
          </div>
          <h1 className="text-xl font-bold tracking-tight text-text-main">Two-Step Verification</h1>
          <p className="text-xs text-text-muted mt-1 max-w-xs">
            This Telegram account is protected by an additional cloud password.
          </p>
        </div>

        {/* Error Banner */}
        {(localError || error) && (
          <div className="mb-4 p-3 rounded-lg bg-rose-50 border border-rose-200 flex items-center gap-2 text-error text-xs">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{localError || error}</span>
          </div>
        )}

        {/* 2FA Form */}
        <form onSubmit={handleSubmit} className="flex flex-col gap-4">
          <div>
            <label className="block text-xs font-medium text-text-secondary mb-1.5">
              Cloud Password
            </label>
            <div className="relative">
              <input
                type={showPassword ? 'text' : 'password'}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Enter password"
                autoFocus
                disabled={isLoading}
                className="w-full pl-3 pr-10 py-2.5 bg-surface border border-border-strong rounded-lg text-sm text-text-main placeholder-text-muted focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary transition"
              />
              <button
                type="button"
                onClick={() => setShowPassword(!showPassword)}
                className="absolute inset-y-0 right-0 pr-3 flex items-center text-text-muted hover:text-text-main"
              >
                {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
              </button>
            </div>
            <p className="text-[11px] text-text-muted mt-1">
              Your password is sent directly to the Telegram server over encrypted channels.
            </p>
          </div>

          <Button
            type="submit"
            variant="primary"
            size="md"
            isLoading={isLoading}
            className="w-full mt-2 justify-center"
          >
            Authenticate
          </Button>

          <button
            type="button"
            onClick={handleBack}
            disabled={isLoading}
            className="mt-2 flex items-center justify-center gap-1.5 text-xs text-text-muted hover:text-text-main transition"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to Phone Entry
          </button>
        </form>
      </div>
    </div>
  );
};
