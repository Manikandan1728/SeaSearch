/**
 * SeaSearch OTP Code Verification Page.
 * User submits verification code received via Telegram.
 * Styled with Rose + Warm White theme.
 */

import React, { useState } from 'react';
import { useAuth } from '../features/auth/context/AuthContext';
import { Button } from '../components/ui/Button';
import { KeyRound, AlertCircle, ArrowLeft, Info } from 'lucide-react';

interface VerifyCodePageProps {
  onNavigate: (to: string) => void;
}

export const VerifyCodePage: React.FC<VerifyCodePageProps> = ({ onNavigate }) => {
  const { challenge, submitCode, resetToLogin, isLoading, error, clearError } = useAuth();
  const [code, setCode] = useState<string>('');
  const [localError, setLocalError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLocalError(null);
    clearError();

    const clean = code.trim();
    if (!clean) {
      setLocalError('Please enter the verification code');
      return;
    }
    if (clean.length < 4 || clean.length > 10) {
      setLocalError('Verification code is typically 5 digits');
      return;
    }

    const success = await submitCode(clean);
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
            <KeyRound className="w-7 h-7" />
          </div>
          <h1 className="text-xl font-bold tracking-tight text-text-main">Enter Login Code</h1>
          <p className="text-xs text-text-muted mt-1">
            Sent to{' '}
            <span className="font-semibold text-text-secondary">
              {challenge?.phone_number_masked || 'your Telegram account'}
            </span>
          </p>
        </div>

        {/* Mock Mode Helper Notice */}
        <div className="mb-6 p-3 rounded-xl bg-surface-subtle border border-border flex items-start gap-2.5 text-text-secondary text-xs">
          <Info className="w-4 h-4 shrink-0 mt-0.5 text-primary" />
          <div>
            <span className="font-semibold block text-text-main">Mock Mode Helper</span>
            <span>Enter any valid 5-digit code (e.g. <code className="bg-primary-tint text-primary px-1 py-0.5 rounded font-mono text-[11px]">12345</code> or <code className="bg-primary-tint text-primary px-1 py-0.5 rounded font-mono text-[11px]">77777</code>) to simulate successful verification.</span>
          </div>
        </div>

        {/* Error Banner */}
        {(localError || error) && (
          <div className="mb-4 p-3 rounded-lg bg-rose-50 border border-rose-200 flex items-center gap-2 text-error text-xs">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{localError || error}</span>
          </div>
        )}

        {/* Code Form */}
        <form onSubmit={handleSubmit} className="flex flex-col gap-4">
          <div>
            <label className="block text-xs font-medium text-text-secondary mb-1.5">
              Verification Code
            </label>
            <input
              type="text"
              inputMode="numeric"
              maxLength={10}
              value={code}
              onChange={(e) => setCode(e.target.value.replace(/\s+/g, ''))}
              placeholder="12345"
              autoFocus
              disabled={isLoading}
              className="w-full px-4 py-2.5 text-center text-lg font-mono tracking-widest bg-surface border border-border-strong rounded-lg text-text-main placeholder-text-muted focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary transition"
            />
          </div>

          <Button
            type="submit"
            variant="primary"
            size="md"
            isLoading={isLoading}
            className="w-full mt-2 justify-center"
          >
            Verify and Continue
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
