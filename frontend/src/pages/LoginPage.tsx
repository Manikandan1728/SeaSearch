/**
 * SeaSearch Login Page.
 * Requests mobile phone number in E.164 format and initiates mock/live OTP challenge.
 * Styled with Rose + Warm White theme.
 */

import React, { useState } from 'react';
import { useAuth } from '../features/auth/context/AuthContext';
import { Button } from '../components/ui/Button';
import { ShieldCheck, Phone, AlertCircle } from 'lucide-react';

interface LoginPageProps {
  onNavigate: (to: string) => void;
}

export const LoginPage: React.FC<LoginPageProps> = ({ onNavigate }) => {
  const { submitPhone, isLoading, error, clearError } = useAuth();
  const [phoneNumber, setPhoneNumber] = useState<string>('');
  const [localError, setLocalError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLocalError(null);
    clearError();

    const clean = phoneNumber.trim();
    if (!clean) {
      setLocalError('Please enter your phone number');
      return;
    }
    if (!/^\+[1-9]\d{6,14}$/.test(clean.replace(/[\s\-\(\)]/g, ''))) {
      setLocalError('Phone number must be standard E.164 format (e.g. +919876543210 or +12025550123)');
      return;
    }

    const success = await submitPhone(clean);
    if (success) {
      onNavigate('/verify-code');
    }
  };

  return (
    <div className="min-h-screen flex flex-col justify-center items-center bg-background px-4 py-12 text-text-main font-sans">
      <div className="w-full max-w-md bg-surface border border-border rounded-2xl p-6 sm:p-8 shadow-xs">
        {/* Branding & Logo */}
        <div className="flex flex-col items-center text-center mb-6">
          <div className="w-12 h-12 rounded-xl bg-primary-tint border border-rose-200 flex items-center justify-center text-primary mb-3">
            <ShieldCheck className="w-7 h-7" />
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-text-main">SeaSearch</h1>
          <p className="text-xs text-text-muted mt-1 max-w-xs">
            Multi-User Telegram Message & Channel Search Engine
          </p>
        </div>

        {/* Error Banner */}
        {(localError || error) && (
          <div className="mb-4 p-3 rounded-lg bg-rose-50 border border-rose-200 flex items-center gap-2 text-error text-xs">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{localError || error}</span>
          </div>
        )}

        {/* Form */}
        <form onSubmit={handleSubmit} className="flex flex-col gap-4">
          <div>
            <label className="block text-xs font-medium text-text-secondary mb-1.5">
              Telegram Phone Number (E.164)
            </label>
            <div className="relative">
              <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none text-text-muted">
                <Phone className="w-4 h-4" />
              </div>
              <input
                type="tel"
                value={phoneNumber}
                onChange={(e) => setPhoneNumber(e.target.value)}
                placeholder="+12025550123"
                autoComplete="tel"
                disabled={isLoading}
                className="w-full pl-9 pr-3 py-2.5 bg-surface border border-border-strong rounded-lg text-sm text-text-main placeholder-text-muted focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary transition"
              />
            </div>
            <p className="text-[11px] text-text-muted mt-1">
              Include country code with leading + (e.g. +91 for India, +1 for US/CA, +44 for UK).
            </p>
          </div>

          <Button
            type="submit"
            variant="primary"
            size="md"
            isLoading={isLoading}
            className="w-full mt-2 justify-center"
          >
            Request Login Code
          </Button>
        </form>

        {/* Privacy Note */}
        <div className="mt-6 pt-4 border-t border-border text-center">
          <p className="text-[11px] text-text-muted leading-relaxed">
            Your credentials are never shared. SeaSearch stores encrypted MTProto sessions server-side under AES-256-GCM.
          </p>
        </div>
      </div>
    </div>
  );
};
