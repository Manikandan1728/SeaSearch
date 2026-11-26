/**
 * frontend/src/components/layout/AppShell.tsx
 *
 * Authenticated Application Shell with responsive navigation.
 * Uses Rose + Warm White professional design system.
 */

import React, { useState, useEffect } from 'react';
import { useAuth } from '../../features/auth/context/AuthContext';
import {
  ShieldCheck,
  Search,
  LayoutDashboard,
  MessageSquare,
  RefreshCw,
  Settings,
  LogOut,
  Menu,
  X,
} from 'lucide-react';
import { Button } from '../ui/Button';

export interface AppShellProps {
  currentPath: string;
  onNavigate: (to: string) => void;
  children: React.ReactNode;
}

interface NavItem {
  id: string;
  label: string;
  path: string;
  icon: React.ComponentType<{ className?: string }>;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'dashboard', label: 'Dashboard', path: '/dashboard', icon: LayoutDashboard },
  { id: 'search', label: 'Search', path: '/search', icon: Search },
  { id: 'chats', label: 'My Chats', path: '/chats', icon: MessageSquare },
  { id: 'sync', label: 'Synchronization', path: '/sync', icon: RefreshCw },
  { id: 'settings', label: 'Settings', path: '/settings', icon: Settings },
];

export const AppShell: React.FC<AppShellProps> = ({ currentPath, onNavigate, children }) => {
  const { user, profile, logout, isLoading } = useAuth();
  const [mobileMenuOpen, setMobileMenuOpen] = useState<boolean>(false);
  const [runtimeStatus, setRuntimeStatus] = useState<'live' | 'offline' | 'checking'>('checking');

  useEffect(() => {
    let mounted = true;
    const checkRuntime = async () => {
      try {
        const res = await fetch('/api/v1/health');
        if (!res.ok) throw new Error('Health check failed');
        const data = await res.json();
        if (mounted) {
          setRuntimeStatus(data.telegram_live ? 'live' : 'offline');
        }
      } catch {
        if (mounted) {
          setRuntimeStatus('offline');
        }
      }
    };
    checkRuntime();
    const interval = setInterval(checkRuntime, 15000);
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  const handleNavClick = (path: string) => {
    setMobileMenuOpen(false);
    onNavigate(path);
  };

  return (
    <div className="min-h-screen flex flex-col bg-background text-text-main font-sans">
      {/* Top Header / Desktop & Mobile Bar */}
      <header className="border-b border-border bg-surface/95 backdrop-blur-md sticky top-0 z-30 px-4 sm:px-8 py-3 flex items-center justify-between">
        {/* Left: Brand & Desktop Nav Links */}
        <div className="flex items-center gap-6">
          <button
            type="button"
            onClick={() => handleNavClick('/dashboard')}
            className="flex items-center gap-3 focus:outline-none focus:ring-2 focus:ring-primary/20 rounded-lg p-1 text-left"
            aria-label="SeaSearch Home"
          >
            <div className="w-8 h-8 rounded-lg bg-primary-tint border border-rose-200 flex items-center justify-center text-primary">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-bold text-base text-text-main tracking-tight">SeaSearch</span>
                {runtimeStatus === 'live' ? (
                  <span className="text-[10px] uppercase font-semibold px-1.5 py-0.5 rounded bg-success-tint text-success border border-teal-200 flex items-center gap-1" title="Real-time Telegram MTProto session active">
                    <span className="w-1.5 h-1.5 rounded-full bg-success animate-pulse" />
                    Live
                  </span>
                ) : runtimeStatus === 'offline' ? (
                  <span className="text-[10px] uppercase font-semibold px-1.5 py-0.5 rounded bg-rose-50 text-error border border-rose-200 flex items-center gap-1" title="Backend or Telegram connection offline">
                    <span className="w-1.5 h-1.5 rounded-full bg-error" />
                    Offline
                  </span>
                ) : (
                  <span className="text-[10px] uppercase font-semibold px-1.5 py-0.5 rounded bg-amber-50 text-warning border border-amber-200 flex items-center gap-1" title="Connecting to runtime services...">
                    <span className="w-1.5 h-1.5 rounded-full bg-warning animate-ping" />
                    Connecting
                  </span>
                )}
              </div>
            </div>
          </button>

          {/* Desktop Nav Items */}
          <nav className="hidden md:flex items-center gap-1" aria-label="Main Navigation">
            {NAV_ITEMS.map((item) => {
              const isActive = currentPath === item.path;
              const Icon = item.icon;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNavClick(item.path)}
                  className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                    isActive
                      ? 'bg-primary-tint text-primary border border-rose-200 shadow-xs font-semibold'
                      : 'text-text-secondary hover:text-text-main hover:bg-surface-subtle'
                  }`}
                  aria-current={isActive ? 'page' : undefined}
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        {/* Right: User Profile & Actions */}
        <div className="flex items-center gap-3">
          <div className="text-right hidden sm:block">
            <div className="text-xs font-semibold text-text-main">
              {profile?.display_name || user?.first_name || 'Telegram User'}
            </div>
            <div className="text-[11px] text-text-muted font-mono">
              ID: {user?.telegram_user_id || '—'}
            </div>
          </div>

          <Button
            variant="secondary"
            size="sm"
            onClick={logout}
            isLoading={isLoading}
            className="hidden sm:flex items-center gap-1.5 text-xs"
            title="Sign out of SeaSearch"
          >
            <LogOut className="w-3.5 h-3.5" />
            <span>Sign Out</span>
          </Button>

          {/* Mobile Menu Toggle Button */}
          <button
            type="button"
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
            className="md:hidden p-2 rounded-lg text-text-secondary hover:text-text-main hover:bg-surface-subtle focus:outline-none"
            aria-label={mobileMenuOpen ? 'Close Navigation Menu' : 'Open Navigation Menu'}
            aria-expanded={mobileMenuOpen}
          >
            {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </header>

      {/* Mobile Drawer Menu */}
      {mobileMenuOpen && (
        <div className="md:hidden bg-surface border-b border-border px-4 py-3 flex flex-col gap-1.5">
          {NAV_ITEMS.map((item) => {
            const isActive = currentPath === item.path;
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNavClick(item.path)}
                className={`flex items-center gap-2.5 px-3.5 py-2 rounded-xl text-xs font-medium w-full text-left transition-colors ${
                  isActive
                    ? 'bg-primary-tint text-primary border border-rose-200 font-semibold'
                    : 'text-text-secondary hover:text-text-main hover:bg-surface-subtle'
                }`}
                aria-current={isActive ? 'page' : undefined}
              >
                <Icon className="w-4 h-4" />
                <span>{item.label}</span>
              </button>
            );
          })}

          <div className="pt-2 border-t border-border flex items-center justify-between">
            <span className="text-xs text-text-muted font-mono">
              ID: {user?.telegram_user_id || '—'}
            </span>
            <Button
              variant="outline"
              size="sm"
              onClick={logout}
              isLoading={isLoading}
              className="text-xs py-1 px-3"
            >
              <LogOut className="w-3 h-3 mr-1" />
              <span>Sign Out</span>
            </Button>
          </div>
        </div>
      )}

      {/* Main Page Area */}
      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-8 py-8 flex flex-col gap-6">
        {children}
      </main>

      {/* Safe Responsive Footer */}
      <footer className="border-t border-border bg-surface py-4 px-4 sm:px-8 text-center text-xs text-text-muted">
        SeaSearch — Authenticated Telegram Knowledge Retrieval Platform ({runtimeStatus === 'live' ? 'Live MTProto Integration Connected' : 'Offline Mode'})
      </footer>
    </div>
  );
};
