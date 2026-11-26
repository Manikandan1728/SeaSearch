/**
 * Lightweight client-side router for SeaSearch.
 * Uses browser History API (pushState/popstate) without external router dependencies.
 */

import React, { createContext, useContext, useEffect, useState } from 'react';
import { useAuth } from '../features/auth/context/AuthContext';
import { LoginPage } from '../pages/LoginPage';
import { VerifyCodePage } from '../pages/VerifyCodePage';
import { Verify2FaPage } from '../pages/Verify2FaPage';
import { DashboardPage } from '../pages/DashboardPage';
import { SettingsPage } from '../pages/SettingsPage';
import { SearchPage } from '../pages/SearchPage';
import { ChatSelectionPage } from '../pages/ChatSelectionPage';
import { SyncProgressPage } from '../pages/SyncProgressPage';
import { NotFoundPage } from '../pages/NotFoundPage';
import { Spinner } from '../components/ui/Spinner';

interface RouterContextType {
  pathname: string;
  navigate: (to: string) => void;
}

const RouterContext = createContext<RouterContextType | undefined>(undefined);

export const useNavigate = (): ((to: string) => void) => {
  const context = useContext(RouterContext);
  if (!context) {
    throw new Error('useNavigate must be used within Router');
  }
  return context.navigate;
};

export const useLocation = (): { pathname: string } => {
  const context = useContext(RouterContext);
  if (!context) {
    throw new Error('useLocation must be used within Router');
  }
  return { pathname: context.pathname };
};

export const AppRouter: React.FC = () => {
  const [pathname, setPathname] = useState<string>(
    typeof window !== 'undefined' ? window.location.pathname || '/' : '/'
  );
  const { step } = useAuth();

  useEffect(() => {
    const handlePopState = () => {
      setPathname(window.location.pathname || '/');
    };
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, []);

  const navigate = (to: string) => {
    if (typeof window !== 'undefined') {
      window.history.pushState({}, '', to);
      setPathname(to);
    }
  };

  // Loading screen while restoring session
  if (step === 'INITIALIZING') {
    return (
      <div className="min-h-screen flex flex-col items-center justify-center bg-slate-900 text-white">
        <Spinner size="lg" />
        <p className="mt-4 text-sm text-slate-400 font-medium">Restoring SeaSearch session...</p>
      </div>
    );
  }

  // Auth-state routing redirects
  if (step === 'AUTHENTICATED') {
    if (pathname === '/login' || pathname === '/verify-code' || pathname === '/verify-2fa' || pathname === '/') {
      return <SearchPage onNavigate={navigate} />;
    }
    if (pathname === '/dashboard') {
      return <DashboardPage onNavigate={navigate} />;
    }
    if (pathname === '/search') {
      return <SearchPage onNavigate={navigate} />;
    }
    if (pathname === '/chats') {
      return <ChatSelectionPage onNavigate={navigate} />;
    }
    if (pathname === '/sync') {
      return <SyncProgressPage onNavigate={navigate} />;
    }
    if (pathname === '/settings') {
      return <SettingsPage onNavigate={navigate} />;
    }
    return <NotFoundPage onNavigate={navigate} />;
  }

  // Unauthenticated routing
  if (step === 'AWAITING_OTP') {
    return <VerifyCodePage onNavigate={navigate} />;
  }

  if (step === 'AWAITING_2FA') {
    return <Verify2FaPage onNavigate={navigate} />;
  }

  // Default unauthenticated pages
  if (pathname === '/dashboard' || pathname === '/settings' || pathname === '/') {
    return <LoginPage onNavigate={navigate} />;
  }

  if (pathname === '/login') {
    return <LoginPage onNavigate={navigate} />;
  }

  return (
    <RouterContext.Provider value={{ pathname, navigate }}>
      <NotFoundPage onNavigate={navigate} />
    </RouterContext.Provider>
  );
};
