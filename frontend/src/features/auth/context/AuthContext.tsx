/**
 * Authentication Context and State Machine.
 * Manages phone submission, OTP challenge, optional 2FA verification,
 * session restoration, user profile, tenant identity, and logout.
 */

import React, { createContext, useContext, useEffect, useState } from 'react';
import {
  AuthenticatedUser,
  AuthStep,
  PhoneCodeChallenge,
  UserProfileResponse,
} from '../types/auth';
import {
  fetchSessionStatus,
  fetchUserProfile,
  logout as logoutApi,
  requestPhoneCode,
  verifyPhoneCode,
  verifyTwoFactor,
} from '../api/authApi';

interface AuthContextType {
  step: AuthStep;
  user: AuthenticatedUser | null;
  profile: UserProfileResponse | null;
  tenantId: string | null;
  challenge: PhoneCodeChallenge | null;
  phoneNumber: string;
  isLoading: boolean;
  error: string | null;
  submitPhone: (phone: string) => Promise<boolean>;
  submitCode: (code: string) => Promise<boolean>;
  submit2Fa: (password: string) => Promise<boolean>;
  logout: () => Promise<void>;
  clearError: () => void;
  resetToLogin: () => void;
  restoreSession: () => Promise<void>;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [step, setStep] = useState<AuthStep>('INITIALIZING');
  const [user, setUser] = useState<AuthenticatedUser | null>(null);
  const [profile, setProfile] = useState<UserProfileResponse | null>(null);
  const [tenantId, setTenantId] = useState<string | null>(null);
  const [challenge, setChallenge] = useState<PhoneCodeChallenge | null>(null);
  const [phoneNumber, setPhoneNumber] = useState<string>('');
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const restoreSession = async () => {
    setIsLoading(true);
    setError(null);
    try {
      const statusRes = await fetchSessionStatus();
      if (statusRes.authenticated && statusRes.user) {
        setUser(statusRes.user);
        // Hydrate tenant profile
        try {
          const profileRes = await fetchUserProfile();
          setProfile(profileRes);
          setTenantId(profileRes.tenant_id);
        } catch {
          // If profile fetch fails, fallback to session tenant
          setTenantId(`tenant_${statusRes.user.telegram_user_id}`);
        }
        setStep('AUTHENTICATED');
      } else {
        setUser(null);
        setProfile(null);
        setTenantId(null);
        setStep('UNAUTHENTICATED');
      }
    } catch {
      setUser(null);
      setProfile(null);
      setTenantId(null);
      setStep('UNAUTHENTICATED');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    restoreSession();
  }, []);

  const submitPhone = async (phone: string): Promise<boolean> => {
    setIsLoading(true);
    setError(null);
    try {
      const chal = await requestPhoneCode(phone);
      setChallenge(chal);
      setPhoneNumber(phone);
      setStep('AWAITING_OTP');
      return true;
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Failed to request verification code';
      setError(message);
      return false;
    } finally {
      setIsLoading(false);
    }
  };

  const submitCode = async (code: string): Promise<boolean> => {
    if (!challenge) {
      setError('No active authentication challenge found');
      return false;
    }

    setIsLoading(true);
    setError(null);
    try {
      const res = await verifyPhoneCode(challenge.challenge_id, code);

      if ('state' in res && res.state === 'TWO_FACTOR_REQUIRED') {
        setStep('AWAITING_2FA');
        return true;
      }

      if ('authenticated' in res && res.authenticated) {
        setUser(res.user);
        try {
          const profileRes = await fetchUserProfile();
          setProfile(profileRes);
          setTenantId(profileRes.tenant_id);
        } catch {
          setTenantId(`tenant_${res.user.telegram_user_id}`);
        }
        setStep('AUTHENTICATED');
        setChallenge(null);
        return true;
      }

      setError('Verification could not complete.');
      return false;
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Invalid verification code';
      setError(message);
      return false;
    } finally {
      setIsLoading(false);
    }
  };

  const submit2Fa = async (password: string): Promise<boolean> => {
    if (!challenge) {
      setError('No active authentication challenge found');
      return false;
    }

    setIsLoading(true);
    setError(null);
    try {
      const res = await verifyTwoFactor(challenge.challenge_id, password);
      if (res.authenticated) {
        setUser(res.user);
        try {
          const profileRes = await fetchUserProfile();
          setProfile(profileRes);
          setTenantId(profileRes.tenant_id);
        } catch {
          setTenantId(`tenant_${res.user.telegram_user_id}`);
        }
        setStep('AUTHENTICATED');
        setChallenge(null);
        return true;
      }

      setError('Two-factor verification could not complete.');
      return false;
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Invalid 2FA password';
      setError(message);
      return false;
    } finally {
      setIsLoading(false);
    }
  };

  const logout = async () => {
    setIsLoading(true);
    try {
      await logoutApi();
    } catch {
      // Ignore network failures on logout; clear client state anyway
    } finally {
      setUser(null);
      setProfile(null);
      setTenantId(null);
      setChallenge(null);
      setPhoneNumber('');
      setError(null);
      setStep('UNAUTHENTICATED');
      setIsLoading(false);
    }
  };

  const clearError = () => setError(null);

  const resetToLogin = () => {
    setChallenge(null);
    setError(null);
    setStep('UNAUTHENTICATED');
  };

  return (
    <AuthContext.Provider
      value={{
        step,
        user,
        profile,
        tenantId,
        challenge,
        phoneNumber,
        isLoading,
        error,
        submitPhone,
        submitCode,
        submit2Fa,
        logout,
        clearError,
        resetToLogin,
        restoreSession,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export const useAuth = (): AuthContextType => {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
};
