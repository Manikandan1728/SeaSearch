import { describe, it, expect, vi, beforeEach } from 'vitest';
import * as clientModule from '../../../lib/api/client';
import {
  requestPhoneCode,
  verifyPhoneCode,
  verifyTwoFactor,
  fetchSessionStatus,
  fetchUserProfile,
  logout,
} from './authApi';

describe('authApi', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('requestPhoneCode posts phone number and returns challenge', async () => {
    const mockChallenge = {
      challenge_id: 'chal_123',
      phone_number_masked: '+1202***0123',
      delivery_type: 'telegram_app',
      expires_in_seconds: 300,
      state: 'CODE_REQUESTED',
    };

    const spy = vi.spyOn(clientModule, 'apiClient').mockResolvedValue(mockChallenge);

    const result = await requestPhoneCode('+12025550123');
    expect(spy).toHaveBeenCalledWith('/api/auth/phone', expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({ phone_number: '+12025550123' }),
    }));
    expect(result).toEqual(mockChallenge);
  });

  it('verifyPhoneCode submits challenge_id and code', async () => {
    const mockResponse = {
      session_id: 'ss_test_1',
      user: {
        user_id: 'usr_1',
        telegram_user_id: 112233,
        phone_number_masked: '+1202***0123',
        username: 'alice',
        first_name: 'Alice',
      },
      created_at: '2026-11-23T00:00:00Z',
      expires_at: '2026-11-24T00:00:00Z',
      authenticated: true,
    };

    const spy = vi.spyOn(clientModule, 'apiClient').mockResolvedValue(mockResponse);

    const result = await verifyPhoneCode('chal_123', '12345');
    expect(spy).toHaveBeenCalledWith('/api/auth/verify-code', expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({ challenge_id: 'chal_123', code: '12345' }),
    }));
    expect(result).toEqual(mockResponse);
  });

  it('verifyTwoFactor submits password', async () => {
    const mockResponse = {
      session_id: 'ss_test_2fa',
      user: {
        user_id: 'usr_2fa',
        telegram_user_id: 998877,
        phone_number_masked: '+1202***9999',
        username: 'bob',
        first_name: 'Bob',
      },
      created_at: '2026-11-23T00:00:00Z',
      expires_at: '2026-11-24T00:00:00Z',
      authenticated: true,
    };

    const spy = vi.spyOn(clientModule, 'apiClient').mockResolvedValue(mockResponse);

    const result = await verifyTwoFactor('chal_999', 'my_cloud_password');
    expect(spy).toHaveBeenCalledWith('/api/auth/verify-2fa', expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({ challenge_id: 'chal_999', password: 'my_cloud_password' }),
    }));
    expect(result).toEqual(mockResponse);
  });

  it('fetchSessionStatus performs GET /api/auth/session', async () => {
    const mockStatus = {
      authenticated: true,
      session_id: 'ss_active',
      user: null,
      csrf_token: 'csrf_123',
      expires_at: '2026-11-24T00:00:00Z',
    };

    const spy = vi.spyOn(clientModule, 'apiClient').mockResolvedValue(mockStatus);

    const result = await fetchSessionStatus();
    expect(spy).toHaveBeenCalledWith('/api/auth/session', expect.objectContaining({ method: 'GET' }));
    expect(result.authenticated).toBe(true);
  });

  it('fetchUserProfile performs GET /api/me', async () => {
    const mockProfile = {
      user_id: 'usr_1',
      telegram_user_id: 112233,
      username: 'alice',
      display_name: 'Alice',
      tenant_id: 'tenant_abc',
      is_authenticated: true,
      total_indexed_chats: 0,
      total_indexed_messages: 0,
    };

    const spy = vi.spyOn(clientModule, 'apiClient').mockResolvedValue(mockProfile);

    const result = await fetchUserProfile();
    expect(spy).toHaveBeenCalledWith('/api/me', expect.objectContaining({ method: 'GET' }));
    expect(result.tenant_id).toBe('tenant_abc');
  });

  it('logout performs POST /api/auth/logout', async () => {
    const mockLogout = { status: 'logged_out', message: 'Session successfully terminated.' };
    const spy = vi.spyOn(clientModule, 'apiClient').mockResolvedValue(mockLogout);

    const result = await logout();
    expect(spy).toHaveBeenCalledWith('/api/auth/logout', expect.objectContaining({ method: 'POST' }));
    expect(result.status).toBe('logged_out');
  });
});
