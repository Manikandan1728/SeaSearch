import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor, act } from '@testing-library/react';
import { AuthProvider, useAuth } from './AuthContext';
import * as authApi from '../api/authApi';

const TestConsumer: React.FC = () => {
  const { step, user, tenantId, submitPhone, submitCode, submit2Fa, logout } = useAuth();
  return (
    <div>
      <div data-testid="step">{step}</div>
      <div data-testid="user">{user?.first_name || 'no-user'}</div>
      <div data-testid="tenant">{tenantId || 'no-tenant'}</div>
      <button onClick={() => submitPhone('+12025550123')}>Submit Phone</button>
      <button onClick={() => submitCode('12345')}>Submit Code</button>
      <button onClick={() => submit2Fa('pass123')}>Submit 2FA</button>
      <button onClick={() => logout()}>Sign Out</button>
    </div>
  );
};

describe('AuthContext', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('restores unauthenticated state when no session exists', async () => {
    vi.spyOn(authApi, 'fetchSessionStatus').mockResolvedValue({
      authenticated: false,
      session_id: null,
      user: null,
      csrf_token: null,
      expires_at: null,
    });

    render(
      <AuthProvider>
        <TestConsumer />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId('step')).toHaveTextContent('UNAUTHENTICATED');
    });
    expect(screen.getByTestId('user')).toHaveTextContent('no-user');
    expect(screen.getByTestId('tenant')).toHaveTextContent('no-tenant');
  });

  it('restores authenticated session and hydates tenant', async () => {
    vi.spyOn(authApi, 'fetchSessionStatus').mockResolvedValue({
      authenticated: true,
      session_id: 'ss_alice_123',
      user: {
        user_id: 'usr_1',
        telegram_user_id: 112233,
        phone_number_masked: '+1202***0123',
        username: 'alice',
        first_name: 'Alice',
      },
      csrf_token: 'csrf_xyz',
      expires_at: '2026-11-24T00:00:00Z',
    });

    vi.spyOn(authApi, 'fetchUserProfile').mockResolvedValue({
      user_id: 'usr_1',
      telegram_user_id: 112233,
      username: 'alice',
      display_name: 'Alice',
      tenant_id: 'tenant_uuid_alice',
      is_authenticated: true,
      total_indexed_chats: 0,
      total_indexed_messages: 0,
    });

    render(
      <AuthProvider>
        <TestConsumer />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId('step')).toHaveTextContent('AUTHENTICATED');
      expect(screen.getByTestId('user')).toHaveTextContent('Alice');
      expect(screen.getByTestId('tenant')).toHaveTextContent('tenant_uuid_alice');
    });
  });

  it('executes phone submission transitioning to AWAITING_OTP', async () => {
    vi.spyOn(authApi, 'fetchSessionStatus').mockResolvedValue({
      authenticated: false,
      session_id: null,
      user: null,
      csrf_token: null,
      expires_at: null,
    });

    vi.spyOn(authApi, 'requestPhoneCode').mockResolvedValue({
      challenge_id: 'chal_abc',
      phone_number_masked: '+1202***0123',
      delivery_type: 'telegram_app',
      expires_in_seconds: 300,
      state: 'CODE_REQUESTED',
    });

    render(
      <AuthProvider>
        <TestConsumer />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId('step')).toHaveTextContent('UNAUTHENTICATED');
    });

    await act(async () => {
      screen.getByText('Submit Phone').click();
    });

    await waitFor(() => {
      expect(screen.getByTestId('step')).toHaveTextContent('AWAITING_OTP');
    });
  });

  it('executes logout resetting to UNAUTHENTICATED', async () => {
    vi.spyOn(authApi, 'fetchSessionStatus').mockResolvedValue({
      authenticated: true,
      session_id: 'ss_alice_123',
      user: {
        user_id: 'usr_1',
        telegram_user_id: 112233,
        phone_number_masked: '+1202***0123',
        username: 'alice',
        first_name: 'Alice',
      },
      csrf_token: 'csrf_xyz',
      expires_at: '2026-11-24T00:00:00Z',
    });
    vi.spyOn(authApi, 'fetchUserProfile').mockResolvedValue({
      user_id: 'usr_1',
      telegram_user_id: 112233,
      username: 'alice',
      display_name: 'Alice',
      tenant_id: 'tenant_uuid_alice',
      is_authenticated: true,
      total_indexed_chats: 0,
      total_indexed_messages: 0,
    });
    vi.spyOn(authApi, 'logout').mockResolvedValue({ status: 'logged_out', message: 'ok' });

    render(
      <AuthProvider>
        <TestConsumer />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByTestId('step')).toHaveTextContent('AUTHENTICATED');
    });

    await act(async () => {
      screen.getByText('Sign Out').click();
    });

    await waitFor(() => {
      expect(screen.getByTestId('step')).toHaveTextContent('UNAUTHENTICATED');
      expect(screen.getByTestId('user')).toHaveTextContent('no-user');
      expect(screen.getByTestId('tenant')).toHaveTextContent('no-tenant');
    });
  });
});
