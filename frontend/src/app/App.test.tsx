import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { App } from './App';
import * as authApi from '../features/auth/api/authApi';

describe('App Root Component', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('renders login page when unauthenticated', async () => {
    vi.spyOn(authApi, 'fetchSessionStatus').mockResolvedValue({
      authenticated: false,
      session_id: null,
      user: null,
      csrf_token: null,
      expires_at: null,
    });

    render(<App />);

    // Shows restoring screen then lands on LoginPage
    await waitFor(() => {
      expect(screen.getByText('Telegram Phone Number (E.164)')).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /Request Login Code/i })).toBeInTheDocument();
    });
  });

  it('renders search or dashboard when authenticated session exists', async () => {
    vi.spyOn(authApi, 'fetchSessionStatus').mockResolvedValue({
      authenticated: true,
      session_id: 'ss_app_test',
      user: {
        user_id: 'usr_app_1',
        telegram_user_id: 12345678,
        phone_number_masked: '+1202***0123',
        username: 'app_tester',
        first_name: 'App Tester',
      },
      csrf_token: 'csrf_app',
      expires_at: '2026-11-24T00:00:00Z',
    });

    vi.spyOn(authApi, 'fetchUserProfile').mockResolvedValue({
      user_id: 'usr_app_1',
      telegram_user_id: 12345678,
      username: 'app_tester',
      display_name: 'App Tester',
      tenant_id: 'tenant_app_test_uuid',
      is_authenticated: true,
      total_indexed_chats: 0,
      total_indexed_messages: 0,
    });

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText('Search Messages')).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /Sign Out/i })).toBeInTheDocument();
    });
  });
});
