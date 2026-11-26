import { describe, it, expect, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { DashboardPage } from '../../pages/DashboardPage';
import { AuthProvider } from '../auth/context/AuthContext';
import * as authApi from '../auth/api/authApi';

describe('DashboardPage', () => {
  it('renders tenant information and honest empty states', async () => {
    vi.spyOn(authApi, 'fetchSessionStatus').mockResolvedValue({
      authenticated: true,
      session_id: 'ss_pilot_test',
      user: {
        user_id: 'usr_pilot_1',
        telegram_user_id: 88776655,
        phone_number_masked: '+1202***0123',
        username: 'pilot_user',
        first_name: 'Pilot Operator',
      },
      csrf_token: 'csrf_pilot',
      expires_at: '2026-11-24T00:00:00Z',
    });

    vi.spyOn(authApi, 'fetchUserProfile').mockResolvedValue({
      user_id: 'usr_pilot_1',
      telegram_user_id: 88776655,
      username: 'pilot_user',
      display_name: 'Pilot Operator',
      tenant_id: 'tenant_pilot_uuid_999',
      is_authenticated: true,
      total_indexed_chats: 0,
      total_indexed_messages: 0,
    });

    const onNavigateMock = vi.fn();
    render(
      <AuthProvider>
        <DashboardPage onNavigate={onNavigateMock} />
      </AuthProvider>
    );

    await waitFor(() => {
      // Verify SeaSearch branding & Mock Auth Active badge
      expect(screen.getByText('SeaSearch')).toBeInTheDocument();
      expect(screen.getByText('Mock Auth Active')).toBeInTheDocument();

      // Verify Honest empty states
      expect(screen.getByText('No Telegram Chats Connected Yet')).toBeInTheDocument();
      expect(screen.getByText(/discover your Telegram channels/i)).toBeInTheDocument();

      // Verify Connect Telegram Chats button is enabled
      const connectBtn = screen.getByRole('button', { name: /Connect Telegram Chats/i });
      expect(connectBtn).toBeEnabled();

      // Verify Search Preview
      expect(screen.getByText('Search Preview')).toBeInTheDocument();
      expect(screen.getByText('Awaiting Ingestion')).toBeInTheDocument();
    });
  });
});
