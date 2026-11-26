import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import { ChatSelectionPage } from '../ChatSelectionPage';
import { AuthProvider } from '../../features/auth/context/AuthContext';
import * as authApi from '../../features/auth/api/authApi';
import { syncApi } from '../../features/sync/api/syncApi';

describe('ChatSelectionPage', () => {
  beforeEach(() => {
    vi.restoreAllMocks();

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
  });

  it('renders discovered chats and toggles selection consent', async () => {
    const mockChats = [
      {
        chat_id: 'chat-uuid-1',
        telegram_chat_id: -1001111111111,
        title: 'Engineering Announcements',
        chat_type: 'channel',
        selected_for_sync: false,
        last_synced_at: null,
        status: 'pending',
      },
    ];

    vi.spyOn(syncApi, 'getChats').mockResolvedValue({
      total_chats: 1,
      chats: mockChats,
    });

    const updateSpy = vi.spyOn(syncApi, 'updateSelection').mockResolvedValue({
      updated_count: 1,
      status: 'ok',
    });

    const onNavigate = vi.fn();

    render(
      <AuthProvider>
        <ChatSelectionPage onNavigate={onNavigate} />
      </AuthProvider>
    );

    // Verify page loads with chat
    await waitFor(() => {
      expect(screen.getByText('Engineering Announcements')).toBeInTheDocument();
      expect(screen.getByText('channel')).toBeInTheDocument();
      expect(screen.getByText(/Strict User Consent Enforcement/i)).toBeInTheDocument();
    });

    // Click chat to toggle consent
    fireEvent.click(screen.getByText('Engineering Announcements'));

    await waitFor(() => {
      expect(updateSpy).toHaveBeenCalledWith(['chat-uuid-1'], true);
    });
  });

  it('triggers chat discovery when clicking discover button', async () => {
    vi.spyOn(syncApi, 'getChats').mockResolvedValue({
      total_chats: 0,
      chats: [],
    });

    const discoverSpy = vi.spyOn(syncApi, 'discoverChats').mockResolvedValue({
      total_chats: 1,
      chats: [
        {
          chat_id: 'chat-discovered-1',
          telegram_chat_id: -1002222222222,
          title: 'Newly Discovered Channel',
          chat_type: 'channel',
          selected_for_sync: false,
          last_synced_at: null,
          status: 'pending',
        },
      ],
    });

    render(
      <AuthProvider>
        <ChatSelectionPage onNavigate={vi.fn()} />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByText(/No Telegram Chats Discovered Yet/i)).toBeInTheDocument();
    });

    const discoverBtns = screen.getAllByRole('button', { name: /Discover/i });
    fireEvent.click(discoverBtns[0]);

    await waitFor(() => {
      expect(discoverSpy).toHaveBeenCalled();
      expect(screen.getByText('Newly Discovered Channel')).toBeInTheDocument();
    });
  });
});
