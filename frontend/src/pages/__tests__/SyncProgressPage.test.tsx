import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import { SyncProgressPage } from '../SyncProgressPage';
import { AuthProvider } from '../../features/auth/context/AuthContext';
import * as authApi from '../../features/auth/api/authApi';
import { syncApi } from '../../features/sync/api/syncApi';

describe('SyncProgressPage', () => {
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
      total_indexed_chats: 2,
      total_indexed_messages: 50,
    });
  });

  it('renders sync status and triggers start sync', async () => {
    vi.spyOn(syncApi, 'getSyncStatus').mockResolvedValue({
      is_syncing: false,
      current_job: null,
      recent_jobs: [
        {
          job_id: 'job-prev-12345678',
          status: 'completed',
          started_at: '2026-11-23T10:00:00Z',
          finished_at: '2026-11-23T10:01:00Z',
          error_code: null,
        },
      ],
    });

    const startSpy = vi.spyOn(syncApi, 'startSync').mockResolvedValue({
      job: {
        job_id: 'job-new-87654321',
        status: 'completed',
        started_at: '2026-11-23T11:00:00Z',
        finished_at: '2026-11-23T11:01:00Z',
        error_code: null,
      },
      message: 'Synchronization completed successfully.',
    });

    render(
      <AuthProvider>
        <SyncProgressPage onNavigate={vi.fn()} />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByText('Synchronization Center')).toBeInTheDocument();
      expect(screen.getByText('job-prev...')).toBeInTheDocument();
    });

    const startBtn = screen.getByRole('button', { name: /Start Sync/i });
    fireEvent.click(startBtn);

    await waitFor(() => {
      expect(startSpy).toHaveBeenCalledWith(false);
    });
  });

  it('renders rate limit warning banner when job is in waiting_rate_limit state', async () => {
    vi.spyOn(syncApi, 'getSyncStatus').mockResolvedValue({
      is_syncing: false,
      current_job: {
        job_id: 'job-flood-wait-123',
        status: 'waiting_rate_limit',
        started_at: '2026-11-23T10:00:00Z',
        finished_at: null,
        error_code: 'FLOOD_WAIT_30S',
      },
      recent_jobs: [],
    });

    render(
      <AuthProvider>
        <SyncProgressPage onNavigate={vi.fn()} />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByText(/Simulated Telegram Rate Limit \(FloodWait\)/i)).toBeInTheDocument();
      expect(screen.getByText(/Rate Limited \(FloodWait\)/i)).toBeInTheDocument();
    });
  });
});
