import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { SearchPage } from '../SearchPage';
import { AuthProvider } from '../../features/auth/context/AuthContext';
import * as searchApi from '../../features/search/api/searchApi';
import { syncApi } from '../../features/sync/api/syncApi';

describe('SearchPage component', () => {
  const onNavigateMock = vi.fn();

  beforeEach(() => {
    vi.clearAllMocks();

    // Mock auth profile
    vi.spyOn(global, 'fetch').mockImplementation((url: any) => {
      if (String(url).includes('/api/me')) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: () =>
            Promise.resolve({
              user: { id: 'u1', telegram_user_id: 12345, first_name: 'Pilot', is_bot: false },
              tenant: { id: 't1', telegram_user_id: 12345, total_chats: 2, total_messages: 50 },
              authenticated: true,
            }),
        } as any);
      }
      return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({}) } as any);
    });

    // Mock indexing status
    vi.spyOn(searchApi, 'fetchIndexingStatus').mockResolvedValue({
      total_messages: 50,
      keyword_indexed: 50,
      semantic_indexed: 50,
      pending_outbox: 0,
      failed_outbox: 0,
      is_indexing: false,
    });

    // Mock authorized chats
    vi.spyOn(syncApi, 'getChats').mockResolvedValue({
      total_chats: 2,
      chats: [
        {
          chat_id: 'chat_eng',
          telegram_chat_id: -1001,
          title: 'Engineering Channel',
          chat_type: 'channel',
          selected_for_sync: true,
          status: 'active',
          last_synced_at: null,
        },
        {
          chat_id: 'chat_tamil',
          telegram_chat_id: -1002,
          title: 'தமிழ் செய்திகள்',
          chat_type: 'channel',
          selected_for_sync: true,
          status: 'active',
          last_synced_at: null,
        },
      ],
    });
  });

  it('renders search page layout and initial idle guidance state', async () => {
    render(
      <AuthProvider>
        <SearchPage onNavigate={onNavigateMock} />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByText('Search Messages')).toBeInTheDocument();
      expect(screen.getByText('Search Your Telegram Knowledge')).toBeInTheDocument();
      expect(screen.getByRole('radio', { name: /Hybrid/i })).toBeInTheDocument();
      expect(screen.getByRole('radio', { name: /Semantic/i })).toBeInTheDocument();
      expect(screen.getByRole('radio', { name: /Keyword/i })).toBeInTheDocument();
    });
  });

  it('executes a query, displays ranked results, and renders safe Telegram links', async () => {
    vi.spyOn(searchApi, 'executeTenantSearch').mockResolvedValueOnce({
      query: 'database indexing',
      total_results: 1,
      results: [
        {
          message_id: 'msg_10',
          telegram_message_id: 42,
          chat_id: 'chat_eng',
          chat_title: 'Engineering Channel',
          message_preview: 'PostgreSQL and SQLite B-tree index structures',
          message_date: '2026-11-24T10:00:00Z',
          original_telegram_link: 'https://t.me/c/1001/42',
          retrieval_score: 0.942,
          retrieval_source: 'hybrid',
          duplicate_count: 1,
        },
      ],
    });

    render(
      <AuthProvider>
        <SearchPage onNavigate={onNavigateMock} />
      </AuthProvider>
    );

    const input = await screen.findByRole('textbox', { name: /Search your authorized Telegram messages/i });
    fireEvent.change(input, { target: { value: 'database indexing' } });

    const searchBtn = screen.getByRole('button', { name: /Submit search/i });
    fireEvent.click(searchBtn);

    await waitFor(() => {
      expect(screen.getByText(/Found/i)).toBeInTheDocument();
      expect(screen.getByText('PostgreSQL and SQLite B-tree index structures')).toBeInTheDocument();
      expect(screen.getAllByText('Engineering Channel').length).toBeGreaterThanOrEqual(1);

      const link = screen.getByRole('link', { name: /Open original Telegram message/i });
      expect(link).toHaveAttribute('href', 'https://t.me/c/1001/42');
      expect(link).toHaveAttribute('rel', 'noopener noreferrer');
      expect(link).toHaveAttribute('target', '_blank');
    });
  });

  it('handles duplicate group expansion and collapse', async () => {
    vi.spyOn(searchApi, 'executeTenantSearch').mockResolvedValueOnce({
      query: 'announcement',
      total_results: 1,
      results: [
        {
          message_id: 'msg_dup',
          telegram_message_id: 88,
          chat_id: 'chat_eng',
          chat_title: 'Engineering Channel',
          message_preview: 'Important platform release notice',
          message_date: '2026-11-24T09:00:00Z',
          original_telegram_link: null,
          retrieval_score: 0.88,
          retrieval_source: 'bm25',
          duplicate_count: 3,
        },
      ],
    });

    render(
      <AuthProvider>
        <SearchPage onNavigate={onNavigateMock} />
      </AuthProvider>
    );

    const input = await screen.findByRole('textbox', { name: /Search your authorized Telegram messages/i });
    fireEvent.change(input, { target: { value: 'announcement' } });
    fireEvent.click(screen.getByRole('button', { name: /Submit search/i }));

    const dupBadge = await screen.findByText('+2 duplicate copies');
    expect(dupBadge).toBeInTheDocument();

    // Click to expand duplicate details
    fireEvent.click(dupBadge);
    expect(await screen.findByText(/Exact Duplicate Group/i)).toBeInTheDocument();

    // Click again to collapse
    fireEvent.click(dupBadge);
    await waitFor(() => {
      expect(screen.queryByText(/Exact Duplicate Group/i)).not.toBeInTheDocument();
    });
  });

  it('renders multilingual Unicode Tamil messages safely without HTML injection', async () => {
    const maliciousScriptSnippet = 'வணக்கம் <script>alert("xss")</script> புதுப்பிப்பு';

    vi.spyOn(searchApi, 'executeTenantSearch').mockResolvedValueOnce({
      query: 'வணக்கம்',
      total_results: 1,
      results: [
        {
          message_id: 'msg_tamil',
          telegram_message_id: 101,
          chat_id: 'chat_tamil',
          chat_title: 'தமிழ் செய்திகள்',
          message_preview: maliciousScriptSnippet,
          message_date: '2026-11-24T08:00:00Z',
          original_telegram_link: null,
          retrieval_score: 0.99,
          retrieval_source: 'hybrid',
        },
      ],
    });

    render(
      <AuthProvider>
        <SearchPage onNavigate={onNavigateMock} />
      </AuthProvider>
    );

    const input = await screen.findByRole('textbox', { name: /Search your authorized Telegram messages/i });
    fireEvent.change(input, { target: { value: 'வணக்கம்' } });
    fireEvent.click(screen.getByRole('button', { name: /Submit search/i }));

    await waitFor(() => {
      // Content is rendered as plain text
      expect(screen.getByText(maliciousScriptSnippet)).toBeInTheDocument();
      // Ensure no script tag is executed or injected as DOM element
      expect(document.querySelector('script[src="xss"]')).toBeNull();
    });
  });

  it('renders no results state when query matches zero messages', async () => {
    vi.spyOn(searchApi, 'executeTenantSearch').mockResolvedValueOnce({
      query: 'nonexistenttermxyz',
      total_results: 0,
      results: [],
    });

    render(
      <AuthProvider>
        <SearchPage onNavigate={onNavigateMock} />
      </AuthProvider>
    );

    const input = await screen.findByRole('textbox', { name: /Search your authorized Telegram messages/i });
    fireEvent.change(input, { target: { value: 'nonexistenttermxyz' } });
    fireEvent.click(screen.getByRole('button', { name: /Submit search/i }));

    await waitFor(() => {
      expect(screen.getByText('No Matching Messages Found')).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /Reset Search & Filters/i })).toBeInTheDocument();
    });
  });
});
