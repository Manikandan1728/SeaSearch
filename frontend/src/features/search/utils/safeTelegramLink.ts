/**
 * frontend/src/features/search/utils/safeTelegramLink.ts
 *
 * Strict URL parsing and validation for Telegram source deep links.
 * Enforces Part 22 safety boundaries:
 * - Requires HTTPS.
 * - Allowed hostnames: 't.me' and 'telegram.me'.
 * - Rejects embedded credentials (username/password).
 * - Rejects unexpected ports.
 * - Rejects lookalike hostnames (e.g. t.me.evil.com, evil-t.me).
 * - Enforces valid Telegram message path format:
 *   - /c/<digits>/<digits> (private channels)
 *   - /<username>/<digits> (public channels/groups)
 */

export function isSafeTelegramLink(url: string | null | undefined): boolean {
  if (!url || typeof url !== 'string') return false;

  const trimmed = url.trim();
  if (!trimmed) return false;

  try {
    const parsed = new URL(trimmed);

    // 1. Strict HTTPS protocol requirement
    if (parsed.protocol !== 'https:') {
      return false;
    }

    // 2. Reject embedded user credentials
    if (parsed.username || parsed.password) {
      return false;
    }

    // 3. Reject non-default port
    if (parsed.port && parsed.port !== '443') {
      return false;
    }

    // 4. Exact allowed hostname check (strictly t.me or telegram.me, case-insensitive)
    const hostname = parsed.hostname.toLowerCase();
    if (hostname !== 't.me' && hostname !== 'telegram.me') {
      return false;
    }

    // 5. Valid path structure:
    // Public: /<username>/<message_id> (username >= 4 alphanumeric/underscore chars)
    // Private: /c/<channel_id>/<message_id>
    const pathname = parsed.pathname;
    const publicPattern = /^\/[a-zA-Z0-9_]{3,32}\/\d+$/;
    const privatePattern = /^\/c\/\d+\/\d+$/;

    if (!publicPattern.test(pathname) && !privatePattern.test(pathname)) {
      return false;
    }

    return true;
  } catch {
    return false;
  }
}
