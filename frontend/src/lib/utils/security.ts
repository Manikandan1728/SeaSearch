/**
 * Security and sanitization utilities.
 */

/**
 * Validates whether a URL is a safe, authentic Telegram message deep link.
 * Permits only official Telegram domains ('t.me', 'telegram.me') over HTTP/HTTPS.
 * Rejects javascript:, data:, file:, and arbitrary third-party domains.
 */
export function isValidTelegramUrl(url: string | null | undefined): boolean {
  if (!url || typeof url !== 'string') return false;

  const trimmed = url.trim();
  if (!trimmed) return false;

  try {
    const parsed = new URL(trimmed);

    // Protocol validation: must be https or http
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
      return false;
    }

    // Hostname validation: exact match or subdomain of official Telegram web hostnames
    const hostname = parsed.hostname.toLowerCase();
    const isAllowedTelegramHost =
      hostname === 't.me' ||
      hostname.endsWith('.t.me') ||
      hostname === 'telegram.me' ||
      hostname.endsWith('.telegram.me');

    if (!isAllowedTelegramHost) {
      return false;
    }

    // Pathname must contain at least a channel and message ID or link target
    return parsed.pathname.length > 1;
  } catch {
    return false;
  }
}
