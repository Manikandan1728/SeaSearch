import { describe, it, expect } from 'vitest';
import { isValidTelegramUrl } from './security';

describe('isValidTelegramUrl', () => {
  it('accepts valid official Telegram URLs', () => {
    expect(isValidTelegramUrl('https://t.me/python_dev/17413')).toBe(true);
    expect(isValidTelegramUrl('https://t.me/hackathons_conferences_live/120')).toBe(true);
    expect(isValidTelegramUrl('http://telegram.me/tech_jobs/45')).toBe(true);
    expect(isValidTelegramUrl('https://sub.t.me/channel/1')).toBe(true);
  });

  it('rejects malicious protocols, javascript:, and data: schemes', () => {
    expect(isValidTelegramUrl('javascript:alert(1)')).toBe(false);
    expect(isValidTelegramUrl('data:text/html,<script>alert(1)</script>')).toBe(false);
    expect(isValidTelegramUrl('file:///C:/passwords.txt')).toBe(false);
  });

  it('rejects external phishing and spoofed domains', () => {
    expect(isValidTelegramUrl('https://t.me.evil.com/python_dev/17413')).toBe(false);
    expect(isValidTelegramUrl('https://not-t.me/python_dev/17413')).toBe(false);
    expect(isValidTelegramUrl('https://google.com')).toBe(false);
    expect(isValidTelegramUrl('https://t-me.com/phish')).toBe(false);
  });

  it('rejects null, undefined, empty string, and domain-only URLs', () => {
    expect(isValidTelegramUrl(null)).toBe(false);
    expect(isValidTelegramUrl(undefined)).toBe(false);
    expect(isValidTelegramUrl('')).toBe(false);
    expect(isValidTelegramUrl('   ')).toBe(false);
    expect(isValidTelegramUrl('https://t.me')).toBe(false);
    expect(isValidTelegramUrl('https://t.me/')).toBe(false);
  });
});
