import { describe, it, expect } from 'vitest';
import { isSafeTelegramLink } from '../safeTelegramLink';

describe('safeTelegramLink utility', () => {
  it('accepts valid public Telegram channel message links over HTTPS', () => {
    expect(isSafeTelegramLink('https://t.me/durov/123')).toBe(true);
    expect(isSafeTelegramLink('https://t.me/python_news/456')).toBe(true);
    expect(isSafeTelegramLink('https://telegram.me/tech_updates/789')).toBe(true);
  });

  it('accepts valid private Telegram channel message links over HTTPS', () => {
    expect(isSafeTelegramLink('https://t.me/c/1234567890/100')).toBe(true);
    expect(isSafeTelegramLink('https://telegram.me/c/987654321/55')).toBe(true);
  });

  it('rejects plain HTTP protocol', () => {
    expect(isSafeTelegramLink('http://t.me/durov/123')).toBe(false);
    expect(isSafeTelegramLink('http://t.me/c/1234567890/100')).toBe(false);
  });

  it('rejects lookalike hostnames and unauthorized subdomains', () => {
    expect(isSafeTelegramLink('https://t.me.attacker.com/durov/123')).toBe(false);
    expect(isSafeTelegramLink('https://attacker-t.me/durov/123')).toBe(false);
    expect(isSafeTelegramLink('https://not-telegram.me/durov/123')).toBe(false);
    expect(isSafeTelegramLink('https://fake-t.me/c/123/456')).toBe(false);
  });

  it('rejects embedded user credentials in URL', () => {
    expect(isSafeTelegramLink('https://user:password@t.me/durov/123')).toBe(false);
    expect(isSafeTelegramLink('https://admin@t.me/durov/123')).toBe(false);
  });

  it('rejects unexpected ports', () => {
    expect(isSafeTelegramLink('https://t.me:8080/durov/123')).toBe(false);
    expect(isSafeTelegramLink('https://t.me:8443/durov/123')).toBe(false);
  });

  it('rejects dangerous and non-web schemes', () => {
    expect(isSafeTelegramLink('javascript:alert(1)')).toBe(false);
    expect(isSafeTelegramLink('data:text/html,<script>alert(1)</script>')).toBe(false);
    expect(isSafeTelegramLink('file:///etc/passwd')).toBe(false);
  });

  it('rejects invalid or incomplete Telegram paths', () => {
    expect(isSafeTelegramLink('https://t.me')).toBe(false);
    expect(isSafeTelegramLink('https://t.me/')).toBe(false);
    expect(isSafeTelegramLink('https://t.me/durov')).toBe(false);
    expect(isSafeTelegramLink('https://t.me/c/123')).toBe(false);
    expect(isSafeTelegramLink('https://t.me/c/abc/def')).toBe(false);
  });

  it('handles null, undefined, and empty string safely', () => {
    expect(isSafeTelegramLink(null)).toBe(false);
    expect(isSafeTelegramLink(undefined)).toBe(false);
    expect(isSafeTelegramLink('')).toBe(false);
    expect(isSafeTelegramLink('   ')).toBe(false);
  });
});
