/**
 * Formatting utilities for dates, scores, and text.
 */

export function formatDate(isoString: string): string {
  try {
    const date = new Date(isoString);
    if (isNaN(date.getTime())) return isoString;
    return new Intl.DateTimeFormat('en-US', {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      timeZone: 'UTC',
    }).format(date) + ' UTC';
  } catch {
    return isoString;
  }
}

export function formatScore(score: number): string {
  return score.toFixed(4);
}

export function formatMs(ms: number): string {
  if (ms < 1) return '< 1 ms';
  return `${Math.round(ms)} ms`;
}
