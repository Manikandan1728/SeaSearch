/**
 * Public client environment configuration.
 * Never expose secret keys or backend credentials here.
 */
export const env = {
  /**
   * API Base URL. When empty, requests are relative (e.g. `/api/v1/search`),
   * which resolves through the Vite development proxy to `http://127.0.0.1:8000`.
   */
  apiBaseUrl: (import.meta.env.VITE_API_BASE_URL as string | undefined) || '',
} as const;
