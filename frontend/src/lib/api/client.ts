/**
 * Reusable typed Fetch API client.
 */

import { env } from '../config/env';

export class ApiClientError extends Error {
  public readonly status: number;
  public readonly statusText: string;
  public readonly details: unknown;

  constructor(message: string, status: number, statusText: string, details?: unknown) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
    this.statusText = statusText;
    this.details = details;
  }
}

export interface RequestOptions extends RequestInit {
  params?: Record<string, string | number | boolean | null | undefined>;
  timeoutMs?: number;
}

export async function apiClient<T>(endpoint: string, options: RequestOptions = {}): Promise<T> {
  const { params, timeoutMs = 15000, signal: externalSignal, ...customConfig } = options;

  // Build URL with query parameters
  const baseUrl = env.apiBaseUrl.replace(/\/+$/, '');
  const cleanEndpoint = endpoint.startsWith('/') ? endpoint : `/${endpoint}`;
  const url = new URL(`${baseUrl}${cleanEndpoint}`, window.location.origin);

  if (params) {
    Object.entries(params).forEach(([key, value]) => {
      if (value !== undefined && value !== null) {
        url.searchParams.append(key, String(value));
      }
    });
  }

  // Setup abort controller with timeout
  const timeoutController = new AbortController();
  const timeoutId = setTimeout(() => {
    timeoutController.abort(new Error(`Request timeout after ${timeoutMs}ms`));
  }, timeoutMs);

  // Link external signal if provided
  if (externalSignal) {
    if (externalSignal.aborted) {
      clearTimeout(timeoutId);
      throw externalSignal.reason || new Error('Request was aborted');
    }
    externalSignal.addEventListener('abort', () => {
      timeoutController.abort(externalSignal.reason);
    });
  }

  const headers = new Headers(customConfig.headers);
  if (!headers.has('Accept')) {
    headers.set('Accept', 'application/json');
  }

  // Ensure JSON requests send Content-Type: application/json
  if (customConfig.body && !headers.has('Content-Type')) {
    if (typeof customConfig.body === 'string') {
      headers.set('Content-Type', 'application/json');
    }
  }

  // Auto-attach CSRF token if cookie is present for state-changing methods
  if (typeof document !== 'undefined' && customConfig.method && ['POST', 'PUT', 'DELETE', 'PATCH'].includes(customConfig.method.toUpperCase())) {
    if (!headers.has('X-CSRF-Token')) {
      const match = document.cookie.match(/(?:^|;\s*)seasearch_csrf=([^;]+)/);
      if (match && match[1]) {
        headers.set('X-CSRF-Token', decodeURIComponent(match[1]));
      }
    }
  }

  try {
    const response = await fetch(url.toString(), {
      credentials: 'include',
      ...customConfig,
      headers,
      signal: timeoutController.signal,
    });

    clearTimeout(timeoutId);

    if (!response.ok) {
      let errorDetails: unknown = null;
      let errorMessage = `HTTP error ${response.status}: ${response.statusText}`;

      try {
        const contentType = response.headers.get('content-type');
        if (contentType && contentType.includes('application/json')) {
          errorDetails = await response.json();
          if (errorDetails && typeof errorDetails === 'object' && 'detail' in errorDetails) {
            const detail = (errorDetails as { detail: unknown }).detail;
            if (typeof detail === 'string') {
              errorMessage = detail;
            } else if (Array.isArray(detail)) {
              errorMessage = detail.map((d: { msg?: string }) => d.msg || JSON.stringify(d)).join('; ');
            }
          }
        } else {
          const text = await response.text();
          if (text) errorMessage = text;
        }
      } catch {
        // Fall back to default status message
      }

      throw new ApiClientError(errorMessage, response.status, response.statusText, errorDetails);
    }

    if (response.status === 204) {
      return {} as T;
    }

    return (await response.json()) as T;
  } catch (error) {
    clearTimeout(timeoutId);

    if (error instanceof ApiClientError) {
      throw error;
    }

    if (error instanceof Error) {
      if (error.name === 'AbortError' || timeoutController.signal.aborted) {
        const isTimeout = timeoutController.signal.reason?.message?.includes('timeout');
        throw new ApiClientError(
          isTimeout ? `Request timed out after ${timeoutMs}ms` : 'Request was canceled',
          499,
          'Client Closed Request',
          error
        );
      }
      throw new ApiClientError(error.message, 0, 'Network Error', error);
    }

    throw new ApiClientError('An unknown error occurred', 0, 'Unknown Error', error);
  }
}
