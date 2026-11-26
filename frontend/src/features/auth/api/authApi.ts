/**
 * Frontend Auth API service.
 * Interacts with backend /api/auth/* and /api/me endpoints.
 */

import { apiClient } from '../../../lib/api/client';
import {
  AuthenticationStateResponse,
  LogoutResponse,
  PhoneCodeChallenge,
  SessionStatusResponse,
  UserProfileResponse,
  WebSessionResponse,
} from '../types/auth';

export async function requestPhoneCode(phoneNumber: string): Promise<PhoneCodeChallenge> {
  return apiClient<PhoneCodeChallenge>('/api/auth/phone', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ phone_number: phoneNumber }),
  });
}

export async function verifyPhoneCode(
  challengeId: string,
  code: string
): Promise<AuthenticationStateResponse | WebSessionResponse> {
  return apiClient<AuthenticationStateResponse | WebSessionResponse>('/api/auth/verify-code', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      challenge_id: challengeId,
      code,
    }),
  });
}

export async function verifyTwoFactor(
  challengeId: string,
  password: string
): Promise<WebSessionResponse> {
  return apiClient<WebSessionResponse>('/api/auth/verify-2fa', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      challenge_id: challengeId,
      password,
    }),
  });
}

export async function fetchSessionStatus(): Promise<SessionStatusResponse> {
  return apiClient<SessionStatusResponse>('/api/auth/session', {
    method: 'GET',
  });
}

export async function fetchUserProfile(): Promise<UserProfileResponse> {
  return apiClient<UserProfileResponse>('/api/me', {
    method: 'GET',
  });
}

export async function logout(): Promise<LogoutResponse> {
  return apiClient<LogoutResponse>('/api/auth/logout', {
    method: 'POST',
  });
}
