/**
 * Authentication type definitions matching SeaSearch backend contracts.
 */

export interface AuthenticatedUser {
  user_id: string;
  telegram_user_id: number;
  phone_number_masked: string;
  username: string | null;
  first_name: string | null;
}

export interface PhoneCodeChallenge {
  challenge_id: string;
  phone_number_masked: string;
  delivery_type: string;
  expires_in_seconds: number;
  state: string;
}

export interface AuthenticationStateResponse {
  challenge_id: string;
  state: string;
  message: string;
  phone_number_masked?: string | null;
  delivery_type?: string | null;
  remaining_attempts?: number | null;
  authenticated_user?: AuthenticatedUser | null;
}

export interface WebSessionResponse {
  session_id: string;
  user: AuthenticatedUser;
  created_at: string;
  expires_at: string;
  csrf_token?: string | null;
  authenticated: boolean;
}

export interface SessionStatusResponse {
  authenticated: boolean;
  session_id: string | null;
  user: AuthenticatedUser | null;
  csrf_token: string | null;
  expires_at: string | null;
}

export interface UserProfileResponse {
  user_id: string;
  telegram_user_id: number;
  username: string | null;
  display_name: string | null;
  tenant_id: string;
  is_authenticated: boolean;
  total_indexed_chats: number;
  total_indexed_messages: number;
  user?: {
    id: string;
    telegram_user_id: number;
    username: string | null;
    display_name: string | null;
  } | null;
  tenant?: {
    id: string;
  } | null;
}

export interface LogoutResponse {
  status: string;
  message: string;
}

export type AuthStep =
  | 'INITIALIZING'
  | 'UNAUTHENTICATED'
  | 'AWAITING_OTP'
  | 'AWAITING_2FA'
  | 'AUTHENTICATED';
