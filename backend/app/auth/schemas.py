"""
backend/app/auth/schemas.py — Typed Pydantic Schemas for Multi-User Telegram Authentication.

Implements strict validation for phone numbers (E.164), OTP verification requests,
2FA password challenges, authenticated web sessions, and public responses.
Strictly forbids echoing secrets, OTP codes, 2FA passwords, or MTProto session strings.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

# E.164 phone number pattern: + followed by country code and subscriber number (7 to 15 digits total)
E164_REGEX = re.compile(r"^\+[1-9]\d{6,14}$")


def validate_e164_phone(raw_phone: str) -> str:
    """
    Validate and normalize phone number into standard E.164 format.

    Strips common delimiters (spaces, hyphens, dots, parentheses) while preserving leading '+'.
    Raises ValueError on invalid formats.
    """
    if not raw_phone or not raw_phone.strip():
        raise ValueError("Phone number cannot be empty or pure whitespace.")

    cleaned = raw_phone.strip()
    # Normalize: strip internal whitespace, hyphens, parentheses, and dots
    normalized = re.sub(r"[\s\-\(\)\.]", "", cleaned)

    # Ensure leading '+' is present
    if not normalized.startswith("+"):
        normalized = "+" + normalized

    if not E164_REGEX.match(normalized):
        raise ValueError(
            f"Invalid phone number format: '{raw_phone}'. Must be standard E.164 (e.g. +12025550123, 7-15 digits)."
        )

    return normalized


def mask_phone_number(phone_e164: str) -> str:
    """
    Mask an E.164 phone number for safe display in logs and public responses.
    Example: '+12025550123' -> '+1202***0123'
    """
    if not phone_e164 or len(phone_e164) < 7:
        return "+***"
    country_prefix = phone_e164[:5]
    suffix = phone_e164[-4:]
    return f"{country_prefix}***{suffix}"


class AuthState(StrEnum):
    """Lifecycle states of a Telegram authentication attempt."""

    INITIAL = "INITIAL"
    CODE_REQUESTED = "CODE_REQUESTED"
    CODE_VERIFIED = "CODE_VERIFIED"
    TWO_FACTOR_REQUIRED = "TWO_FACTOR_REQUIRED"
    AUTHENTICATED = "AUTHENTICATED"
    EXPIRED = "EXPIRED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class PhoneNumberRequest(BaseModel):
    """Initial request submitting a phone number to start Telegram authentication."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    phone_number: str = Field(
        ...,
        description="User's mobile phone number in E.164 format (e.g. +12025550123).",
    )

    @field_validator("phone_number")
    @classmethod
    def validate_phone(cls, v: str) -> str:
        return validate_e164_phone(v)


class PhoneCodeChallenge(BaseModel):
    """Public challenge details returned after requesting a Telegram verification code."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    challenge_id: str = Field(..., description="Unique opaque challenge identifier.")
    phone_number_masked: str = Field(..., description="Masked phone number for display.")
    delivery_type: str = Field(
        ...,
        description="Channel through which Telegram delivered code (e.g. 'telegram_app', 'sms').",
    )
    expires_in_seconds: int = Field(
        default=300,
        ge=1,
        description="Seconds remaining until challenge code expires.",
    )
    state: AuthState = Field(
        default=AuthState.CODE_REQUESTED,
        description="Current authentication lifecycle state.",
    )


class PhoneCodeVerificationRequest(BaseModel):
    """User submission of the verification code received via Telegram or SMS."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    challenge_id: str = Field(..., description="Active challenge identifier.")
    code: str = Field(..., min_length=4, max_length=10, description="Verification code digits.")

    @field_validator("code")
    @classmethod
    def clean_code(cls, v: str) -> str:
        cleaned = re.sub(r"\s+", "", v.strip())
        if not cleaned.isalnum():
            raise ValueError("Verification code must contain only alphanumeric characters.")
        return cleaned


class TwoFactorVerificationRequest(BaseModel):
    """User submission of Telegram 2FA cloud password if enabled."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    challenge_id: str = Field(..., description="Active challenge identifier.")
    password: SecretStr = Field(..., min_length=1, description="Telegram 2FA cloud password.")


class AuthenticatedUser(BaseModel):
    """Sanitized identity record of an authenticated Telegram account."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    user_id: str = Field(..., description="Internal SeaSearch user UUID.")
    telegram_user_id: int = Field(..., description="Official Telegram numerical user ID.")
    phone_number_masked: str = Field(..., description="Masked phone number.")
    username: str | None = Field(default=None, description="Telegram handle (without @).")
    first_name: str | None = Field(default=None, description="Telegram first name.")


class AuthenticationStateResponse(BaseModel):
    """Current state response for an ongoing authentication workflow."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    challenge_id: str = Field(..., description="Challenge identifier.")
    state: AuthState = Field(..., description="Current authentication state.")
    message: str = Field(..., description="Human-readable status or error description.")
    phone_number_masked: str | None = Field(default=None, description="Masked phone number.")
    delivery_type: str | None = Field(default=None, description="Code delivery medium.")
    remaining_attempts: int | None = Field(default=None, ge=0, description="Remaining verification attempts.")
    authenticated_user: AuthenticatedUser | None = Field(
        default=None, description="User identity if authenticated."
    )


class WebSessionResponse(BaseModel):
    """Response returned upon establishing a valid SeaSearch web session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str = Field(..., description="Session identifier token.")
    user: AuthenticatedUser = Field(..., description="Authenticated user identity.")
    created_at: datetime = Field(..., description="Session creation timestamp in UTC.")
    expires_at: datetime = Field(..., description="Session expiration timestamp in UTC.")
    csrf_token: str | None = Field(default=None, description="CSRF token for state-changing requests.")
    authenticated: bool = Field(default=True, description="Whether the session is currently authenticated.")


class SessionStatusResponse(BaseModel):
    """Response returned when querying current session status."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    authenticated: bool = Field(..., description="Whether a valid session is active.")
    session_id: str | None = Field(default=None, description="Active session ID if authenticated.")
    user: AuthenticatedUser | None = Field(default=None, description="Current authenticated user.")
    csrf_token: str | None = Field(default=None, description="CSRF token for state-changing requests.")
    expires_at: datetime | None = Field(default=None, description="Expiration timestamp.")


class LogoutResponse(BaseModel):
    """Response returned upon terminating a web session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: str = Field(default="logged_out", description="Status code string.")
    message: str = Field(default="Session successfully terminated.", description="Confirmation message.")
