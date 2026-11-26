"""
backend/app/api/routes/auth.py — FastAPI Multi-User Authentication Route Handlers.

Implements the offline Telegram web authentication endpoints:
- POST /api/auth/phone       -> Initiate Telegram code challenge
- POST /api/auth/verify-code  -> Verify code (returns 2FA challenge or establishes session)
- POST /api/auth/verify-2fa   -> Verify 2FA password (establishes session)
- GET  /api/auth/session      -> Check current session status
- POST /api/auth/logout       -> Terminate session, revoke credentials, and clear cookies
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from backend.app.auth.crypto import CryptoError, IEncryptedSessionStorage
from backend.app.auth.dependencies import (
    CHALLENGE_COOKIE_NAME,
    AuthRateLimiter,
    extract_challenge_proof,
    extract_session_token,
    generate_challenge_proof,
    get_auth_provider,
    get_current_session,
    get_current_session_optional,
    get_encrypted_storage,
    get_phone_rate_limiter,
    get_session_store,
    validate_csrf,
    validate_origin,
    verify_challenge_ownership,
)
from backend.app.auth.provider import (
    ChallengeExpiredError,
    FloodWaitError,
    ITelegramAuthProvider,
    InvalidChallengeStateError,
    InvalidCodeError,
    InvalidPasswordError,
    RateLimitExceededError,
)
from backend.app.auth.schemas import (
    AuthState,
    AuthenticatedUser,
    AuthenticationStateResponse,
    LogoutResponse,
    PhoneCodeChallenge,
    PhoneCodeVerificationRequest,
    PhoneNumberRequest,
    SessionStatusResponse,
    TwoFactorVerificationRequest,
    WebSessionResponse,
    mask_phone_number,
)
from backend.app.auth.session import IWebSessionStore, WebSession
from backend.app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/auth", tags=["auth"])

SESSION_COOKIE_NAME = "seasearch_session"
CSRF_COOKIE_NAME = "seasearch_csrf"
DEFAULT_SESSION_MAX_AGE = 86400  # 24 hours


def _attach_session_cookies(
    response: Response,
    raw_token: str,
    csrf_token: str,
    settings: Settings,
    max_age: int = DEFAULT_SESSION_MAX_AGE,
) -> None:
    """Set secure, partitioned session and CSRF cookies on the response."""
    is_secure = settings.app_env == "production"

    # HttpOnly session token cookie
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        max_age=max_age,
        httponly=True,
        secure=is_secure,
        samesite="lax",
        path="/",
    )

    # Readable CSRF cookie for client-side JavaScript
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_token,
        max_age=max_age,
        httponly=False,
        secure=is_secure,
        samesite="lax",
        path="/",
    )


def _clear_session_cookies(response: Response, settings: Settings) -> None:
    """Remove session and CSRF cookies from client."""
    is_secure = settings.app_env == "production"
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=is_secure,
        samesite="lax",
    )
    response.delete_cookie(
        key=CSRF_COOKIE_NAME,
        path="/",
        httponly=False,
        secure=is_secure,
        samesite="lax",
    )


def _attach_challenge_cookie(
    response: Response,
    raw_proof: str,
    settings: Settings,
    max_age: int = 300,
) -> None:
    """Set secure, HttpOnly, SameSite=Strict browser challenge proof cookie."""
    is_secure = settings.app_env == "production"
    response.set_cookie(
        key=CHALLENGE_COOKIE_NAME,
        value=raw_proof,
        max_age=max_age,
        httponly=True,
        secure=is_secure,
        samesite="strict",
        path="/",
    )


def _clear_challenge_cookie(response: Response, settings: Settings) -> None:
    """Remove browser challenge proof cookie."""
    is_secure = settings.app_env == "production"
    response.delete_cookie(
        key=CHALLENGE_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=is_secure,
        samesite="strict",
    )


@router.post(
    "/phone",
    response_model=PhoneCodeChallenge,
    summary="Initiate Telegram phone authentication challenge",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(validate_origin)],
)
def request_phone_code(
    payload: PhoneNumberRequest,
    request: Request,
    response: Response,
    provider: Annotated[ITelegramAuthProvider, Depends(get_auth_provider)],
    rate_limiter: Annotated[AuthRateLimiter, Depends(get_phone_rate_limiter)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> PhoneCodeChallenge:
    """
    Submit mobile phone number in E.164 format to trigger a Telegram authentication code.
    Enforces per-client/phone rate limits.
    Issues HttpOnly SameSite=Strict challenge binding cookie.
    """
    client_ip = request.client.host if request.client else "unknown"
    rate_limit_key = f"{client_ip}:{payload.phone_number}"
    rate_limiter.check_rate_limit(rate_limit_key)

    try:
        raw_proof, proof_hash = generate_challenge_proof()
        challenge = provider.request_code(payload.phone_number, proof_hash=proof_hash)
        remaining_seconds = int((challenge.expires_at - challenge.created_at).total_seconds())
        max_age = max(1, remaining_seconds)
        _attach_challenge_cookie(response, raw_proof, settings, max_age=max_age)

        return PhoneCodeChallenge(
            challenge_id=challenge.challenge_id,
            phone_number_masked=mask_phone_number(challenge.phone_number),
            delivery_type=challenge.delivery_type,
            expires_in_seconds=max_age,
            state=challenge.state,
        )
    except FloodWaitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Telegram flood wait triggered. Please retry after {exc.seconds} seconds.",
            headers={"Retry-After": str(exc.seconds)},
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error requesting phone code")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to initiate Telegram authentication challenge.",
        ) from exc


@router.post(
    "/verify-code",
    response_model=AuthenticationStateResponse | WebSessionResponse,
    summary="Verify received Telegram OTP code",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(validate_origin)],
)
def verify_phone_code(
    payload: PhoneCodeVerificationRequest,
    request: Request,
    response: Response,
    provider: Annotated[ITelegramAuthProvider, Depends(get_auth_provider)],
    session_store: Annotated[IWebSessionStore, Depends(get_session_store)],
    encrypted_storage: Annotated[IEncryptedSessionStorage, Depends(get_encrypted_storage)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AuthenticationStateResponse | WebSessionResponse:
    """
    Submit verification code digits received from Telegram.
    Enforces browser challenge binding verification.
    If 2FA password is required, returns TWO_FACTOR_REQUIRED state.
    If successfully verified, establishes server-side web session and returns HttpOnly cookies.
    """
    chal = provider.get_challenge(payload.challenge_id)
    verify_challenge_ownership(request, chal)

    try:
        result = provider.verify_code(payload.challenge_id, payload.code)

        if result.two_factor_required:
            masked = mask_phone_number(result.phone_number) if result.phone_number else "+***"
            return AuthenticationStateResponse(
                challenge_id=payload.challenge_id,
                state=AuthState.TWO_FACTOR_REQUIRED,
                message="Two-factor authentication password required.",
                phone_number_masked=masked,
                delivery_type="telegram_app",
                remaining_attempts=result.remaining_attempts or 3,
            )

        if result.state == AuthState.AUTHENTICATED and result.telegram_user_id:
            user = AuthenticatedUser(
                user_id=f"usr_{result.telegram_user_id}",
                telegram_user_id=result.telegram_user_id,
                phone_number_masked=mask_phone_number(result.phone_number) if result.phone_number else "+***0000",
                username=result.telegram_username,
                first_name=result.telegram_first_name,
            )
            # 1. Encrypt MTProto session string securely under user ID
            if result.session_payload:
                encrypted_storage.store_session(
                    user_id=user.user_id,
                    plaintext_session=result.session_payload,
                )

            # 2. Establish server-side web session
            raw_token, session = session_store.create_session(user)

            # 3. Attach HttpOnly session cookie and CSRF cookie
            _attach_session_cookies(response, raw_token, session.csrf_token, settings)

            # 4. Clear browser challenge proof cookie now that auth is complete
            _clear_challenge_cookie(response, settings)

            # 5. Evict completed pending authentication context post-encryption
            provider.clear_pending_context(payload.challenge_id)

            return WebSessionResponse(
                session_id=session.session_id,
                user=user,
                created_at=session.created_at,
                expires_at=session.expires_at,
                csrf_token=session.csrf_token,
                authenticated=True,
            )

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Verification could not complete.",
        )

    except InvalidCodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": "Invalid verification code.",
                "remaining_attempts": exc.remaining_attempts,
            },
        ) from exc
    except ChallengeExpiredError as exc:
        _clear_challenge_cookie(response, settings)
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Verification challenge has expired. Please request a new code.",
        ) from exc
    except RateLimitExceededError as exc:
        _clear_challenge_cookie(response, settings)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many incorrect verification attempts. Challenge locked.",
        ) from exc
    except InvalidChallengeStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except CryptoError as exc:
        logger.error("Session encryption or storage failure during code verification")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to securely store authentication session.",
        ) from exc


@router.post(
    "/verify-2fa",
    response_model=WebSessionResponse,
    summary="Verify Telegram 2FA cloud password",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(validate_origin)],
)
def verify_two_factor(
    payload: TwoFactorVerificationRequest,
    request: Request,
    response: Response,
    provider: Annotated[ITelegramAuthProvider, Depends(get_auth_provider)],
    session_store: Annotated[IWebSessionStore, Depends(get_session_store)],
    encrypted_storage: Annotated[IEncryptedSessionStorage, Depends(get_encrypted_storage)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> WebSessionResponse:
    """
    Verify Telegram 2FA cloud password for accounts with two-step verification enabled.
    Enforces browser challenge binding verification.
    Establishes server-side web session upon success.
    """
    chal = provider.get_challenge(payload.challenge_id)
    verify_challenge_ownership(request, chal)

    try:
        result = provider.verify_two_factor(
            challenge_id=payload.challenge_id,
            password=payload.password.get_secret_value(),
        )

        if result.state == AuthState.AUTHENTICATED and result.telegram_user_id:
            user = AuthenticatedUser(
                user_id=f"usr_{result.telegram_user_id}",
                telegram_user_id=result.telegram_user_id,
                phone_number_masked=mask_phone_number(result.phone_number) if result.phone_number else "+***0000",
                username=result.telegram_username,
                first_name=result.telegram_first_name,
            )
            # 1. Encrypt MTProto session string securely under user ID
            if result.session_payload:
                encrypted_storage.store_session(
                    user_id=user.user_id,
                    plaintext_session=result.session_payload,
                )

            # 2. Establish server-side web session
            raw_token, session = session_store.create_session(user)

            # 3. Attach HttpOnly session cookie and CSRF cookie
            _attach_session_cookies(response, raw_token, session.csrf_token, settings)

            # 4. Clear browser challenge proof cookie now that auth is complete
            _clear_challenge_cookie(response, settings)

            # 5. Evict completed pending authentication context post-encryption
            provider.clear_pending_context(payload.challenge_id)

            return WebSessionResponse(
                session_id=session.session_id,
                user=user,
                created_at=session.created_at,
                expires_at=session.expires_at,
                csrf_token=session.csrf_token,
                authenticated=True,
            )

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Two-factor verification could not complete.",
        )

    except InvalidPasswordError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": "Invalid 2FA password.",
                "remaining_attempts": exc.remaining_attempts,
            },
        ) from exc
    except ChallengeExpiredError as exc:
        _clear_challenge_cookie(response, settings)
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Verification challenge has expired. Please request a new code.",
        ) from exc
    except RateLimitExceededError as exc:
        _clear_challenge_cookie(response, settings)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many incorrect 2FA password attempts. Challenge locked.",
        ) from exc
    except InvalidChallengeStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except CryptoError as exc:
        logger.error("Session encryption or storage failure during code verification")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to securely store authentication session.",
        ) from exc


@router.get(
    "/session",
    response_model=SessionStatusResponse,
    summary="Inspect active web session status",
    status_code=status.HTTP_200_OK,
)
def get_session_status(
    session: Annotated[WebSession | None, Depends(get_current_session_optional)],
) -> SessionStatusResponse:
    """
    Check the current client's authentication state.
    Returns authenticated=False if cookie is missing, expired, or invalid.
    """
    if not session or not session.is_active or not session.user:
        return SessionStatusResponse(
            authenticated=False,
            session_id=None,
            user=None,
            csrf_token=None,
            expires_at=None,
        )

    return SessionStatusResponse(
        authenticated=True,
        session_id=session.session_id,
        user=session.user,
        csrf_token=session.csrf_token,
        expires_at=session.expires_at,
    )


@router.post(
    "/logout",
    response_model=LogoutResponse,
    summary="Terminate active web session",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(validate_csrf), Depends(validate_origin)],
)
def logout(
    request: Request,
    response: Response,
    session_store: Annotated[IWebSessionStore, Depends(get_session_store)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> LogoutResponse:
    """
    Revoke active server-side session, clear cookies, and terminate access.
    Protected by CSRF token verification and Origin validation.
    """
    raw_token = extract_session_token(request)
    session = None
    if raw_token:
        try:
            session = session_store.validate_session(raw_token)
        except Exception:
            pass
        session_store.revoke_session(raw_token)

    if settings.purge_data_on_logout and session and session.user:
        try:
            from backend.app.storage.database import get_connection
            from backend.app.tenants.context import TenantContext
            from backend.app.tenants.repository import SQLiteTenantRepository
            from pathlib import Path
            c = get_connection(settings.sqlite_db_path)
            r = SQLiteTenantRepository(c)
            ctx = TenantContext(
                tenant_id=session.user.tenant_id,
                user_id=session.user.id,
                telegram_user_id=session.user.telegram_user_id,
                is_authenticated=True,
            )
            r.delete_tenant_data(ctx)
            c.close()
            s_file = Path(settings.telegram_session_path) / f"usr_{session.user.telegram_user_id}.enc"
            if s_file.exists():
                s_file.unlink()
        except Exception as exc:
            logger.warning("Purge on logout error: %s", exc)

    _clear_session_cookies(response, settings)
    _clear_challenge_cookie(response, settings)

    return LogoutResponse(
        status="logged_out",
        message="Session successfully terminated.",
    )


@router.post(
    "/delete-data",
    summary="Permanently delete all local tenant data, vectors, and session credentials",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(validate_csrf), Depends(validate_origin)],
)
def delete_user_data(
    request: Request,
    response: Response,
    session: Annotated[WebSession, Depends(get_current_session)],
    session_store: Annotated[IWebSessionStore, Depends(get_session_store)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    """
    Delete My Data endpoint:
    Permanently purges:
    - All local SQLite messages, chats, sync jobs, and indexes for this tenant.
    - Durable deletion tombstones recorded in tenant_deletion_tombstones.
    - Encrypted session file (Telegram credentials).
    - Vector embeddings in ChromaDB.
    - Active web session and browser cookies.
    Never touches remote Telegram cloud messages.
    """
    from backend.app.storage.database import get_connection
    from backend.app.tenants.context import TenantContext
    from backend.app.tenants.repository import SQLiteTenantRepository
    from pathlib import Path

    user = session.user
    conn = get_connection(settings.sqlite_db_path)
    repo = SQLiteTenantRepository(conn)

    try:
        # Determine tenant context
        context = TenantContext(
            tenant_id=user.tenant_id,
            user_id=user.id,
            telegram_user_id=user.telegram_user_id,
            is_authenticated=True,
        )

        # 1. Purge all relational tenant data & create tombstone
        counts = repo.delete_tenant_data(context)

        # 2. Delete local encrypted Telegram session file
        session_file = Path(settings.telegram_session_path) / f"usr_{user.telegram_user_id}.enc"
        if session_file.exists():
            try:
                session_file.unlink()
                counts["session_file_deleted"] = 1
            except Exception as exc:
                logger.warning("Could not delete session file %s: %s", session_file, exc)

        # 3. Purge vector collection if available
        try:
            from backend.app.indexing.dependencies import get_vector_store
            v_store = get_vector_store()
            if hasattr(v_store, "delete_tenant_vectors"):
                v_store.delete_tenant_vectors(context)
                counts["vector_store_purged"] = 1
        except Exception as exc:
            logger.info("Vector store cleanup during delete-data: %s", exc)

        # 4. Terminate web session and clear cookies
        raw_token = extract_session_token(request)
        if raw_token:
            session_store.revoke_session(raw_token)
        _clear_session_cookies(response, settings)
        _clear_challenge_cookie(response, settings)

        return {
            "status": "deleted",
            "message": "All local messages, indices, and session data permanently deleted.",
            "purged_records": counts,
        }
    finally:
        conn.close()
