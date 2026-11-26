"""
scripts/check_telegram.py — SeaSearch Telethon connectivity diagnostic.

Modes:
  Offline (default):
    - Verifies Telethon importability.
    - Verifies configuration structure.
    - Does NOT contact Telegram.
    - Does NOT request a login code.
    - Does NOT create a session file.

  Online (explicit opt-in via --online flag):
    - Connects to Telegram servers.
    - Requests interactive authentication if no session exists.
    - Verifies successful authorization (is_user_authorized()).
    - Does NOT retrieve message history.
    - Does NOT join channels.

SECURITY NOTES:
  - Telegram credentials are loaded from .env only — never hardcoded.
  - Phone numbers, verification codes, and 2FA passwords are NEVER logged.
  - API hashes are NEVER printed or exposed.
  - Session files are stored outside Git tracking.
  - Online mode requires explicit --online flag to prevent accidental API calls.

Telegram API credential setup:
  1. Open https://my.telegram.org in a browser.
  2. Sign in with your phone number.
  3. Click "API development tools".
  4. Create a new application (name and platform are for your records).
  5. Copy the API ID (integer) and API hash (hex string).
  6. Add them to .env:
       TELEGRAM_API_ID=<your_api_id>
       TELEGRAM_API_HASH=<your_api_hash>
  7. Run this script with --online when ready.

Usage:
    python scripts/check_telegram.py           # Offline mode (default)
    python scripts/check_telegram.py --online  # Online authentication test
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so backend.app imports work
# when this script is run directly.
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _ok(msg: str) -> None:
    print(f"  [OK]   {msg}")


def _warn(msg: str) -> None:
    print(f"  [WARN] {msg}")


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def _info(msg: str) -> None:
    print(f"  [INFO] {msg}")


# ---------------------------------------------------------------------------
# Offline checks (no network)
# ---------------------------------------------------------------------------

def check_offline() -> bool:
    """
    Verify Telethon import and configuration without touching the network.
    Returns True if all offline checks pass.
    """
    print("\n--- Offline checks ---")

    # 1. Import Telethon
    try:
        import telethon  # noqa: F401
        from telethon import TelegramClient  # noqa: F401
        from telethon.errors import FloodWaitError  # noqa: F401
        _ok(f"Telethon imported successfully (version {telethon.__version__}).")
    except ImportError as exc:
        _fail(f"Telethon import failed: {exc}")
        _info("Install with: pip install telethon")
        return False

    # 2. Load settings
    try:
        from backend.app.core.config import get_settings
        settings = get_settings()
        _ok("Settings loaded from configuration.")
    except Exception as exc:  # noqa: BLE001
        _fail(f"Settings loading failed: {exc}")
        return False

    # 3. Check credential presence (without printing values)
    if settings.telegram_api_id is None:
        _warn(
            "TELEGRAM_API_ID is not configured. "
            "Add it to .env to enable online mode. "
            "See https://my.telegram.org for setup instructions."
        )
    else:
        _ok("TELEGRAM_API_ID is configured (value not shown).")

    if settings.telegram_api_hash is None:
        _warn(
            "TELEGRAM_API_HASH is not configured. "
            "Add it to .env to enable online mode."
        )
    else:
        _ok("TELEGRAM_API_HASH is configured (value not shown).")

    # 4. Validate session path
    session_path = Path(settings.telegram_session_path)
    session_dir = session_path.parent
    _info(f"Session directory: {session_dir}")
    if session_dir.exists():
        _ok("Session directory exists.")
    else:
        _warn(f"Session directory does not exist yet: {session_dir}")
        _info("It will be created when online authentication is first run.")

    # 5. Verify no session file was created by this check
    session_file = Path(str(settings.telegram_session_path) + ".session")
    if session_file.exists():
        _ok(f"Existing session file found: {session_file.name}")
    else:
        _ok("No session file exists yet (expected in offline mode).")

    return True


# ---------------------------------------------------------------------------
# Online authentication check (explicit opt-in)
# ---------------------------------------------------------------------------

async def _run_online_check(settings: object) -> bool:
    """
    Connect to Telegram and verify authorization.
    Does not retrieve any messages.
    """
    from telethon import TelegramClient
    from telethon.errors import ApiIdInvalidError, FloodWaitError

    api_id: int = settings.telegram_api_id  # type: ignore[attr-defined]
    api_hash: str = settings.telegram_api_hash.get_secret_value()  # type: ignore[attr-defined]
    session_path: str = settings.telegram_session_path  # type: ignore[attr-defined]

    # Ensure session directory exists before Telethon tries to create the file.
    session_dir = Path(session_path).parent
    session_dir.mkdir(parents=True, exist_ok=True)

    client = TelegramClient(session_path, api_id, api_hash)

    try:
        _info("Connecting to Telegram...")
        await client.connect()
        _ok("TCP connection to Telegram established.")

        authorized = await client.is_user_authorized()
        if authorized:
            me = await client.get_me()
            # Only log the user ID and username — NOT the phone number.
            user_id = me.id if me else "unknown"
            username = me.username if me and me.username else "(no username)"
            _ok(f"Authenticated as user ID {user_id} (@{username}).")
            return True
        else:
            _warn("Not authenticated. Starting interactive login...")
            _info("You will be prompted for your phone number and verification code.")
            _info("These are entered interactively and are NEVER logged.")
            await client.start()
            authorized_after = await client.is_user_authorized()
            if authorized_after:
                _ok("Authentication successful.")
                return True
            else:
                _fail("Authentication failed after interactive login.")
                return False

    except FloodWaitError as exc:
        _fail(
            f"Telegram FloodWait: must wait {exc.seconds} seconds before retrying. "
            "Do not loop-retry automatically."
        )
        return False
    except ApiIdInvalidError:
        _fail(
            "Telegram rejected the API credentials (ApiIdInvalidError). "
            "Verify TELEGRAM_API_ID and TELEGRAM_API_HASH in .env."
        )
        return False
    except ConnectionError as exc:
        _fail(f"Network connection failed: {exc}")
        return False
    except Exception as exc:  # noqa: BLE001
        _fail(f"Unexpected error during Telegram connection: {type(exc).__name__}: {exc}")
        return False
    finally:
        try:
            await client.disconnect()
            _ok("Client disconnected cleanly.")
        except Exception:  # noqa: BLE001
            pass


def check_online() -> bool:
    """Entry point for online mode."""
    print("\n--- Online checks ---")

    try:
        from backend.app.core.config import get_settings
        settings = get_settings()
    except Exception as exc:  # noqa: BLE001
        _fail(f"Settings loading failed: {exc}")
        return False

    if not settings.has_telegram_credentials:
        _fail(
            "TELEGRAM_API_ID and TELEGRAM_API_HASH must both be set in .env "
            "before running online mode."
        )
        return False

    return asyncio.run(_run_online_check(settings))


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="SeaSearch — Telethon connectivity diagnostic.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--online",
        action="store_true",
        default=False,
        help=(
            "Enable online mode: connect to Telegram and verify authentication. "
            "Requires TELEGRAM_API_ID and TELEGRAM_API_HASH in .env. "
            "May prompt for a verification code interactively."
        ),
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  SeaSearch — Telethon Diagnostic")
    mode = "ONLINE" if args.online else "OFFLINE"
    print(f"  Mode: {mode}")
    print("=" * 60)

    offline_ok = check_offline()

    if args.online:
        if not offline_ok:
            _fail("Offline checks failed. Fix issues before attempting online mode.")
            sys.exit(1)
        online_ok = check_online()
        success = offline_ok and online_ok
    else:
        _info(
            "\n  Online authentication test skipped. "
            "Run with --online to test Telegram connectivity."
        )
        success = offline_ok

    print("\n" + "=" * 60)
    result = "PASSED" if success else "FAILED"
    print(f"  Result: {result}")
    print("=" * 60)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
