"""
SeaSearch — Centralised logging configuration.

Call configure_logging() once at application startup.
Subsequent calls are safe (duplicate handlers are detected and skipped).
"""

from __future__ import annotations

import logging
import sys
from typing import Literal

_CONFIGURED = False
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO",
) -> None:
    """
    Configure the root logger with a consistent format.

    Safe to call multiple times — subsequent calls are no-ops if the root
    logger already has handlers attached by this module.

    Args:
        level: The root logging level string.
    """
    global _CONFIGURED  # noqa: PLW0603

    root = logging.getLogger()

    # Avoid duplicate handlers on repeated calls (e.g., during test collection).
    if _CONFIGURED and root.handlers:
        return

    numeric_level = logging.getLevelName(level.upper())
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    root.setLevel(numeric_level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(numeric_level)
    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)
    handler.setFormatter(formatter)

    # Clear any handlers added by third-party libraries before ours.
    root.handlers.clear()
    root.addHandler(handler)

    _CONFIGURED = True

    # Silence noisy third-party loggers at a reasonable level.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("telethon").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger.

    Convention: pass __name__ from the calling module.

    Example:
        log = get_logger(__name__)
        log.info("Starting component...")
    """
    return logging.getLogger(name)
