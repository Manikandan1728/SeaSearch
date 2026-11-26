
"""
SeaSearch — Centralised application configuration.

Loads settings from environment variables and an optional .env file.
Telegram credentials are optional: the FastAPI application starts without them.
Only Telegram-specific operations (ingestion scripts) require them.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve the project root once at import time.
# config.py lives at: <root>/backend/app/core/config.py
# Project root is three levels up.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables / .env file.

    Sensitive fields (Telegram credentials) use SecretStr so their values
    are never accidentally printed or included in log output.
    """

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # Application identity
    # ------------------------------------------------------------------ #
    app_name: str = Field(default="SeaSearch", description="Human-readable application name.")
    app_env: Literal["development", "staging", "production"] = Field(
        default="development",
        description="Deployment environment.",
    )
    debug: bool = Field(default=False, description="Enable FastAPI debug mode.")

    # ------------------------------------------------------------------ #
    # Server
    # ------------------------------------------------------------------ #
    host: str = Field(default="127.0.0.1", description="Uvicorn bind host.")
    port: int = Field(default=8000, ge=1, le=65535, description="Uvicorn bind port.")

    # ------------------------------------------------------------------ #
    # Data paths (relative to project root by default)
    # ------------------------------------------------------------------ #
    sqlite_db_path: str = Field(
        default="data/app_storage/seasearch_app.db",
        description="Path to the SQLite database file (relative to project root or absolute).",
    )
    chroma_persist_dir: str = Field(
        default="data/app_storage/chroma",
        description="ChromaDB persistence directory (relative to project root or absolute).",
    )
    hf_cache_dir: str = Field(
        default="",
        description=(
            "Hugging Face cache directory override. "
            "If empty, the standard HF_HOME / HUGGINGFACE_HUB_CACHE environment variable is used."
        ),
    )

    # ------------------------------------------------------------------ #
    # Embedding and Vector Database (Phase 3)
    # ------------------------------------------------------------------ #
    embedding_model: str = Field(
        default="BAAI/bge-m3",
        description="Embedding model identifier or local path.",
    )
    embedding_device: Literal["cpu", "cuda"] = Field(
        default="cpu",
        description="Inference device for embedding generation ('cpu' or 'cuda').",
    )
    embedding_batch_size: int = Field(
        default=8,
        ge=1,
        le=128,
        description="Batch size for embedding inference.",
    )
    embedding_max_length: int = Field(
        default=512,
        ge=1,
        le=8192,
        description="Maximum token length for embedding input (BGE-M3 supports up to 8192).",
    )
    embedding_normalize: bool = Field(
        default=True,
        description="Whether to L2-normalize embeddings (required for cosine similarity).",
    )
    real_embedding_enabled: bool = Field(
        default=False,
        description="Fail-closed guard for live BGE-M3 embedding downloads/inference (must be False in offline phases).",
    )
    embedding_provider: Literal["fake", "bge-m3"] = Field(
        default="fake",
        description="Active embedding provider ('fake' for offline testing, 'bge-m3' for production).",
    )
    chroma_collection: str = Field(
        default="seasearch_bge_m3_dense_v1",
        description="ChromaDB collection name for dense semantic vectors.",
    )
    index_batch_size: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Number of SQLite messages to read per indexing chunk.",
    )
    index_checkpoint_interval: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Interval (in indexed messages) for persisting indexer progress.",
    )

    # ------------------------------------------------------------------ #
    # Cross-Encoder Reranking (Phase 5)
    # ------------------------------------------------------------------ #
    rerank_enabled: bool = Field(
        default=False,
        description="Enable cross-encoder reranking stage after hybrid retrieval.",
    )
    rerank_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model identifier or local snapshot path.",
    )
    rerank_pool_size: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Number of first-stage hybrid candidates to rerank.",
    )
    rerank_batch_size: int = Field(
        default=16,
        ge=1,
        le=128,
        description="Batch size for cross-encoder inference.",
    )
    rerank_max_length: int = Field(
        default=512,
        ge=1,
        le=512,
        description="Maximum sequence length for cross-encoder tokenization.",
    )

    # ------------------------------------------------------------------ #
    # Telegram (optional — application starts without these)
    # ------------------------------------------------------------------ #
    telegram_auth_provider: Literal["mock", "telethon"] = Field(
        default="mock",
        description="Active Telegram authentication provider ('mock' or 'telethon').",
    )
    telegram_live_auth_enabled: bool = Field(
        default=False,
        description=(
            "Explicit authorization gate for live Telegram MTProto authentication. "
            "Must be False during all offline development and testing phases."
        ),
    )
    telegram_api_id: int | None = Field(
        default=None,
        description=(
            "Telegram API ID obtained from https://my.telegram.org. "
            "Required only for ingestion and authorized live pilot."
        ),
    )
    telegram_api_hash: SecretStr | None = Field(
        default=None,
        description="Telegram API hash. Treated as a secret; never logged.",
    )
    telegram_session_path: str = Field(
        default="data/telegram_sessions/seasearch",
        description=(
            "Path prefix for the Telethon session file "
            "(Telethon appends .session automatically). "
            "Must be outside Git tracking."
        ),
    )

    # ------------------------------------------------------------------ #
    # Logging
    # ------------------------------------------------------------------ #
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Root logging level.",
    )

    # ------------------------------------------------------------------ #
    # Synchronization & Background Worker (Phase 9C-Fix)
    # ------------------------------------------------------------------ #
    sync_worker_enabled: bool = Field(
        default=False,
        description="Whether to run the background sync worker thread automatically in server lifespan.",
    )
    sync_data_source: str = Field(
        default="fake",
        description="Active Telegram data source ('fake' for offline testing).",
    )
    sync_live_enabled: bool = Field(
        default=False,
        description="Fail-closed guard for live Telegram sync operations (strictly False in offline phases).",
    )
    sync_account_wide_enabled: bool = Field(
        default=True,
        description="Enable automatic account-wide chat discovery and synchronization upon login.",
    )
    sync_max_messages_per_chat: int = Field(
        default=500,
        description="Resource-aware maximum messages to ingest per chat.",
    )
    sync_max_account_messages: int = Field(
        default=5000,
        description="Resource-aware safety ceiling for total account messages.",
    )
    inactivity_retention_days: int = Field(
        default=7,
        description="Number of days of inactivity before an unvisited account and its local data expire.",
    )
    retention_cleanup_interval_seconds: int = Field(
        default=3600,
        description="Interval in seconds between background inactivity retention sweeps.",
    )
    purge_data_on_logout: bool = Field(
        default=False,
        description="Whether explicit user logout triggers an immediate local data purge.",
    )
    min_free_ram_mb: int = Field(
        default=300,
        description="Minimum free RAM in megabytes required to continue background indexing.",
    )
    min_free_disk_mb: int = Field(
        default=500,
        description="Minimum free disk in megabytes required to continue background indexing.",
    )

    # ------------------------------------------------------------------ #
    # Validators
    # ------------------------------------------------------------------ #

    @field_validator("telegram_auth_provider", mode="before")
    @classmethod
    def _validate_auth_provider(cls, v: object) -> str:
        if v is None:
            return "mock"
        val = str(v).strip().lower()
        if val not in ("mock", "telethon"):
            raise ValueError(
                f"Unknown TELEGRAM_AUTH_PROVIDER: '{v}'. Supported providers are: 'mock', 'telethon'."
            )
        return val

    @field_validator("telegram_api_id", mode="before")
    @classmethod
    def _validate_api_id(cls, v: object) -> int | None:
        """
        Reject API IDs that are clearly invalid (non-numeric strings, negatives).
        Returns None when the value is empty or 0 (not configured).
        """
        if v is None or v == "" or v == 0 or v == "0":
            return None
        try:
            parsed = int(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "TELEGRAM_API_ID must be a positive integer. "
                "Obtain it from https://my.telegram.org."
            ) from exc
        if parsed == 0:
            return None
        if parsed < 0:
            raise ValueError("TELEGRAM_API_ID must be a positive integer.")
        return parsed

    @field_validator("telegram_api_hash", mode="before")
    @classmethod
    def _validate_api_hash(cls, v: object) -> SecretStr | None:
        """
        Empty string for TELEGRAM_API_HASH is treated as unconfigured (None).
        """
        if v is None or v == "":
            return None
        if isinstance(v, SecretStr):
            return v if v.get_secret_value() != "" else None
        return SecretStr(str(v))

    @model_validator(mode="after")
    def _resolve_relative_paths(self) -> Settings:
        """
        Convert relative data paths to absolute paths anchored at the project root.
        This ensures consistent resolution regardless of the working directory when
        the application is started.
        """
        def _resolve(raw: str) -> str:
            p = Path(raw)
            if not p.is_absolute():
                return str(_PROJECT_ROOT / p)
            return raw

        self.sqlite_db_path = _resolve(self.sqlite_db_path)
        self.chroma_persist_dir = _resolve(self.chroma_persist_dir)
        self.telegram_session_path = _resolve(self.telegram_session_path)

        if self.hf_cache_dir:
            self.hf_cache_dir = _resolve(self.hf_cache_dir)

        return self

    @model_validator(mode="after")
    def _validate_auth_provider_configuration(self) -> Settings:
        """
        Enforce fail-closed provider selection and live authentication authorization.
        Rules:
          - 'mock' + live_auth=False -> Valid offline default.
          - 'mock' + live_auth=True -> Inconsistent configuration; fails closed.
          - 'telethon' + live_auth=False -> Real provider selected without explicit authorization; fails closed.
          - 'telethon' + live_auth=True -> Requires non-empty positive API ID and non-empty API hash.
        """
        provider = self.telegram_auth_provider
        live_enabled = self.telegram_live_auth_enabled

        if provider == "mock":
            if live_enabled:
                raise ValueError(
                    "Inconsistent configuration: TELEGRAM_LIVE_AUTH_ENABLED cannot be True "
                    "when TELEGRAM_AUTH_PROVIDER is 'mock'."
                )
        elif provider == "telethon":
            if not live_enabled:
                raise ValueError(
                    "TELEGRAM_AUTH_PROVIDER is set to 'telethon' but TELEGRAM_LIVE_AUTH_ENABLED is False. "
                    "Real Telegram authentication requires explicit live authorization."
                )
            if self.telegram_api_id is None:
                raise ValueError(
                    "TELEGRAM_AUTH_PROVIDER is 'telethon' with live authorization enabled, "
                    "but TELEGRAM_API_ID is missing or invalid."
                )
            if self.telegram_api_hash is None or not self.telegram_api_hash.get_secret_value().strip():
                raise ValueError(
                    "TELEGRAM_AUTH_PROVIDER is 'telethon' with live authorization enabled, "
                    "but TELEGRAM_API_HASH is missing or empty."
                )
        return self

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @property
    def has_telegram_credentials(self) -> bool:
        """True when both Telegram API ID and API hash are configured."""
        return self.telegram_api_id is not None and self.telegram_api_hash is not None

    def safe_dict(self) -> dict:
        """
        Return a loggable dictionary.
        Secret values are replaced with a masked placeholder.
        Never call model_dump() directly in log statements.
        """
        return {
            "app_name": self.app_name,
            "app_env": self.app_env,
            "debug": self.debug,
            "host": self.host,
            "port": self.port,
            "sqlite_db_path": self.sqlite_db_path,
            "chroma_persist_dir": self.chroma_persist_dir,
            "log_level": self.log_level,
            "embedding_model": self.embedding_model,
            "embedding_device": self.embedding_device,
            "embedding_batch_size": self.embedding_batch_size,
            "embedding_max_length": self.embedding_max_length,
            "embedding_normalize": self.embedding_normalize,
            "real_embedding_enabled": self.real_embedding_enabled,
            "embedding_provider": self.embedding_provider,
            "chroma_collection": self.chroma_collection,
            "index_batch_size": self.index_batch_size,
            "index_checkpoint_interval": self.index_checkpoint_interval,
            "rerank_enabled": self.rerank_enabled,
            "rerank_model": self.rerank_model,
            "rerank_pool_size": self.rerank_pool_size,
            "rerank_batch_size": self.rerank_batch_size,
            "rerank_max_length": self.rerank_max_length,
            "telegram_configured": self.has_telegram_credentials,
            "telegram_auth_provider": self.telegram_auth_provider,
            "telegram_live_auth_enabled": self.telegram_live_auth_enabled,
            "sync_worker_enabled": self.sync_worker_enabled,
            "sync_data_source": self.sync_data_source,
            "sync_live_enabled": self.sync_live_enabled,
            # Intentionally omitting: telegram_api_id, telegram_api_hash, telegram_session_path
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the cached application settings singleton.

    Usage in FastAPI dependency injection:
        from backend.app.core.config import get_settings
        settings = Depends(get_settings)

    Usage elsewhere:
        from backend.app.core.config import get_settings
        settings = get_settings()
    """
    return Settings()
