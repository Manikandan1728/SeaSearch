"""
SeaSearch — Cross-Encoder Model Loader and Lifecycle Management.

Provides thread-safe, lazy-loading singleton access to CPU-compatible
Cross-Encoder reranking models (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2),
enforcing offline execution from the local cache and controlled memory lifecycle.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)

DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANK_MAX_LENGTH = 512


def resolve_reranker_path(model_name_or_path: str, hf_cache_dir: str = "") -> str:
    """
    Resolve a model identifier or path to an absolute local directory if cached,
    preventing unexpected network attempts in offline environments.
    """
    direct_path = Path(model_name_or_path)
    if direct_path.is_dir():
        return str(direct_path.resolve())

    # Check HF hub cache structure
    cache_roots: list[Path] = []
    if hf_cache_dir:
        cache_roots.append(Path(hf_cache_dir))

    cache_roots.extend([
        Path.home() / ".cache" / "huggingface" / "hub",
        Path("data/models"),
    ])

    hub_folder_name = f"models--{model_name_or_path.replace('/', '--')}"

    for root in cache_roots:
        model_hub_dir = root / hub_folder_name
        snapshots_dir = model_hub_dir / "snapshots"
        if snapshots_dir.is_dir():
            snapshots = sorted(snapshots_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            for snap in snapshots:
                if snap.is_dir() and (snap / "config.json").exists():
                    logger.info("Resolved reranker '%s' to local cached snapshot: %s", model_name_or_path, snap)
                    return str(snap.resolve())

    logger.info("No local snapshot directory found for '%s'; returning identifier as-is", model_name_or_path)
    return model_name_or_path


class CrossEncoderModelManager:
    """
    Thread-safe lazy-loading singleton for Cross-Encoder models.
    Ensures that only one model instance resides in memory.
    """

    _instance: CrossEncoderModelManager | None = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._model: Any = None
        self._loaded_model_path: str | None = None
        self._loaded_device: str | None = None
        self._loaded_max_length: int | None = None
        self._model_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> CrossEncoderModelManager:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Testing utility to clear singleton state."""
        with cls._lock:
            if cls._instance is not None:
                cls._instance.unload()
                cls._instance = None

    def get_model(
        self,
        model_name_or_path: str | None = None,
        device: str = "cpu",
        max_length: int = DEFAULT_RERANK_MAX_LENGTH,
    ) -> Any:
        """
        Load and return the CrossEncoder instance.
        If already loaded with matching configuration, returns the cached instance.
        """
        settings = get_settings()
        target_id = model_name_or_path or getattr(settings, "rerank_model", DEFAULT_RERANK_MODEL)
        resolved_path = resolve_reranker_path(target_id, getattr(settings, "hf_cache_dir", ""))

        with self._model_lock:
            if (
                self._model is not None
                and self._loaded_model_path == resolved_path
                and self._loaded_device == device
                and self._loaded_max_length == max_length
            ):
                return self._model

            # Free previous model if configuration changed
            if self._model is not None:
                self.unload()

            logger.info(
                "Loading CrossEncoder from '%s' on device '%s' (max_length=%d)...",
                resolved_path,
                device,
                max_length,
            )

            # Lazy import to avoid loading heavy ML dependencies when reranking is inactive
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(
                resolved_path,
                max_length=max_length,
                device=device,
            )

            self._model = model
            self._loaded_model_path = resolved_path
            self._loaded_device = device
            self._loaded_max_length = max_length
            logger.info("CrossEncoder successfully initialized.")
            return self._model

    def is_loaded(self) -> bool:
        """True if the model is currently in memory."""
        return self._model is not None

    def clear(self) -> None:
        """Alias for unload() to match testing conventions."""
        self.unload()

    def unload(self) -> None:
        """Unload model from memory."""
        with self._model_lock:
            if self._model is not None:
                logger.info("Unloading CrossEncoder from memory...")
                del self._model
                self._model = None
                self._loaded_model_path = None
                self._loaded_device = None
                self._loaded_max_length = None
