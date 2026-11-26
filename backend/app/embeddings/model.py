"""
SeaSearch — BGE-M3 Model Loader and Management.

Responsible for safely loading the BAAI/bge-m3 dense semantic embedding model
from the local cache, enforcing offline execution, and managing inference memory on CPU.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
from pathlib import Path
from typing import Any

# Ensure local weights are loaded offline without network timeout
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)

# Known BGE-M3 model constants
BGE_M3_DIMENSION = 1024
DEFAULT_MODEL_NAME = "BAAI/bge-m3"


def resolve_model_path(model_name_or_path: str, hf_cache_dir: str = "") -> str:
    """
    Resolve a model identifier or path to an absolute local directory if cached,
    preventing unnecessary network attempts in offline environments.

    Checks:
    1. Direct filesystem path (if directory exists).
    2. Local workspace model directory (e.g. data/models/bge-m3).
    3. Hugging Face hub snapshots in standard cache or override directory.
    """
    direct_path = Path(model_name_or_path)
    if direct_path.is_dir():
        return str(direct_path.resolve())

    # Check local workspace data/models shortcuts
    workspace_candidates = [
        Path("data/models/bge-m3"),
        Path("data/models") / direct_path.name,
    ]
    for cand in workspace_candidates:
        if cand.is_dir() and (cand / "config.json").exists():
            logger.info("Resolved %s to local workspace model directory: %s", model_name_or_path, cand)
            return str(cand.resolve())

    # Check HF hub cache structure
    cache_roots = []
    if hf_cache_dir:
        cache_roots.append(Path(hf_cache_dir))

    # Standard HF home paths
    cache_roots.extend([
        Path.home() / ".cache" / "huggingface" / "hub",
        Path("data/models"),
    ])

    # Convert repo id like "BAAI/bge-m3" to "models--BAAI--bge-m3"
    hub_folder_name = f"models--{model_name_or_path.replace('/', '--')}"

    for root in cache_roots:
        model_hub_dir = root / hub_folder_name
        snapshots_dir = model_hub_dir / "snapshots"
        if snapshots_dir.is_dir():
            snapshots = sorted(snapshots_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            for snap in snapshots:
                if snap.is_dir() and (snap / "config.json").exists():
                    logger.info("Resolved %s to local cached snapshot: %s", model_name_or_path, snap)
                    return str(snap.resolve())

    logger.info("No local snapshot directory found for %s; returning identifier as-is", model_name_or_path)
    return model_name_or_path


class BGEModelManager:
    """
    Thread-safe lazy-loading singleton for the BGE-M3 embedding model.
    Ensures that only one copy of the 2.1GB weights exists in memory at any time.
    """

    _instance: BGEModelManager | None = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._model: Any = None
        self._loaded_model_path: str | None = None
        self._loaded_device: str | None = None
        self._model_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> BGEModelManager:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def get_model(
        self,
        model_name_or_path: str | None = None,
        device: str | None = None,
        use_fp16: bool = False,
    ) -> Any:
        """
        Load and return the BGEM3FlagModel instance.
        If already loaded with matching configuration, returns the cached instance.
        """
        settings = get_settings()
        target_path_or_id = model_name_or_path or settings.embedding_model
        resolved_path = resolve_model_path(target_path_or_id, settings.hf_cache_dir)
        target_device = device or settings.embedding_device

        with self._model_lock:
            if (
                self._model is not None
                and self._loaded_model_path == resolved_path
                and self._loaded_device == target_device
            ):
                return self._model

            # Free previous model if configuration changed
            if self._model is not None:
                self.unload()

            logger.info(
                "Loading BGEM3FlagModel from '%s' on device '%s' (fp16=%s)...",
                resolved_path,
                target_device,
                use_fp16,
            )

            # Lazy import to keep module import times instant when model is not needed
            from FlagEmbedding import BGEM3FlagModel

            model = BGEM3FlagModel(
                resolved_path,
                use_fp16=use_fp16,
                device=target_device,
            )

            self._model = model
            self._loaded_model_path = resolved_path
            self._loaded_device = target_device
            logger.info("BGEM3FlagModel successfully initialized.")
            return self._model

    def unload(self) -> None:
        """Unload model weights and invoke garbage collection."""
        with self._model_lock:
            if self._model is not None:
                logger.info("Unloading BGEM3FlagModel from memory...")
                del self._model
                self._model = None
                self._loaded_model_path = None
                self._loaded_device = None
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
                logger.info("Model unloaded successfully.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
