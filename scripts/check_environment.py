"""
scripts/check_environment.py — SeaSearch preflight environment checker.

Verifies:
  - Python version and interpreter path.
  - Virtual environment status.
  - Critical package imports and versions.
  - Project root detection.
  - Data directory locations.
  - Hugging Face cache directory.

Usage:
    python scripts/check_environment.py

Does NOT connect to any external service.
Does NOT load AI models.
"""

from __future__ import annotations

import importlib
import os
import platform
import sys
from pathlib import Path


def _ok(msg: str) -> None:
    print(f"  [OK]   {msg}")


def _warn(msg: str) -> None:
    print(f"  [WARN] {msg}")


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def check_python() -> bool:
    version = sys.version_info
    path = sys.executable
    is_venv = sys.prefix != sys.base_prefix

    print(f"\n  Python interpreter : {path}")
    print(f"  Python version     : {version.major}.{version.minor}.{version.micro}")
    print(f"  Virtual environment: {'yes' if is_venv else 'NO — using global Python'}")
    print(f"  Platform           : {platform.platform()}")

    if version < (3, 11):
        _fail(f"Python 3.11+ required. Got {version.major}.{version.minor}.{version.micro}")
        return False
    if version >= (3, 14):
        _warn(f"Python {version.major}.{version.minor} is newer than the tested range (3.11–3.13).")
    _ok(f"Python {version.major}.{version.minor}.{version.micro}")
    if not is_venv:
        _warn("Not running inside a virtual environment. Consider using .venv.")
    return True


def check_packages() -> bool:
    packages = [
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
        ("pydantic", "pydantic"),
        ("pydantic_settings", "pydantic-settings"),
        ("telethon", "telethon"),
        ("chromadb", "chromadb"),
        ("pytest", "pytest"),
        ("httpx", "httpx"),
        ("ruff", "ruff"),
    ]

    all_ok = True
    print()
    for module_name, pkg_name in packages:
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, "__version__", "unknown")
            _ok(f"{pkg_name} == {version}")
        except ImportError:
            _fail(f"{pkg_name} — NOT INSTALLED (run: pip install {pkg_name})")
            all_ok = False

    # Optional AI packages (expected only after explicit AI install step)
    ai_packages = [
        ("FlagEmbedding", "FlagEmbedding"),
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("sentence_transformers", "sentence-transformers"),
    ]
    print()
    print("  Optional AI packages (not required for Phase 1):")
    for module_name, pkg_name in ai_packages:
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, "__version__", "unknown")
            _ok(f"{pkg_name} == {version}")
        except ImportError:
            _warn(f"{pkg_name} — not installed (required from Phase 3 onwards)")

    return all_ok


def check_paths() -> None:
    # Detect project root: scripts/ is one level under root.
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    data_dirs = [
        project_root / "data" / "sqlite",
        project_root / "data" / "chroma",
        project_root / "data" / "datasets",
        project_root / "data" / "telegram_sessions",
    ]

    print(f"\n  Project root: {project_root}")
    for d in data_dirs:
        if d.exists():
            _ok(f"Data directory exists: {d}")
        else:
            _warn(f"Data directory missing: {d}  (will be created on first use)")


def check_hf_cache() -> None:
    hf_home = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if not hf_home:
        hf_home = str(Path.home() / ".cache" / "huggingface" / "hub")

    print(f"\n  Hugging Face cache: {hf_home}")
    bge_path = Path(hf_home) / "models--BAAI--bge-m3"
    if bge_path.exists():
        _ok("BAAI/bge-m3 cache directory found.")
    else:
        _warn("BAAI/bge-m3 cache NOT found. Run scripts/check_model_cache.py for details.")


def main() -> None:
    print("=" * 60)
    print("  SeaSearch — Environment Check")
    print("=" * 60)

    python_ok = check_python()
    if not python_ok:
        print("\n[BLOCKED] Python version requirement not met.")
        sys.exit(1)

    packages_ok = check_packages()
    check_paths()
    check_hf_cache()

    print("\n" + "=" * 60)
    if packages_ok:
        print("  Result: environment looks healthy for Phase 1.")
    else:
        print("  Result: some packages are missing — see [FAIL] items above.")
    print("=" * 60)


if __name__ == "__main__":
    main()
