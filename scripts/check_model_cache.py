"""
scripts/check_model_cache.py — SeaSearch BGE-M3 model cache inspector.

Verifies that the BAAI/bge-m3 model files are present in the local
Hugging Face cache WITHOUT loading the model into RAM.

This script performs filesystem inspection only:
  - Does NOT load the model.
  - Does NOT generate embeddings.
  - Does NOT contact Hugging Face or any external service.
  - Does NOT download any files.

IMPORTANT: Cache presence does not prove model inference works.
A complete inference test is deferred to Phase 3.

Usage:
    python scripts/check_model_cache.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Files that must be present for a structurally valid BGE-M3 PyTorch cache.
_REQUIRED_FILES = {
    "config.json",
    "pytorch_model.bin",
    "tokenizer.json",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer_config.json",
}

# Optional but expected BGE-M3 specific files.
_EXPECTED_OPTIONAL = {
    "sparse_linear.pt",
    "colbert_linear.pt",
    "modules.json",
    "sentence_bert_config.json",
}

# Minimum expected size for the main weights file (bytes).
# BGE-M3 pytorch_model.bin is approximately 2.1 GB.
_MIN_WEIGHTS_SIZE_BYTES = 1_500_000_000  # 1.5 GB


def _ok(msg: str) -> None:
    print(f"  [OK]   {msg}")


def _warn(msg: str) -> None:
    print(f"  [WARN] {msg}")


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def _get_hf_cache_dir() -> Path:
    """Resolve the Hugging Face hub cache directory."""
    # Check environment overrides in priority order.
    for env_var in ("HUGGINGFACE_HUB_CACHE", "HF_HOME"):
        val = os.environ.get(env_var)
        if val:
            return Path(val)

    # Default location: ~/.cache/huggingface/hub
    return Path.home() / ".cache" / "huggingface" / "hub"


def _human_size(nbytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def inspect_snapshot(snapshot_dir: Path) -> bool:
    """Inspect one snapshot directory and return True if structurally valid."""
    present = set()
    total_size = 0

    for item in snapshot_dir.rglob("*"):
        if item.is_file():
            try:
                size = item.stat().st_size
            except OSError:
                size = 0
            total_size += size
            present.add(item.name)

    # Check required files
    missing = _REQUIRED_FILES - present
    if missing:
        _fail(f"Missing required files: {missing}")
        return False

    for fname in sorted(_REQUIRED_FILES):
        fpath = snapshot_dir / fname
        if fpath.exists():
            size = fpath.stat().st_size
            _ok(f"{fname} ({_human_size(size)})")

    # Check weights size
    weights = snapshot_dir / "pytorch_model.bin"
    if weights.exists():
        wsize = weights.stat().st_size
        if wsize < _MIN_WEIGHTS_SIZE_BYTES:
            _warn(
                f"pytorch_model.bin is only {_human_size(wsize)} — "
                f"expected ≥ {_human_size(_MIN_WEIGHTS_SIZE_BYTES)}. "
                "The file may be incomplete or a stub."
            )
        else:
            _ok(f"pytorch_model.bin size {_human_size(wsize)} — plausible.")

    # Optional files
    print("\n  Optional BGE-M3 files:")
    for fname in sorted(_EXPECTED_OPTIONAL):
        if fname in present:
            fpath = snapshot_dir / fname
            size = fpath.stat().st_size if fpath.exists() else 0
            _ok(f"{fname} ({_human_size(size)})")
        else:
            _warn(f"{fname} — not found (may limit sparse/ColBERT retrieval modes)")

    # ONNX check
    onnx_dir = snapshot_dir / "onnx"
    if onnx_dir.exists():
        onnx_files = list(onnx_dir.iterdir())
        _ok(f"ONNX export directory present ({len(onnx_files)} files)")
    else:
        _warn("No ONNX export directory found.")

    _ok(f"Total snapshot size: {_human_size(total_size)}")
    return True


def main() -> None:
    print("=" * 60)
    print("  SeaSearch — BGE-M3 Model Cache Inspector")
    print("=" * 60)

    hf_cache = _get_hf_cache_dir()
    print(f"\n  Hugging Face cache directory: {hf_cache}")

    if not hf_cache.exists():
        _fail(f"Cache directory does not exist: {hf_cache}")
        print("\n  Result: cache MISSING. BGE-M3 must be downloaded before Phase 3.")
        sys.exit(1)

    bge_cache = hf_cache / "models--BAAI--bge-m3"
    if not bge_cache.exists():
        _fail("BAAI/bge-m3 model directory not found in cache.")
        print("\n  Result: cache MISSING.")
        sys.exit(1)

    _ok(f"BGE-M3 cache directory found: {bge_cache}")

    # Find snapshots
    snapshots_dir = bge_cache / "snapshots"
    if not snapshots_dir.exists() or not any(snapshots_dir.iterdir()):
        _fail("No snapshots found in BGE-M3 cache.")
        print("\n  Result: cache INCOMPLETE.")
        sys.exit(1)

    snapshots = [d for d in snapshots_dir.iterdir() if d.is_dir()]
    _ok(f"Found {len(snapshots)} snapshot(s).")

    # Check refs/main to identify primary snapshot
    ref_main = bge_cache / "refs" / "main"
    main_snapshot_name = None
    if ref_main.exists():
        try:
            main_snapshot_name = ref_main.read_text().strip()
            _ok(f"Primary snapshot from refs/main: {main_snapshot_name[:16]}...")
        except Exception:
            pass

    valid_snapshots = []
    for snapshot in snapshots:
        is_main = snapshot.name == main_snapshot_name
        tag = " (PRIMARY refs/main)" if is_main else ""
        print(f"\n  Inspecting snapshot: {snapshot.name[:16]}...{tag}")
        valid = inspect_snapshot(snapshot)
        if valid:
            valid_snapshots.append(snapshot.name)

    print("\n" + "=" * 60)
    if valid_snapshots:
        msg = f"  Result: cache FOUND and STRUCTURALLY PLAUSIBLE ({len(valid_snapshots)} valid)."
        print(msg)
        print("  Note: Actual model inference is verified in Phase 3.")
    else:
        print("  Result: cache INCOMPLETE — no complete snapshot found.")
    print("=" * 60)


if __name__ == "__main__":
    main()
