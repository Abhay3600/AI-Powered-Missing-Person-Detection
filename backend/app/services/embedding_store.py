"""Atomic persistence helpers for per-person float32[512] face embeddings."""

import os
import tempfile
from pathlib import Path

import numpy as np
from loguru import logger

from app.config import Settings

EMBEDDING_DIM = 512


def embedding_path(settings: Settings, person_id: int) -> Path:
    """Return the canonical .npy embedding path for a person ID."""
    return settings.embeddings_dir / f"person_{person_id}.npy"


def save_embedding(settings: Settings, person_id: int, vec: np.ndarray) -> Path:
    """Validate a unit-norm float32[512] vector and write it atomically via temp file + replace."""
    if not isinstance(vec, np.ndarray):
        raise TypeError("Embedding must be a numpy ndarray")
    if vec.dtype != np.float32:
        raise ValueError(f"Embedding dtype must be float32, got {vec.dtype}")
    if vec.shape != (EMBEDDING_DIM,):
        raise ValueError(f"Embedding shape must be ({EMBEDDING_DIM},), got {vec.shape}")
    if not np.all(np.isfinite(vec)):
        raise ValueError("Embedding contains non-finite values")
    norm = float(np.linalg.norm(vec))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError(f"Embedding must be unit-normalized (norm={norm:.6f})")

    settings.embeddings_dir.mkdir(parents=True, exist_ok=True)
    target = embedding_path(settings, person_id)
    tmp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=settings.embeddings_dir,
            prefix=f"person_{person_id}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            np.save(tmp_file, vec, allow_pickle=False)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return target


def load_embedding(path: Path | str) -> np.ndarray | None:
    """Load, validate, and re-normalize a .npy embedding; return None on missing or corrupt files."""
    target = Path(path)
    if not target.is_file():
        logger.warning("Embedding file not found: {}", target)
        return None

    try:
        arr = np.load(target, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load embedding {}: {}", target, exc)
        return None

    if not isinstance(arr, np.ndarray) or arr.dtype.kind not in ("f", "i", "u"):
        logger.warning("Invalid embedding dtype in {}: {}", target, getattr(arr, "dtype", None))
        return None

    if arr.shape != (EMBEDDING_DIM,):
        logger.warning("Invalid embedding shape in {}: {}", target, arr.shape)
        return None

    vec = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(vec)):
        logger.warning("Embedding contains non-finite values: {}", target)
        return None

    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm < 1e-6:
        logger.warning("Embedding has zero or invalid norm in {}: {}", target, norm)
        return None

    return (vec / norm).astype(np.float32, copy=False)


def delete_embedding(path: Path | str) -> bool:
    """Remove an embedding file if present; never raise if missing."""
    target = Path(path)
    try:
        target.unlink()
        return True
    except FileNotFoundError:
        return False
