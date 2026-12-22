"""Tests for atomic .npy embedding persistence and corruption handling."""

from pathlib import Path

import numpy as np
import pytest
from app.config import Settings
from app.services.embedding_store import (
    delete_embedding,
    embedding_path,
    load_embedding,
    save_embedding,
)


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(512).astype(np.float32)
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def test_save_load_roundtrip_and_no_temp_files(settings: Settings) -> None:
    """save_embedding writes atomically and load_embedding returns the normalized vector."""
    vec = _unit_vec(1)
    saved = save_embedding(settings, person_id=7, vec=vec)

    assert saved == embedding_path(settings, 7)
    assert saved.exists()
    assert list(settings.embeddings_dir.glob("*.tmp")) == []

    loaded = load_embedding(saved)
    assert loaded is not None
    assert loaded.dtype == np.float32
    assert loaded.shape == (512,)
    assert np.allclose(loaded, vec, atol=1e-6)


def test_save_embedding_validation(settings: Settings) -> None:
    """save_embedding rejects wrong shape, wrong dtype, NaN, and non-unit vectors."""
    valid = _unit_vec(2)

    with pytest.raises(ValueError):
        save_embedding(settings, 1, np.zeros(128, dtype=np.float32))

    with pytest.raises(ValueError):
        save_embedding(settings, 1, valid.astype(np.float64))

    nan_vec = valid.copy()
    nan_vec[0] = np.nan
    with pytest.raises(ValueError):
        save_embedding(settings, 1, nan_vec)

    with pytest.raises(ValueError):
        save_embedding(settings, 1, np.zeros(512, dtype=np.float32))

    with pytest.raises(ValueError):
        save_embedding(settings, 1, valid * 2.0)


def test_load_embedding_rejects_corrupt_and_pickle(tmp_path: Path) -> None:
    """load_embedding returns None on missing, wrong shape, NaN, zero, garbage, or pickle files."""
    assert load_embedding(tmp_path / "does_not_exist.npy") is None

    wrong_shape = tmp_path / "wrong_shape.npy"
    np.save(wrong_shape, np.ones(128, dtype=np.float32))
    assert load_embedding(wrong_shape) is None

    nan_file = tmp_path / "nan.npy"
    nan_vec = _unit_vec(3)
    nan_vec[10] = np.nan
    np.save(nan_file, nan_vec)
    assert load_embedding(nan_file) is None

    zero_file = tmp_path / "zero.npy"
    np.save(zero_file, np.zeros(512, dtype=np.float32))
    assert load_embedding(zero_file) is None

    garbage_file = tmp_path / "garbage.npy"
    garbage_file.write_bytes(b"not a valid npy file at all")
    assert load_embedding(garbage_file) is None

    pickle_file = tmp_path / "pickle.npy"
    np.save(pickle_file, np.array([{"evil": 1}], dtype=object), allow_pickle=True)
    assert load_embedding(pickle_file) is None


def test_delete_embedding_idempotent(settings: Settings) -> None:
    """delete_embedding removes existing files and returns False without raising if absent."""
    saved = save_embedding(settings, person_id=12, vec=_unit_vec(12))
    assert delete_embedding(saved) is True
    assert not saved.exists()
    assert delete_embedding(saved) is False
