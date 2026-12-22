"""Tests for Step 1 configuration, directory creation, and logging setup."""

import sys
from pathlib import Path

import pytest
from loguru import logger

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import (
    Settings,
    ensure_data_dirs,
    get_settings,
    setup_logging,
)

SRS_ENV_VARS = [
    "TRACEAI_HOST",
    "TRACEAI_PORT",
    "TRACEAI_RELOAD",
    "DATA_DIR",
    "CONFIDENCE_THRESHOLD",
    "FACE_SIMILARITY_THRESHOLD",
    "FRAME_SKIP",
    "MAX_STREAMS",
    "ALERT_COOLDOWN_SECONDS",
    "TIMELINE_GAP_SECONDS",
    "TRACK_IOU_THRESHOLD",
    "TRACK_MAX_AGE",
    "TRACK_MIN_HITS",
    "GALLERY_REFRESH_SECONDS",
    "SNAPSHOT_RETENTION_DAYS",
    "API_TOKEN",
    "CORS_ORIGINS",
    "DEBUG",
    "CRITICAL_SIMILARITY",
    "DETECTION_MIN_INTERVAL_SECONDS",
    "MAX_UPLOAD_MB",
    "MAX_IMAGE_MB",
    "UPLOAD_ALERTS",
    "TRACK_EMBED_EVERY_UNMATCHED",
    "TRACK_EMBED_EVERY_MATCHED",
]


def test_defaults_match_srs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every default in SRS section 3 and section 2.1 matches Settings defaults."""
    for var in SRS_ENV_VARS:
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)

    assert settings.APP_VERSION == "2.0.0"
    assert settings.TRACEAI_HOST == "127.0.0.1"
    assert settings.TRACEAI_PORT == 8000
    assert settings.TRACEAI_RELOAD is False
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000

    assert settings.CONFIDENCE_THRESHOLD == 0.50
    assert settings.FACE_SIMILARITY_THRESHOLD == 0.60
    assert settings.FRAME_SKIP == 3
    assert settings.MAX_STREAMS == 16
    assert settings.ALERT_COOLDOWN_SECONDS == 60
    assert settings.TIMELINE_GAP_SECONDS == 30
    assert settings.TRACK_IOU_THRESHOLD == 0.30
    assert settings.TRACK_MAX_AGE == 30
    assert settings.TRACK_MIN_HITS == 3
    assert settings.GALLERY_REFRESH_SECONDS == 30
    assert settings.SNAPSHOT_RETENTION_DAYS == 0
    assert settings.API_TOKEN == ""
    assert settings.CORS_ORIGINS == []
    assert settings.DEBUG is False

    assert settings.CRITICAL_SIMILARITY == 0.75
    assert settings.DETECTION_MIN_INTERVAL_SECONDS == 1.0
    assert settings.MAX_UPLOAD_MB == 2048
    assert settings.MAX_IMAGE_MB == 10
    assert settings.UPLOAD_ALERTS is True
    assert settings.TRACK_EMBED_EVERY_UNMATCHED == 3
    assert settings.TRACK_EMBED_EVERY_MATCHED == 10

    assert settings.data_dir == BACKEND_DIR.resolve() / "data"
    assert settings.db_dir == settings.data_dir / "db"
    assert settings.uploads_dir == settings.data_dir / "uploads"
    assert settings.embeddings_dir == settings.data_dir / "embeddings"
    assert settings.snapshots_dir == settings.data_dir / "snapshots"
    assert settings.models_dir == settings.data_dir / "models"
    assert settings.logs_dir == settings.data_dir / "logs"

    for removed in ("REID_THRESHOLD", "SECRET_KEY", "ACCESS_TOKEN_EXPIRE_MINUTES", "ALGORITHM"):
        assert not hasattr(settings, removed)


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setting environment variables overrides Settings defaults and refreshes cache."""
    monkeypatch.setenv("TRACEAI_HOST", "0.0.0.0")
    monkeypatch.setenv("TRACEAI_PORT", "9090")
    monkeypatch.setenv("TRACEAI_RELOAD", "true")
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.75")
    monkeypatch.setenv("FACE_SIMILARITY_THRESHOLD", "0.72")
    monkeypatch.setenv("FRAME_SKIP", "5")
    monkeypatch.setenv("MAX_STREAMS", "8")
    monkeypatch.setenv("ALERT_COOLDOWN_SECONDS", "120")
    monkeypatch.setenv("TIMELINE_GAP_SECONDS", "45")
    monkeypatch.setenv("TRACK_IOU_THRESHOLD", "0.45")
    monkeypatch.setenv("TRACK_MAX_AGE", "20")
    monkeypatch.setenv("TRACK_MIN_HITS", "4")
    monkeypatch.setenv("GALLERY_REFRESH_SECONDS", "15")
    monkeypatch.setenv("SNAPSHOT_RETENTION_DAYS", "14")
    monkeypatch.setenv("API_TOKEN", "test-token-123")
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:3000, https://trace.example.com")
    monkeypatch.setenv("DEBUG", "true")

    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.TRACEAI_HOST == "0.0.0.0"
        assert settings.TRACEAI_PORT == 9090
        assert settings.TRACEAI_RELOAD is True
        assert settings.CONFIDENCE_THRESHOLD == 0.75
        assert settings.FACE_SIMILARITY_THRESHOLD == 0.72
        assert settings.FRAME_SKIP == 5
        assert settings.MAX_STREAMS == 8
        assert settings.ALERT_COOLDOWN_SECONDS == 120
        assert settings.TIMELINE_GAP_SECONDS == 45
        assert settings.TRACK_IOU_THRESHOLD == 0.45
        assert settings.TRACK_MAX_AGE == 20
        assert settings.TRACK_MIN_HITS == 4
        assert settings.GALLERY_REFRESH_SECONDS == 15
        assert settings.SNAPSHOT_RETENTION_DAYS == 14
        assert settings.API_TOKEN == "test-token-123"
        assert settings.CORS_ORIGINS == ["http://localhost:3000", "https://trace.example.com"]
        assert settings.DEBUG is True

        monkeypatch.setenv("CORS_ORIGINS", "")
        empty_cors = Settings(_env_file=None)
        assert empty_cors.CORS_ORIGINS == []
    finally:
        get_settings.cache_clear()


def test_ensure_data_dirs_creates_all_dirs(tmp_path: Path) -> None:
    """ensure_data_dirs creates data/ and every required subdirectory."""
    custom_data = tmp_path / "data"
    settings = Settings(_env_file=None, DATA_DIR=custom_data)

    ensure_data_dirs(settings)

    expected_dirs = [
        settings.data_dir,
        settings.db_dir,
        settings.uploads_dir,
        settings.embeddings_dir,
        settings.snapshots_dir,
        settings.models_dir,
        settings.logs_dir,
    ]
    for directory in expected_dirs:
        assert directory.exists()
        assert directory.is_dir()
        assert directory == custom_data or directory.parent == custom_data


def test_setup_logging_creates_log_file(tmp_path: Path) -> None:
    """setup_logging writes DEBUG logs to data/logs/traceai.log."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    ensure_data_dirs(settings)
    setup_logging(settings)
    try:
        logger.debug("step1 debug log check")
        assert settings.log_file.exists()
        assert "step1 debug log check" in settings.log_file.read_text(encoding="utf-8")
    finally:
        logger.remove()
