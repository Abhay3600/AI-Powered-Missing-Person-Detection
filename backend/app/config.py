"""Application configuration, data directory initialization, and logging setup."""

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from loguru import logger
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR: Path = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env files."""

    model_config = SettingsConfigDict(
        env_file=(
            str(BACKEND_DIR.parent / ".env"),
            str(BACKEND_DIR / ".env"),
            ".env",
        ),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    APP_VERSION: str = "2.0.0"

    TRACEAI_HOST: str = "127.0.0.1"
    TRACEAI_PORT: int = 8000
    TRACEAI_RELOAD: bool = False

    CONFIDENCE_THRESHOLD: float = 0.50
    FACE_SIMILARITY_THRESHOLD: float = 0.60
    FRAME_SKIP: int = 3
    MAX_STREAMS: int = 16
    ALERT_COOLDOWN_SECONDS: int = 60
    TIMELINE_GAP_SECONDS: int = 30
    TRACK_IOU_THRESHOLD: float = 0.30
    TRACK_MAX_AGE: int = 30
    TRACK_MIN_HITS: int = 3
    GALLERY_REFRESH_SECONDS: int = 30
    SNAPSHOT_RETENTION_DAYS: int = 0
    API_TOKEN: str = ""
    CORS_ORIGINS: Annotated[list[str], NoDecode] = Field(default_factory=list)
    DEBUG: bool = False

    CRITICAL_SIMILARITY: float = 0.75
    DETECTION_MIN_INTERVAL_SECONDS: float = 1.0
    MAX_UPLOAD_MB: int = 2048
    MAX_IMAGE_MB: int = 10
    UPLOAD_ALERTS: bool = True
    TRACK_EMBED_EVERY_UNMATCHED: int = 3
    TRACK_EMBED_EVERY_MATCHED: int = 10

    DATA_DIR: Path = Field(default_factory=lambda: BACKEND_DIR / "data")

    @field_validator("DATA_DIR", mode="before")
    @classmethod
    def _resolve_data_dir(cls, value: Any) -> Path:
        """Resolve DATA_DIR relative to the backend directory when not absolute."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return (BACKEND_DIR / "data").resolve()
        path = Path(value)
        if not path.is_absolute():
            path = BACKEND_DIR / path
        return path.resolve()

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> list[str]:
        """Parse comma-separated or list CORS_ORIGINS into a list of strings."""
        if value is None:
            return []
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("[") and raw.endswith("]"):
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
            return [origin.strip() for origin in raw.split(",") if origin.strip()]
        if isinstance(value, (list, tuple, set)):
            return [str(origin).strip() for origin in value if str(origin).strip()]
        raise ValueError("CORS_ORIGINS must be a comma-separated string or list")

    @property
    def host(self) -> str:
        """Default server bind host."""
        return self.TRACEAI_HOST

    @property
    def port(self) -> int:
        """Default server bind port."""
        return self.TRACEAI_PORT

    @property
    def data_dir(self) -> Path:
        """Root runtime data directory."""
        return self.DATA_DIR

    @property
    def db_dir(self) -> Path:
        """SQLite database directory."""
        return self.DATA_DIR / "db"

    @property
    def uploads_dir(self) -> Path:
        """Uploaded images and videos directory."""
        return self.DATA_DIR / "uploads"

    @property
    def embeddings_dir(self) -> Path:
        """Person face embeddings (.npy) directory."""
        return self.DATA_DIR / "embeddings"

    @property
    def snapshots_dir(self) -> Path:
        """Detection crop snapshots directory."""
        return self.DATA_DIR / "snapshots"

    @property
    def models_dir(self) -> Path:
        """Local model weights directory."""
        return self.DATA_DIR / "models"

    @property
    def logs_dir(self) -> Path:
        """Application logs directory."""
        return self.DATA_DIR / "logs"

    @property
    def log_file(self) -> Path:
        """Primary Loguru log file path."""
        return self.logs_dir / "traceai.log"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings instance."""
    return Settings()


def ensure_data_dirs(settings: Settings | None = None) -> None:
    """Create the runtime data root and all required subdirectories."""
    cfg = settings or get_settings()
    for directory in (
        cfg.data_dir,
        cfg.db_dir,
        cfg.uploads_dir,
        cfg.embeddings_dir,
        cfg.snapshots_dir,
        cfg.models_dir,
        cfg.logs_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(settings: Settings | None = None) -> None:
    """Configure Loguru sinks: stderr INFO and rotating DEBUG log file."""
    cfg = settings or get_settings()
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | "
            "{name}:{function}:{line} - {message}"
        ),
    )
    logger.add(
        cfg.log_file,
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        encoding="utf-8",
    )
