"""Pydantic v2 request, response, and WebSocket message schemas for TraceAI."""

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_serializer,
    field_validator,
    model_validator,
)

from app.models import AlertSeverity, CameraStatus, JobStatus, WatchlistStatus

RESOLUTION_PATTERN = r"^\d{2,5}x\d{2,5}$"


def _strip_required_name(value: Any) -> Any:
    """Trim whitespace and reject empty names."""
    if not isinstance(value, str):
        return value
    trimmed = value.strip()
    if not trimmed:
        raise ValueError("Name must not be empty")
    return trimmed


def _strip_optional_name(value: Any) -> Any:
    """Trim whitespace and reject empty names when provided."""
    if value is None or not isinstance(value, str):
        return value
    trimmed = value.strip()
    if not trimmed:
        raise ValueError("Name must not be empty")
    return trimmed


class APIModel(BaseModel):
    """Shared base model enforcing UTC-aware datetimes and Z-suffixed JSON output."""

    model_config = ConfigDict(from_attributes=True, extra="ignore")

    @field_validator("*", mode="after")
    @classmethod
    def _require_tz_aware_datetimes(cls, value: Any) -> Any:
        if isinstance(value, datetime):
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError("Datetime must be timezone-aware")
            return value.astimezone(timezone.utc)  # noqa: UP017
        return value

    @field_serializer("*", mode="wrap", when_used="json")
    def _serialize_datetimes(self, value: Any, nxt: SerializerFunctionWrapHandler) -> Any:
        if isinstance(value, datetime):
            return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")  # noqa: UP017
        return nxt(value)


# ---------------------------------------------------------------------------
# Persons
# ---------------------------------------------------------------------------


class PersonFields(APIModel):
    """Validated person fields used when creating a person (multipart route)."""

    name: str = Field(..., max_length=200)
    alias: str | None = Field(default=None, max_length=200)
    age: int | None = Field(default=None, ge=0, le=120)
    description: str | None = None
    watchlist_status: WatchlistStatus = WatchlistStatus.NONE

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, value: Any) -> Any:
        return _strip_required_name(value)


class PersonUpdate(APIModel):
    """Partial update payload for a person profile."""

    name: str | None = Field(default=None, max_length=200)
    alias: str | None = Field(default=None, max_length=200)
    age: int | None = Field(default=None, ge=0, le=120)
    description: str | None = None
    watchlist_status: WatchlistStatus | None = None

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, value: Any) -> Any:
        return _strip_optional_name(value)


class PersonOut(APIModel):
    """Serialized person profile without exposing embedding_path."""

    id: int
    name: str
    alias: str | None = None
    age: int | None = None
    description: str | None = None
    watchlist_status: WatchlistStatus
    face_image_path: str | None = None
    has_embedding: bool
    is_active: bool
    created_at: datetime
    updated_at: datetime

    @model_validator(mode="before")
    @classmethod
    def _compute_has_embedding(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "has_embedding" not in data and "embedding_path" in data:
                return {**data, "has_embedding": data["embedding_path"] is not None}
            return data
        if hasattr(data, "embedding_path") and not hasattr(data, "has_embedding"):
            payload: dict[str, Any] = {
                "id": data.id,
                "name": data.name,
                "alias": data.alias,
                "age": data.age,
                "description": data.description,
                "watchlist_status": data.watchlist_status,
                "face_image_path": data.face_image_path,
                "has_embedding": data.embedding_path is not None,
                "is_active": data.is_active,
                "created_at": data.created_at,
                "updated_at": data.updated_at,
            }
            if hasattr(data, "warning"):
                payload["warning"] = data.warning
            return payload
        return data


class PersonCreateOut(PersonOut):
    """Response payload for person creation with optional enrollment warning."""

    warning: str | None = None


class SearchResultOut(APIModel):
    """Ranked face-image search match entry."""

    person_id: int
    name: str
    watchlist_status: WatchlistStatus
    similarity: float
    is_match: bool
    last_camera_name: str | None = None
    last_seen: datetime | None = None
    face_image_path: str | None = None
    last_snapshot_path: str | None = None

    @field_validator("similarity", mode="after")
    @classmethod
    def _round_similarity(cls, value: float) -> float:
        return round(float(value), 4)


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------


class CameraCreate(APIModel):
    """Payload to register a new camera."""

    name: str = Field(..., max_length=200)
    location: str | None = Field(default=None, max_length=300)
    stream_url: str | None = Field(default=None, max_length=500)
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    zone: str | None = Field(default=None, max_length=100)
    fps: float = Field(default=25.0, gt=0)
    resolution: str = Field(default="1920x1080", pattern=RESOLUTION_PATTERN)

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, value: Any) -> Any:
        return _strip_required_name(value)


class CameraUpdate(APIModel):
    """Partial update payload for a camera (status is server-controlled and ignored)."""

    name: str | None = Field(default=None, max_length=200)
    location: str | None = Field(default=None, max_length=300)
    stream_url: str | None = Field(default=None, max_length=500)
    zone: str | None = Field(default=None, max_length=100)
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    fps: float | None = Field(default=None, gt=0)
    resolution: str | None = Field(default=None, pattern=RESOLUTION_PATTERN)

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, value: Any) -> Any:
        return _strip_optional_name(value)


class CameraOut(APIModel):
    """Serialized camera record."""

    id: int
    name: str
    location: str | None = None
    stream_url: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    zone: str | None = None
    status: CameraStatus
    fps: float
    resolution: str
    is_virtual: bool
    created_at: datetime


class CameraStatsOut(APIModel):
    """Runtime processing statistics for a camera stream."""

    camera_id: int
    running: bool
    fps: float
    frame_count: int


class HeatmapPointOut(APIModel):
    """Single cell count in a camera's 20x10 spatial heatmap."""

    grid_x: int
    grid_y: int
    count: int


# ---------------------------------------------------------------------------
# Detections
# ---------------------------------------------------------------------------


class DetectionOut(APIModel):
    """Serialized detection row with optional resolved person name."""

    id: int
    person_id: int | None = None
    camera_id: int
    track_id: int
    timestamp: datetime
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    detector_confidence: float
    match_similarity: float
    snapshot_path: str | None = None
    is_watchlist_hit: bool
    person_name: str | None = None


# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------


class TimelineEventOut(APIModel):
    """Continuous appearance interval for a person on a camera."""

    id: int
    camera_id: int
    camera_name: str | None = None
    location: str | None = None
    zone: str | None = None
    entered_at: datetime
    exited_at: datetime | None = None
    duration_seconds: float | None = None
    mean_similarity: float
    snapshot_path: str | None = None


class PersonTimelineOut(APIModel):
    """Aggregated movement timeline for a person."""

    person: PersonOut
    events: list[TimelineEventOut]
    total_cameras: int
    total_duration_seconds: float
    first_seen: datetime | None = None
    last_seen: datetime | None = None


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------


class AlertOut(APIModel):
    """Serialized watchlist alert with optional joined names."""

    id: int
    person_id: int | None = None
    person_name: str | None = None
    camera_id: int | None = None
    camera_name: str | None = None
    severity: AlertSeverity
    title: str
    message: str
    snapshot_path: str | None = None
    is_acknowledged: bool
    acknowledged_at: datetime | None = None
    triggered_at: datetime


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------


class DashboardStatsOut(APIModel):
    """Summary counters defined by FR-AN-01."""

    total_persons: int
    watchlisted_persons: int
    missing_persons: int
    suspects: int
    persons_of_interest: int
    active_cameras: int
    total_cameras: int
    alerts_today: int
    unacknowledged_alerts: int
    detections_today: int
    detections_last_hour: int


class TimelineBucketOut(APIModel):
    """Detection count for a single hour or day bucket."""

    bucket: datetime
    count: int


class WatchlistActivityOut(APIModel):
    """Activity summary row for a watchlisted person."""

    person_id: int
    name: str
    status: WatchlistStatus
    detection_count: int
    last_seen: datetime | None = None
    last_camera: str | None = None


class CameraActivityOut(APIModel):
    """Activity summary row for a camera."""

    camera_id: int
    name: str
    detections: int
    watchlist_hits: int
    status: CameraStatus
    zone: str | None = None
    location: str | None = None


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------


class UploadResponse(APIModel):
    """Response returned after accepting a video upload."""

    job_id: str
    camera_id: int


class JobOut(APIModel):
    """Serialized video processing job record."""

    job_id: str
    camera_id: int
    status: JobStatus
    total_frames: int
    processed_frames: int
    detection_count: int
    progress_percent: float
    error: str | None = None
    recorded_at: datetime
    original_name: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


class JobListOut(APIModel):
    """Wrapper listing persisted video processing jobs."""

    jobs: list[JobOut]


# ---------------------------------------------------------------------------
# System & WebSocket
# ---------------------------------------------------------------------------


class HealthOut(APIModel):
    """System health report from GET /api/health."""

    status: Literal["ok", "degraded"]
    version: str
    timestamp: datetime
    db: Literal["ok", "error"]
    detector: Literal["ok", "unavailable"]
    face_engine: Literal["ok", "unavailable"]
    streams_running: int


class WSConnected(APIModel):
    """WebSocket connection acknowledgment message."""

    type: Literal["connected"] = "connected"
    timestamp: datetime


class WSPong(APIModel):
    """WebSocket keepalive pong reply."""

    type: Literal["pong"] = "pong"
    timestamp: datetime


class WSFrame(APIModel):
    """WebSocket live preview frame message."""

    type: Literal["frame"] = "frame"
    camera_id: int
    fps: float
    detections: int
    frame_b64: str


class WSAlertData(APIModel):
    """Nested payload for a WebSocket alert notification."""

    alert_id: int
    person_id: int | None = None
    person_name: str | None = None
    camera_id: int | None = None
    severity: AlertSeverity
    message: str
    snapshot_path: str | None = None


class WSAlert(APIModel):
    """WebSocket watchlist alert broadcast message."""

    type: Literal["alert"] = "alert"
    data: WSAlertData
