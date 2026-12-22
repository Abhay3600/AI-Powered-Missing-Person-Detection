"""SQLAlchemy ORM models and domain enums for TraceAI."""

from datetime import datetime
from enum import Enum

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy import (
    Enum as SAEnum,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship, validates

from app.db import Base, UTCDateTime, utcnow


def _enum_values(enum_cls: type[Enum]) -> list[str]:
    return [str(member.value) for member in enum_cls]


class WatchlistStatus(str, Enum):
    """Person watchlist classification."""

    NONE = "none"
    MISSING = "missing"
    SUSPECT = "suspect"
    PERSON_OF_INTEREST = "person_of_interest"

    def __str__(self) -> str:
        return self.value


class CameraStatus(str, Enum):
    """Operational state of a registered camera."""

    ACTIVE = "active"
    INACTIVE = "inactive"
    ERROR = "error"

    def __str__(self) -> str:
        return self.value


class AlertSeverity(str, Enum):
    """Severity levels for watchlist match alerts."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    def __str__(self) -> str:
        return self.value


class JobStatus(str, Enum):
    """Execution states for uploaded video processing jobs."""

    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

    def __str__(self) -> str:
        return self.value


class Person(Base):
    """Enrolled identity profile."""

    __tablename__ = "persons"
    __table_args__ = (
        CheckConstraint("length(trim(name)) > 0", name="ck_persons_name_nonempty"),
        CheckConstraint("age IS NULL OR (age >= 0 AND age <= 120)", name="ck_persons_age_range"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    alias: Mapped[str | None] = mapped_column(String(200), nullable=True)
    age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    watchlist_status: Mapped[WatchlistStatus] = mapped_column(
        SAEnum(WatchlistStatus, values_callable=_enum_values, native_enum=False, length=32),
        nullable=False,
        default=WatchlistStatus.NONE,
    )
    embedding_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    face_image_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        nullable=False,
        default=utcnow,
        onupdate=utcnow,
    )

    detections: Mapped[list["Detection"]] = relationship(
        "Detection",
        back_populates="person",
        passive_deletes="all",
    )
    timeline_events: Mapped[list["TimelineEvent"]] = relationship(
        "TimelineEvent",
        back_populates="person",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    alerts: Mapped[list["Alert"]] = relationship(
        "Alert",
        back_populates="person",
        passive_deletes="all",
    )

    @validates("name")
    def _validate_name(self, _key: str, value: str) -> str:
        trimmed = value.strip() if isinstance(value, str) else ""
        if not trimmed:
            raise ValueError("Person name must not be empty")
        return trimmed

    @validates("age")
    def _validate_age(self, _key: str, value: int | None) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 120:
            raise ValueError("Person age must be between 0 and 120")
        return value


class Camera(Base):
    """Registered video source (webcam, RTSP stream, file, or virtual upload camera)."""

    __tablename__ = "cameras"
    __table_args__ = (
        CheckConstraint("length(trim(name)) > 0", name="ck_cameras_name_nonempty"),
        CheckConstraint(
            "latitude IS NULL OR (latitude >= -90.0 AND latitude <= 90.0)",
            name="ck_cameras_latitude_range",
        ),
        CheckConstraint(
            "longitude IS NULL OR (longitude >= -180.0 AND longitude <= 180.0)",
            name="ck_cameras_longitude_range",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    location: Mapped[str | None] = mapped_column(String(300), nullable=True)
    stream_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    zone: Mapped[str | None] = mapped_column(String(100), nullable=True)
    status: Mapped[CameraStatus] = mapped_column(
        SAEnum(CameraStatus, values_callable=_enum_values, native_enum=False, length=16),
        nullable=False,
        default=CameraStatus.INACTIVE,
    )
    fps: Mapped[float] = mapped_column(Float, nullable=False, default=25.0)
    resolution: Mapped[str] = mapped_column(String(20), nullable=False, default="1920x1080")
    is_virtual: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utcnow)

    detections: Mapped[list["Detection"]] = relationship(
        "Detection",
        back_populates="camera",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    timeline_events: Mapped[list["TimelineEvent"]] = relationship(
        "TimelineEvent",
        back_populates="camera",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    alerts: Mapped[list["Alert"]] = relationship(
        "Alert",
        back_populates="camera",
        passive_deletes="all",
    )
    heatmap_cells: Mapped[list["HeatmapCell"]] = relationship(
        "HeatmapCell",
        back_populates="camera",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    video_jobs: Mapped[list["VideoJob"]] = relationship(
        "VideoJob",
        back_populates="camera",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    @validates("name")
    def _validate_name(self, _key: str, value: str) -> str:
        trimmed = value.strip() if isinstance(value, str) else ""
        if not trimmed:
            raise ValueError("Camera name must not be empty")
        return trimmed

    @validates("latitude")
    def _validate_latitude(self, _key: str, value: float | None) -> float | None:
        if value is None:
            return None
        if value < -90.0 or value > 90.0:
            raise ValueError("Camera latitude must be between -90 and 90")
        return float(value)

    @validates("longitude")
    def _validate_longitude(self, _key: str, value: float | None) -> float | None:
        if value is None:
            return None
        if value < -180.0 or value > 180.0:
            raise ValueError("Camera longitude must be between -180 and 180")
        return float(value)


class Detection(Base):
    """Single person detection event from live or uploaded video."""

    __tablename__ = "detections"
    __table_args__ = (Index("ix_detections_person_camera", "person_id", "camera_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    person_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("persons.id", ondelete="SET NULL"),
        nullable=True,
    )
    camera_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("cameras.id", ondelete="CASCADE"),
        nullable=False,
    )
    track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        UTCDateTime,
        nullable=False,
        default=utcnow,
        index=True,
    )
    bbox_x1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x2: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y2: Mapped[float] = mapped_column(Float, nullable=False)
    detector_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    match_similarity: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    snapshot_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    is_watchlist_hit: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    person: Mapped[Person | None] = relationship("Person", back_populates="detections")
    camera: Mapped[Camera] = relationship("Camera", back_populates="detections")


class TimelineEvent(Base):
    """Continuous appearance interval for a matched person on a camera."""

    __tablename__ = "timeline_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    person_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("persons.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    camera_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("cameras.id", ondelete="CASCADE"),
        nullable=False,
    )
    entered_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        nullable=False,
        default=utcnow,
        index=True,
    )
    exited_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    mean_similarity: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    snapshot_path: Mapped[str | None] = mapped_column(String(500), nullable=True)

    person: Mapped[Person] = relationship("Person", back_populates="timeline_events")
    camera: Mapped[Camera] = relationship("Camera", back_populates="timeline_events")


class Alert(Base):
    """Watchlist hit notification."""

    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    person_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("persons.id", ondelete="SET NULL"),
        nullable=True,
    )
    camera_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("cameras.id", ondelete="SET NULL"),
        nullable=True,
    )
    severity: Mapped[AlertSeverity] = mapped_column(
        SAEnum(AlertSeverity, values_callable=_enum_values, native_enum=False, length=16),
        nullable=False,
        default=AlertSeverity.MEDIUM,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    snapshot_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    is_acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    acknowledged_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    triggered_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        nullable=False,
        default=utcnow,
        index=True,
    )

    person: Mapped[Person | None] = relationship("Person", back_populates="alerts")
    camera: Mapped[Camera | None] = relationship("Camera", back_populates="alerts")


class HeatmapCell(Base):
    """Daily detection count in a 20x10 spatial grid cell per camera."""

    __tablename__ = "heatmap_cells"
    __table_args__ = (
        UniqueConstraint("camera_id", "grid_x", "grid_y", "date_bucket", name="uq_heatmap_cell"),
        CheckConstraint("grid_x >= 0 AND grid_x <= 19", name="ck_heatmap_grid_x_range"),
        CheckConstraint("grid_y >= 0 AND grid_y <= 9", name="ck_heatmap_grid_y_range"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("cameras.id", ondelete="CASCADE"),
        nullable=False,
    )
    grid_x: Mapped[int] = mapped_column(Integer, nullable=False)
    grid_y: Mapped[int] = mapped_column(Integer, nullable=False)
    date_bucket: Mapped[str] = mapped_column(String(10), nullable=False)
    count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    camera: Mapped[Camera] = relationship("Camera", back_populates="heatmap_cells")


class VideoJob(Base):
    """Persisted offline uploaded video processing job."""

    __tablename__ = "video_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(String(10), nullable=False, unique=True, index=True)
    camera_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("cameras.id", ondelete="CASCADE"),
        nullable=False,
    )
    status: Mapped[JobStatus] = mapped_column(
        SAEnum(JobStatus, values_callable=_enum_values, native_enum=False, length=16),
        nullable=False,
        default=JobStatus.QUEUED,
    )
    total_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    detection_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    progress_percent: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    recorded_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False, default=utcnow)
    original_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)

    camera: Mapped[Camera] = relationship("Camera", back_populates="video_jobs")
