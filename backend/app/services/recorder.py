"""Detection recording, snapshot persistence, throttling, and observer hooks."""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import cv2
import numpy as np
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models import Camera, Detection, WatchlistStatus

if TYPE_CHECKING:
    from app.services.pipeline import FrameAnalysis, TrackObservation

SNAPSHOT_JPEG_QUALITY = 90
TRACK_THROTTLE_RETENTION_SECONDS = 300.0

PostCommitAction = Callable[[], Awaitable[None]]


@dataclass(frozen=True)
class CameraContext:
    """Immutable camera metadata snapshot passed into pipeline runs."""

    id: int
    name: str
    location: str | None = None
    zone: str | None = None

    @classmethod
    def from_camera(cls, camera: Camera) -> "CameraContext":
        """Build a detached CameraContext from an ORM Camera row."""
        return cls(
            id=int(camera.id),
            name=str(camera.name),
            location=camera.location,
            zone=camera.zone,
        )


@dataclass(frozen=True)
class RecordedDetection:
    """Persisted Detection metadata paired with its originating TrackObservation."""

    detection_id: int
    track_id: int
    timestamp: datetime
    observation: "TrackObservation"
    snapshot_path: str | None


class DetectionObserver(Protocol):
    """Hook invoked inside the frame DB transaction after Detection rows are flushed."""

    async def on_recorded(
        self,
        session: AsyncSession,
        camera: CameraContext,
        recorded: list[RecordedDetection],
        analysis: "FrameAnalysis",
        timestamp: datetime,
    ) -> list[PostCommitAction]:
        """Perform additional DB writes on session and return post-commit async actions."""
        ...


@runtime_checkable
class TickObserver(Protocol):
    """Optional housekeeping hook invoked once per processed frame with event timestamp."""

    async def on_tick(
        self,
        camera: CameraContext,
        session_factory: Any,
        timestamp: datetime,
    ) -> None:
        """Run periodic event-time maintenance (e.g., closing expired timeline intervals)."""
        ...


def write_snapshot(
    settings: Settings,
    camera_id: int,
    crop_bgr: np.ndarray,
) -> str | None:
    """Encode BGR crop as JPEG q90 and write under data/snapshots; return filename or None."""
    try:
        ok, encoded = cv2.imencode(
            ".jpg",
            crop_bgr,
            [cv2.IMWRITE_JPEG_QUALITY, SNAPSHOT_JPEG_QUALITY],
        )
        if not ok:
            logger.warning("Failed to JPEG-encode snapshot for camera {}", camera_id)
            return None

        settings.snapshots_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(10):
            filename = f"cam{camera_id}_{uuid.uuid4().hex[:8]}.jpg"
            target = settings.snapshots_dir / filename
            if not target.exists():
                target.write_bytes(encoded.tobytes())
                return filename

        logger.warning("Could not allocate unique snapshot filename for camera {}", camera_id)
        return None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to write snapshot for camera {}: {}", camera_id, exc)
        return None


def cleanup_snapshot_files(settings: Settings, filenames: Sequence[str]) -> None:
    """Best-effort removal of snapshot filenames strictly inside settings.snapshots_dir."""
    root = settings.snapshots_dir.resolve()
    for filename in filenames:
        candidate = (root / filename).resolve()
        if not candidate.is_relative_to(root):
            continue
        try:
            candidate.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to clean up snapshot {}: {}", candidate, exc)


class DetectionRecorder:
    """Per-run event-time throttled Detection + snapshot writer."""

    def __init__(
        self,
        settings: Settings,
        observers: Sequence[DetectionObserver] = (),
        snapshot_writer: Callable[[Settings, int, np.ndarray], str | None] | None = None,
    ) -> None:
        self._settings = settings
        self._observers: tuple[DetectionObserver, ...] = tuple(observers)
        self._snapshot_writer = snapshot_writer or write_snapshot
        self._last_written: dict[int, datetime] = {}

    @property
    def observers(self) -> tuple[DetectionObserver, ...]:
        """Registered observers in invocation order."""
        return self._observers

    @property
    def tracked_throttle_count(self) -> int:
        """Number of track IDs currently retained in throttle bookkeeping."""
        return len(self._last_written)

    def _prune_old_entries(self, timestamp: datetime) -> None:
        stale = [
            tid
            for tid, last_ts in self._last_written.items()
            if (timestamp - last_ts).total_seconds() > TRACK_THROTTLE_RETENTION_SECONDS
        ]
        for tid in stale:
            del self._last_written[tid]

    def _should_record(self, obs: "TrackObservation", timestamp: datetime) -> bool:
        last_ts = self._last_written.get(obs.track_id)
        if last_ts is None or obs.is_first_emission or obs.identity_changed:
            return True
        return (timestamp - last_ts).total_seconds() >= self._settings.DETECTION_MIN_INTERVAL_SECONDS

    async def tick(
        self,
        camera: CameraContext,
        session_factory: Any,
        timestamp: datetime,
    ) -> None:
        """Invoke on_tick on all TickObservers, logging and swallowing errors."""
        for observer in self._observers:
            if isinstance(observer, TickObserver):
                try:
                    await observer.on_tick(camera, session_factory, timestamp)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Observer on_tick failed for camera {}: {}",
                        camera.id,
                        exc,
                    )

    async def record(
        self,
        session: AsyncSession,
        camera: CameraContext,
        analysis: "FrameAnalysis",
        timestamp: datetime,
    ) -> list[RecordedDetection]:
        """Throttle, write snapshots off-loop, insert & flush Detection rows (no commit)."""
        self._prune_old_entries(timestamp)
        selected = [obs for obs in analysis.observations if self._should_record(obs, timestamp)]
        if not selected:
            return []

        loop = asyncio.get_running_loop()
        snapshots: list[str | None] = []
        written_files: list[str] = []
        for obs in selected:
            snap_name = await loop.run_in_executor(
                None,
                self._snapshot_writer,
                self._settings,
                camera.id,
                obs.person_crop,
            )
            snapshots.append(snap_name)
            if snap_name is not None:
                written_files.append(snap_name)

        rows: list[Detection] = []
        for obs, snap_name in zip(selected, snapshots, strict=True):
            match = obs.match
            rows.append(
                Detection(
                    camera_id=camera.id,
                    track_id=obs.track_id,
                    timestamp=timestamp,
                    bbox_x1=float(obs.box.x1),
                    bbox_y1=float(obs.box.y1),
                    bbox_x2=float(obs.box.x2),
                    bbox_y2=float(obs.box.y2),
                    detector_confidence=float(obs.detector_confidence),
                    match_similarity=float(obs.match_similarity) if match is not None else 0.0,
                    person_id=match.person_id if match is not None else None,
                    is_watchlist_hit=(
                        match is not None and match.watchlist_status != WatchlistStatus.NONE
                    ),
                    snapshot_path=snap_name,
                )
            )

        try:
            session.add_all(rows)
            await session.flush()
        except Exception:
            cleanup_snapshot_files(self._settings, written_files)
            raise

        for obs in selected:
            self._last_written[obs.track_id] = timestamp

        return [
            RecordedDetection(
                detection_id=int(row.id),
                track_id=obs.track_id,
                timestamp=timestamp,
                observation=obs,
                snapshot_path=snap_name,
            )
            for row, obs, snap_name in zip(rows, selected, snapshots, strict=True)
        ]


def snapshot_abs_path(settings: Settings, filename: str) -> Path:
    """Resolve a stored snapshot filename to its path inside data/snapshots."""
    return settings.snapshots_dir / filename
