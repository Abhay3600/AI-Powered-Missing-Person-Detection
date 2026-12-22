"""Stream processor contract and thread/async-safe camera stream manager."""

import asyncio
from collections.abc import Callable
from typing import Any, Protocol

from fastapi import HTTPException
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.models import Camera, CameraStatus
from app.services.interfaces import Detector
from app.services.observers import build_observers
from app.services.recorder import CameraContext


class StreamOpenError(RuntimeError):
    """Raised when a camera stream source cannot be opened."""


class StreamProcessor(Protocol):
    """Contract implemented by per-camera stream processors (Step 13, fakes in tests)."""

    async def start(self) -> None:
        """Begin processing frames for the configured camera."""
        ...

    async def stop(self) -> None:
        """Stop processing and release resources."""
        ...

    def stats(self) -> dict[str, Any]:
        """Return runtime metrics: {'fps': float, 'frame_count': int}."""
        ...


ProcessorFactory = Callable[[Camera, Any, "StreamManager"], StreamProcessor]


def make_live_processor(
    camera: Camera,
    app_state: Any,
    manager: "StreamManager",
) -> StreamProcessor:
    """Build a real LiveStreamProcessor wired to app.state services."""
    from app.services.stream_processor import LiveStreamProcessor

    camera_ctx = CameraContext.from_camera(camera)
    observers = build_observers(app_state, camera_ctx)
    return LiveStreamProcessor(
        camera=camera_ctx,
        stream_url=camera.stream_url or "",
        settings=app_state.settings,
        session_factory=app_state.session_factory,
        detector=app_state.detector,
        face_engine=app_state.face_engine,
        gallery=app_state.gallery,
        ws_manager=getattr(app_state, "ws_manager", None),
        manager=manager,
        observers=observers,
        capture_factory=getattr(app_state, "capture_factory", None),
    )


default_processor_factory = make_live_processor


class StreamManager:
    """Manages active camera stream processors and enforces MAX_STREAMS."""

    def __init__(
        self,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        detector_getter: Callable[[], Detector | None],
        processor_factory: ProcessorFactory | None = None,
        app_state: Any = None,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._detector_getter = detector_getter
        self._processor_factory: ProcessorFactory = (
            processor_factory if processor_factory is not None else default_processor_factory
        )
        self._app_state = app_state
        self._processors: dict[int, StreamProcessor] = {}
        self._lock = asyncio.Lock()

    def running_count(self) -> int:
        """Return the number of currently registered running streams."""
        return len(self._processors)

    def is_running(self, camera_id: int) -> bool:
        """Return True if a stream processor is active for camera_id."""
        return camera_id in self._processors

    def stats(self, camera_id: int) -> dict[str, Any] | None:
        """Return runtime stats for a running camera, or None if not running."""
        processor = self._processors.get(camera_id)
        if processor is None:
            return None
        return processor.stats()

    async def start(self, camera_id: int) -> Camera:
        """Validate preconditions in SRS order, start processor, and mark camera active."""
        async with self._lock, self._session_factory() as session:
            camera = await session.get(Camera, camera_id)
            if camera is None:
                raise HTTPException(status_code=404, detail="Camera not found")

            if not (camera.stream_url and camera.stream_url.strip()):
                raise HTTPException(
                    status_code=400,
                    detail="Camera stream_url is required to start",
                )

            detector = self._detector_getter()
            if detector is None or not bool(getattr(detector, "available", False)):
                raise HTTPException(status_code=503, detail="Detector is unavailable")

            if camera_id in self._processors:
                raise HTTPException(
                    status_code=409,
                    detail="Camera stream is already running",
                )

            if len(self._processors) >= self._settings.MAX_STREAMS:
                raise HTTPException(
                    status_code=409,
                    detail=f"Maximum concurrent streams limit reached ({self._settings.MAX_STREAMS})",
                )

            processor = self._processor_factory(camera, self._app_state, self)
            try:
                await processor.start()
            except StreamOpenError:
                camera.status = CameraStatus.ERROR
                await session.commit()
                raise

            self._processors[camera_id] = processor
            try:
                camera.status = CameraStatus.ACTIVE
                await session.commit()
                await session.refresh(camera)
            except Exception:
                self._processors.pop(camera_id, None)
                try:
                    await processor.stop()
                except Exception as stop_exc:  # noqa: BLE001
                    logger.warning(
                        "Rollback stop failed for camera {}: {}",
                        camera_id,
                        stop_exc,
                    )
                raise
            return camera

    async def stop(self, camera_id: int) -> Camera:
        """Stop a camera stream idempotently and mark it inactive."""
        async with self._lock, self._session_factory() as session:
            camera = await session.get(Camera, camera_id)
            if camera is None:
                raise HTTPException(status_code=404, detail="Camera not found")

            processor = self._processors.pop(camera_id, None)
            if processor is not None:
                try:
                    await processor.stop()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Error stopping processor for camera {}: {}", camera_id, exc)

            camera.status = CameraStatus.INACTIVE
            await session.commit()
            await session.refresh(camera)
            return camera

    async def notify_exit(self, camera_id: int, errored: bool) -> None:
        """Called by a processor when its run terminates on its own."""
        async with self._lock:
            self._processors.pop(camera_id, None)
            async with self._session_factory() as session:
                camera = await session.get(Camera, camera_id)
                if camera is None:
                    return
                camera.status = CameraStatus.ERROR if errored else CameraStatus.INACTIVE
                await session.commit()

    async def stop_all(self) -> None:
        """Stop all running processors during shutdown, continuing past individual errors."""
        async with self._lock:
            items = list(self._processors.items())
            self._processors.clear()

            for camera_id, processor in items:
                try:
                    await processor.stop()
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Failed to stop stream processor for camera {}: {}",
                        camera_id,
                        exc,
                    )
