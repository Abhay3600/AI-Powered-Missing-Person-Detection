"""Live camera stream processor executing off-loop capture, pipeline, and previews."""

import asyncio
import math
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db import utcnow
from app.services.gallery import Gallery
from app.services.interfaces import Detector, FaceEngine
from app.services.observers import StopAwareObserver
from app.services.pipeline import FramePipeline
from app.services.preview import render_preview
from app.services.recorder import CameraContext, DetectionObserver, DetectionRecorder
from app.services.stream_manager import StreamOpenError
from app.services.tracker import Tracker
from app.services.ws_manager import ConnectionManager

DEFAULT_OPEN_TIMEOUT = 15.0
DEFAULT_VIDEO_FPS = 25.0
FILE_EOF_SLEEP_SECONDS = 2.0
MAX_FILE_REWIND_FAILURES = 5
MAX_DEVICE_FAILURES = 5
BACKOFF_SCHEDULE: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 10.0)
MAX_CONSECUTIVE_PIPELINE_ERRORS = 50
FPS_EMA_ALPHA = 0.2


class CaptureLike(Protocol):
    """Subset of cv2.VideoCapture used by LiveStreamProcessor."""

    def isOpened(self) -> bool:
        """Return True if the capture source is open."""
        ...

    def grab(self) -> bool:
        """Advance to the next frame without decoding."""
        ...

    def retrieve(self) -> tuple[bool, np.ndarray | None]:
        """Decode and return the most recently grabbed frame."""
        ...

    def get(self, prop: int) -> float:
        """Return a numeric capture property."""
        ...

    def set(self, prop: int, value: float) -> bool:
        """Set a numeric capture property."""
        ...

    def release(self) -> None:
        """Close the capture and release underlying resources."""
        ...


CaptureFactory = Callable[[int | str], CaptureLike]


def default_capture_factory(source: int | str) -> CaptureLike:
    """Open a device index or URL/file path using OpenCV VideoCapture."""
    return cv2.VideoCapture(source)  # type: ignore[return-value]


def parse_source(raw_source: str) -> tuple[int | str, bool]:
    """Parse stream_url per FR-LIVE-01 and determine whether it is a local file source."""
    trimmed = raw_source.strip()
    if trimmed.isdigit():
        return (int(trimmed), False)
    return (trimmed, Path(trimmed).is_file())


class LiveStreamProcessor:
    """Processes one camera stream in a single asyncio task with off-loop OpenCV/AI work."""

    def __init__(
        self,
        camera: CameraContext,
        stream_url: str,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        detector: Detector,
        face_engine: FaceEngine,
        gallery: Gallery,
        ws_manager: ConnectionManager | None,
        manager: Any,
        observers: Sequence[DetectionObserver] = (),
        capture_factory: CaptureFactory | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        open_timeout: float = DEFAULT_OPEN_TIMEOUT,
    ) -> None:
        self._camera = camera
        self._raw_stream_url = stream_url
        self._source, self._is_file = parse_source(stream_url)
        self._settings = settings
        self._session_factory = session_factory
        self._detector = detector
        self._face_engine = face_engine
        self._gallery = gallery
        self._ws_manager = ws_manager
        self._manager = manager
        self._observers: tuple[DetectionObserver, ...] = tuple(observers)
        self._capture_factory: CaptureFactory = capture_factory or default_capture_factory
        self._sleep = sleep
        self._clock = clock
        self._open_timeout = open_timeout

        self._capture: CaptureLike | None = None
        self._pipeline: FramePipeline | None = None
        self._video_fps: float = DEFAULT_VIDEO_FPS
        self._task: asyncio.Task[None] | None = None
        self._fps: float = 0.0
        self._frame_count: int = 0
        self._frame_index: int = 0
        self._last_processed_at: float | None = None
        self._stopped: bool = False
        self._shutdown_done: bool = False

    def stats(self) -> dict[str, Any]:
        """Return smoothed processing FPS and total read frame count."""
        return {"fps": round(self._fps, 2), "frame_count": self._frame_count}

    async def _release_capture(self, cap: CaptureLike | None) -> None:
        if cap is None:
            return
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, cap.release)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Error releasing capture for camera {}: {}", self._camera.id, exc)

    async def _open_capture(self) -> CaptureLike:
        """Open the capture in the executor with timeout, releasing anything left behind."""
        loop = asyncio.get_running_loop()
        timed_out = False

        def _open_sync() -> CaptureLike:
            cap = self._capture_factory(self._source)
            if timed_out and cap is not None:
                try:
                    cap.release()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Error releasing late capture for camera {}: {}", self._camera.id, exc)
            return cap

        try:
            cap = await asyncio.wait_for(
                loop.run_in_executor(None, _open_sync),
                timeout=self._open_timeout,
            )
        except asyncio.TimeoutError as exc:  # noqa: UP041
            timed_out = True
            raise StreamOpenError(
                f"Timed out opening stream source for camera {self._camera.id}"
            ) from exc
        except StreamOpenError:
            raise
        except Exception as exc:
            raise StreamOpenError(
                f"Failed to open stream source for camera {self._camera.id}: {exc}"
            ) from exc

        if cap is None:
            raise StreamOpenError(f"Capture factory returned None for camera {self._camera.id}")

        try:
            is_open = bool(await loop.run_in_executor(None, cap.isOpened))
        except Exception as exc:
            await self._release_capture(cap)
            raise StreamOpenError(
                f"Failed to check capture status for camera {self._camera.id}: {exc}"
            ) from exc

        if not is_open:
            await self._release_capture(cap)
            raise StreamOpenError(
                f"Could not open stream source for camera {self._camera.id}: {self._raw_stream_url}"
            )

        return cap

    async def _read_video_fps(self, cap: CaptureLike) -> float:
        loop = asyncio.get_running_loop()
        try:
            raw_fps = float(await loop.run_in_executor(None, cap.get, cv2.CAP_PROP_FPS))
        except Exception:  # noqa: BLE001
            return DEFAULT_VIDEO_FPS
        if not math.isfinite(raw_fps) or raw_fps <= 0.0:
            return DEFAULT_VIDEO_FPS
        return raw_fps

    async def start(self) -> None:
        """Open the capture, initialize a fresh per-run pipeline, and launch the run loop."""
        self._source, self._is_file = parse_source(self._raw_stream_url)
        cap = await self._open_capture()
        self._capture = cap
        self._video_fps = await self._read_video_fps(cap) if self._is_file else DEFAULT_VIDEO_FPS

        tracker = Tracker.from_settings(self._settings)
        recorder = DetectionRecorder(self._settings, observers=self._observers)
        self._pipeline = FramePipeline(
            settings=self._settings,
            detector=self._detector,
            face_engine=self._face_engine,
            gallery=self._gallery,
            tracker=tracker,
            refresh_interval=self._settings.GALLERY_REFRESH_SECONDS,
            session_factory=self._session_factory,
            recorder=recorder,
            camera=self._camera,
        )

        self._fps = 0.0
        self._frame_count = 0
        self._frame_index = 0
        self._last_processed_at = None
        self._stopped = False
        self._shutdown_done = False

        self._task = asyncio.create_task(self._run_loop())
        logger.info(
            "Started live stream for camera {} (source={}, file={}, fps={:.1f})",
            self._camera.id,
            self._source,
            self._is_file,
            self._video_fps,
        )

    async def stop(self) -> None:
        """Idempotently cancel the run task and perform shared shutdown (no notify_exit)."""
        if self._stopped:
            await self._shutdown()
            return
        self._stopped = True
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        await self._shutdown()

    async def _shutdown(self) -> None:
        """Release capture and invoke StopAwareObserver hooks exactly once."""
        if self._shutdown_done:
            return
        self._shutdown_done = True

        cap = self._capture
        self._capture = None
        await self._release_capture(cap)

        stop_ts = utcnow()
        for observer in self._observers:
            if isinstance(observer, StopAwareObserver):
                try:
                    await observer.on_stream_stop(self._camera, self._session_factory, stop_ts)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Observer on_stream_stop failed for camera {}: {}",
                        self._camera.id,
                        exc,
                    )

        logger.info(
            "Stopped live stream for camera {} (frames={}, fps={:.2f})",
            self._camera.id,
            self._frame_count,
            self._fps,
        )

    async def _handle_device_failure(self, device_failures: int) -> bool:
        """Sleep with backoff, release and reopen capture; return True if fatal."""
        idx = min(device_failures - 1, len(BACKOFF_SCHEDULE) - 1)
        delay = BACKOFF_SCHEDULE[idx]
        logger.warning(
            "Read failure {}/{} on camera {}; backing off {:.1f}s",
            device_failures,
            MAX_DEVICE_FAILURES,
            self._camera.id,
            delay,
        )
        await self._sleep(delay)
        if device_failures >= MAX_DEVICE_FAILURES:
            return True

        old_cap = self._capture
        self._capture = None
        await self._release_capture(old_cap)
        try:
            self._capture = await self._open_capture()
        except StreamOpenError as exc:
            logger.warning("Reopen failed for camera {}: {}", self._camera.id, exc)
        return False

    async def _run_loop(self) -> None:
        """Single processing task looping over frame grabs, inference, recording, and previews."""
        assert self._pipeline is not None
        loop = asyncio.get_running_loop()
        frame_skip = max(1, int(self._settings.FRAME_SKIP))
        frame_interval = (1.0 / self._video_fps) if self._is_file else 0.0

        device_failures = 0
        file_rewind_failures = 0
        frames_since_rewind = 0
        consecutive_pipeline_errors = 0
        errored = False

        while True:
            tick_start = self._clock()
            cap = self._capture
            if cap is None:
                grabbed = False
            else:
                try:
                    grabbed = bool(await loop.run_in_executor(None, cap.grab))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("grab() failed on camera {}: {}", self._camera.id, exc)
                    grabbed = False

            if not grabbed:
                if self._is_file:
                    if frames_since_rewind == 0:
                        file_rewind_failures += 1
                        if file_rewind_failures >= MAX_FILE_REWIND_FAILURES:
                            logger.error(
                                "Unreadable file stream for camera {} after {} failed rewinds",
                                self._camera.id,
                                file_rewind_failures,
                            )
                            errored = True
                            break
                    else:
                        file_rewind_failures = 0

                    await self._sleep(FILE_EOF_SLEEP_SECONDS)
                    if self._capture is not None:
                        try:
                            await loop.run_in_executor(
                                None,
                                self._capture.set,
                                cv2.CAP_PROP_POS_FRAMES,
                                0.0,
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "Failed to rewind file stream for camera {}: {}",
                                self._camera.id,
                                exc,
                            )
                    frames_since_rewind = 0
                    continue

                device_failures += 1
                fatal = await self._handle_device_failure(device_failures)
                if fatal:
                    errored = True
                    break
                continue

            self._frame_index += 1
            self._frame_count += 1
            frames_since_rewind += 1
            if self._is_file:
                file_rewind_failures = 0

            if self._frame_index % frame_skip == 0:
                try:
                    ok, frame = await loop.run_in_executor(None, cap.retrieve)  # type: ignore[union-attr]
                except Exception as exc:  # noqa: BLE001
                    logger.warning("retrieve() failed on camera {}: {}", self._camera.id, exc)
                    ok, frame = False, None

                if not ok or frame is None:
                    if not self._is_file:
                        device_failures += 1
                        fatal = await self._handle_device_failure(device_failures)
                        if fatal:
                            errored = True
                            break
                    continue

                if not self._is_file:
                    device_failures = 0

                timestamp = utcnow()
                try:
                    result = await self._pipeline.process_frame(frame, timestamp)
                except Exception as exc:  # noqa: BLE001
                    consecutive_pipeline_errors += 1
                    logger.warning(
                        "Pipeline error on camera {} ({}/{}): {}",
                        self._camera.id,
                        consecutive_pipeline_errors,
                        MAX_CONSECUTIVE_PIPELINE_ERRORS,
                        exc,
                    )
                    if consecutive_pipeline_errors >= MAX_CONSECUTIVE_PIPELINE_ERRORS:
                        errored = True
                        break
                    continue

                consecutive_pipeline_errors = 0
                now_mono = self._clock()
                if self._last_processed_at is not None:
                    dt = now_mono - self._last_processed_at
                    if dt > 0.0:
                        inst_fps = frame_skip / dt
                        if self._fps <= 0.0:
                            self._fps = inst_fps
                        else:
                            self._fps = (
                                FPS_EMA_ALPHA * inst_fps + (1.0 - FPS_EMA_ALPHA) * self._fps
                            )
                self._last_processed_at = now_mono

                if self._ws_manager is not None and self._ws_manager.has_clients:
                    try:
                        frame_b64 = await loop.run_in_executor(
                            None,
                            render_preview,
                            frame,
                            result.analysis.observations,
                        )
                        await self._ws_manager.broadcast_frame(
                            camera_id=self._camera.id,
                            fps=round(self._fps, 2),
                            detections=len(result.analysis.observations),
                            frame_b64=frame_b64,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.debug(
                            "Preview encode/broadcast failed for camera {}: {}",
                            self._camera.id,
                            exc,
                        )
            elif not self._is_file:
                device_failures = 0

            if self._is_file and frame_interval > 0.0:
                elapsed = self._clock() - tick_start
                remaining = frame_interval - elapsed
                if remaining > 0.0:
                    await self._sleep(remaining)

        await self._shutdown()
        if not self._stopped and self._manager is not None:
            await self._manager.notify_exit(self._camera.id, errored=errored)
