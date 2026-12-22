"""Offline uploaded video processing runner using the shared FramePipeline."""

import asyncio
import math
from datetime import datetime, timedelta
from typing import Any

import cv2
from loguru import logger
from sqlalchemy import update

from app.db import utcnow
from app.models import Camera, JobStatus, VideoJob
from app.services.gallery import Gallery
from app.services.observers import StopAwareObserver, build_observers
from app.services.pipeline import FramePipeline
from app.services.recorder import CameraContext, DetectionRecorder
from app.services.stream_processor import CaptureLike, default_capture_factory
from app.services.tracker import Tracker

MAX_CONCURRENT_JOBS = 1
DEFAULT_VIDEO_FPS = 25.0
PROGRESS_UPDATE_INTERVAL = 25
ERROR_TEXT_MAX_LEN = 500
SHUTDOWN_WAIT_SECONDS = 5.0


def _read_video_metadata(cap: CaptureLike) -> tuple[float, int]:
    """Read (fps, total_frames) from an open capture with safe fallbacks."""
    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
    except Exception:  # noqa: BLE001
        raw_fps = 0.0
    fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else DEFAULT_VIDEO_FPS

    try:
        raw_total = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    except Exception:  # noqa: BLE001
        raw_total = 0.0
    total_frames = int(raw_total) if (math.isfinite(raw_total) and raw_total > 0.0) else 0
    return (fps, total_frames)


async def _update_job(session_factory: Any, job_id: str, **values: Any) -> None:
    """Persist updated fields on a VideoJob row."""
    async with session_factory() as session:
        await session.execute(update(VideoJob).where(VideoJob.job_id == job_id).values(**values))
        await session.commit()


async def _release_capture(cap: CaptureLike | None) -> None:
    if cap is None:
        return
    loop = asyncio.get_running_loop()
    try:
        await loop.run_in_executor(None, cap.release)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Error releasing video job capture: {}", exc)


async def _notify_stop_observers(
    observers: list[Any],
    camera_ctx: CameraContext,
    session_factory: Any,
    timestamp: datetime,
) -> None:
    """Invoke on_stream_stop on all StopAware observers best-effort."""
    for observer in observers:
        if isinstance(observer, StopAwareObserver):
            try:
                await observer.on_stream_stop(camera_ctx, session_factory, timestamp)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Video job observer on_stream_stop failed for camera {}: {}",
                    camera_ctx.id,
                    exc,
                )


async def run_video_job(app_state: Any, job_id: str) -> None:
    """Execute one persisted VideoJob end-to-end using a private gallery and shared pipeline."""
    settings = app_state.settings
    session_factory = app_state.session_factory
    capture_factory = getattr(app_state, "capture_factory", None) or default_capture_factory
    loop = asyncio.get_running_loop()

    async with session_factory() as session:
        from sqlalchemy import select

        job = (
            await session.execute(select(VideoJob).where(VideoJob.job_id == job_id))
        ).scalar_one_or_none()
        if job is None:
            logger.warning("Video job {} not found; skipping", job_id)
            return
        camera = await session.get(Camera, job.camera_id)
        if camera is None:
            logger.warning("Camera {} for video job {} missing; marking failed", job.camera_id, job_id)
            job.status = JobStatus.FAILED
            job.error = "Camera missing"
            job.completed_at = utcnow()
            await session.commit()
            return

        camera_ctx = CameraContext.from_camera(camera)
        video_path = camera.stream_url or ""
        recorded_at = job.recorded_at

    await _update_job(
        session_factory,
        job_id,
        status=JobStatus.PROCESSING,
        started_at=utcnow(),
    )

    cap: CaptureLike | None = None
    observers: list[Any] = []
    stop_called = False
    processed_frames = 0
    detection_count = 0
    last_ts: datetime = recorded_at

    try:
        cap = await loop.run_in_executor(None, capture_factory, video_path)
        if cap is None:
            raise RuntimeError("Capture factory returned None")
        is_open = bool(await loop.run_in_executor(None, cap.isOpened))
        if not is_open:
            raise RuntimeError(f"Could not open video file: {video_path}")

        fps, total_frames = await loop.run_in_executor(None, _read_video_metadata, cap)
        await _update_job(session_factory, job_id, total_frames=total_frames)

        # Private gallery loaded once per job (FR-GAL-03)
        gallery = Gallery(settings)
        await gallery.refresh(session_factory)

        observers = build_observers(
            app_state,
            camera_ctx,
            live=False,
            alerts_enabled=bool(settings.UPLOAD_ALERTS),
        )
        recorder = DetectionRecorder(settings, observers=observers)
        pipeline = FramePipeline(
            settings=settings,
            detector=app_state.detector,
            face_engine=app_state.face_engine,
            gallery=gallery,
            tracker=Tracker.from_settings(settings),
            refresh_interval=None,
            session_factory=session_factory,
            recorder=recorder,
            camera=camera_ctx,
        )

        frame_skip = max(1, int(settings.FRAME_SKIP))
        frame_index = 0

        while True:
            grabbed = bool(await loop.run_in_executor(None, cap.grab))
            if not grabbed:
                break

            frame_index += 1
            if frame_index % frame_skip != 0:
                continue

            ok, frame = await loop.run_in_executor(None, cap.retrieve)
            if not ok or frame is None:
                break

            zero_based = frame_index - 1
            frame_ts = recorded_at + timedelta(seconds=zero_based / fps)
            last_ts = frame_ts

            result = await pipeline.process_frame(frame, frame_ts)
            processed_frames += 1
            detection_count += len(result.recorded)

            if processed_frames % PROGRESS_UPDATE_INTERVAL == 0:
                progress = (
                    min(99.9, (frame_index / total_frames) * 100.0) if total_frames > 0 else 0.0
                )
                await _update_job(
                    session_factory,
                    job_id,
                    processed_frames=processed_frames,
                    detection_count=detection_count,
                    progress_percent=round(progress, 2),
                )

        if not stop_called:
            stop_called = True
            await _notify_stop_observers(observers, camera_ctx, session_factory, last_ts)

        await _update_job(
            session_factory,
            job_id,
            status=JobStatus.COMPLETED,
            processed_frames=processed_frames,
            detection_count=detection_count,
            progress_percent=100.0,
            completed_at=utcnow(),
        )
        logger.info(
            "Video job {} completed (processed={}, detections={})",
            job_id,
            processed_frames,
            detection_count,
        )
    except asyncio.CancelledError:
        if observers and not stop_called:
            stop_called = True
            await _notify_stop_observers(observers, camera_ctx, session_factory, last_ts)
        raise
    except Exception as exc:  # noqa: BLE001
        error_text = str(exc)[:ERROR_TEXT_MAX_LEN] or exc.__class__.__name__
        logger.warning("Video job {} failed: {}", job_id, error_text)
        if observers and not stop_called:
            stop_called = True
            await _notify_stop_observers(observers, camera_ctx, session_factory, last_ts)
        await _update_job(
            session_factory,
            job_id,
            status=JobStatus.FAILED,
            processed_frames=processed_frames,
            detection_count=detection_count,
            error=error_text,
            completed_at=utcnow(),
        )
    finally:
        await _release_capture(cap)


class JobRunner:
    """Schedules uploaded video jobs serially behind a Semaphore and handles shutdown."""

    def __init__(self, app_state: Any, max_concurrent: int = MAX_CONCURRENT_JOBS) -> None:
        self._app_state = app_state
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def submit(self, job_id: str) -> asyncio.Task[None]:
        """Schedule job_id as a background asyncio task tracked until completion."""
        task = asyncio.create_task(self._run_guarded(job_id), name=f"video_job_{job_id}")
        self._tasks[job_id] = task
        return task

    async def _run_guarded(self, job_id: str) -> None:
        try:
            async with self._semaphore:
                await run_video_job(self._app_state, job_id)
        finally:
            self._tasks.pop(job_id, None)

    def active_job_ids(self) -> list[str]:
        """Return currently queued or running job IDs."""
        return list(self._tasks.keys())

    async def shutdown(self) -> None:
        """Cancel queued/running jobs and mark them failed with 'server shutting down'."""
        items = list(self._tasks.items())
        if not items:
            return

        job_ids = [jid for jid, _ in items]
        tasks = [task for _, task in items]
        for task in tasks:
            task.cancel()

        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=SHUTDOWN_WAIT_SECONDS,
            )
        except asyncio.TimeoutError:  # noqa: UP041
            logger.warning("Timed out waiting for {} video job(s) to cancel", len(tasks))
        finally:
            self._tasks.clear()

        session_factory = getattr(self._app_state, "session_factory", None)
        if session_factory is None:
            return
        try:
            async with session_factory() as session:
                await session.execute(
                    update(VideoJob)
                    .where(
                        VideoJob.job_id.in_(job_ids),
                        VideoJob.status.in_((JobStatus.QUEUED, JobStatus.PROCESSING)),
                    )
                    .values(
                        status=JobStatus.FAILED,
                        error="server shutting down",
                        completed_at=utcnow(),
                    )
                )
                await session.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to mark cancelled video jobs failed on shutdown: {}", exc)
