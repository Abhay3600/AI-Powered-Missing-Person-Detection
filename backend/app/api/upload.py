"""Video upload and job status API endpoints under /api/v1/upload."""

import asyncio
import os
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_app_settings, get_detector, get_session
from app.config import Settings
from app.db import utcnow
from app.models import Camera, CameraStatus, JobStatus, VideoJob
from app.schemas import JobListOut, JobOut, UploadResponse
from app.services.interfaces import Detector
from app.services.stream_processor import default_capture_factory
from app.services.video_job import JobRunner

router = APIRouter(prefix="/upload", tags=["upload"])

ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}
)
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{10}$")
JOBS_LIST_LIMIT = 50


def _sanitize_original_name(raw_name: str | None) -> str | None:
    """Strip directory parts and control chars for display-only original_name."""
    if not raw_name:
        return None
    base = os.path.basename(raw_name.replace("\\", "/"))
    cleaned = "".join(ch for ch in base if ord(ch) >= 32 and ord(ch) != 127).strip()
    if not cleaned:
        return None
    return cleaned[:255]


def _safe_extension(original_name: str | None) -> str:
    if original_name:
        suffix = Path(original_name).suffix.lower()
        if suffix in ALLOWED_VIDEO_EXTENSIONS:
            return suffix
    return ".mp4"


def _parse_recorded_at(raw_value: str | None) -> datetime:
    """Parse optional ISO-8601 timezone-aware timestamp, defaulting to UTC now."""
    if raw_value is None or not raw_value.strip():
        return utcnow()
    normalized = raw_value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="recorded_at must be a valid ISO-8601 datetime",
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise HTTPException(
            status_code=422,
            detail="recorded_at must include a timezone offset",
        )
    return parsed.astimezone(timezone.utc)  # noqa: UP017


def _probe_video(capture_factory: Any, file_path: str) -> bool:
    """Verify the saved video opens cleanly via capture_factory, always releasing it."""
    cap = None
    try:
        cap = capture_factory(file_path)
        if cap is None:
            return False
        return bool(cap.isOpened())
    except Exception:  # noqa: BLE001
        return False
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Error releasing probed video capture: {}", exc)


def _write_chunk(fh: Any, chunk: bytes) -> None:
    fh.write(chunk)


@router.post("/video", response_model=UploadResponse, status_code=202)
async def upload_video(
    request: Request,
    file: Annotated[UploadFile, File()],
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    detector: Annotated[Detector, Depends(get_detector)],
    camera_name: Annotated[str | None, Form()] = None,
    location: Annotated[str | None, Form()] = None,
    zone: Annotated[str | None, Form()] = None,
    recorded_at: Annotated[str | None, Form()] = None,
) -> UploadResponse:
    """Stream-validate a video upload, create virtual camera + queued job, and schedule it."""
    # Form text validation
    norm_cam_name = (camera_name or "").strip() or "Uploaded Video"
    if len(norm_cam_name) > 200:
        raise HTTPException(status_code=422, detail="camera_name must be at most 200 characters")
    norm_location = (location or "").strip() or "Unknown"
    if len(norm_location) > 300:
        raise HTTPException(status_code=422, detail="location must be at most 300 characters")
    norm_zone = (zone or "").strip() or "General"
    if len(norm_zone) > 100:
        raise HTTPException(status_code=422, detail="zone must be at most 100 characters")
    parsed_recorded_at = _parse_recorded_at(recorded_at)

    # Required precondition order (T-32): detector -> content-type -> size -> probe
    if detector is None or not bool(getattr(detector, "available", False)):
        raise HTTPException(status_code=503, detail="Detector is unavailable")

    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if not (content_type.startswith("video/") or content_type == "application/octet-stream"):
        raise HTTPException(status_code=415, detail="Unsupported media type; expected a video file")

    original_name = _sanitize_original_name(file.filename)
    ext = _safe_extension(original_name)
    job_id = secrets.token_hex(5)
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    saved_path = settings.uploads_dir / f"upload_{job_id}{ext}"

    max_bytes = int(settings.MAX_UPLOAD_MB) * 1024 * 1024
    loop = asyncio.get_running_loop()
    total_bytes = 0
    fh = None
    try:
        fh = await loop.run_in_executor(None, saved_path.open, "wb")
        while True:
            chunk = await file.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                await loop.run_in_executor(None, fh.close)
                fh = None
                saved_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"Video exceeds maximum upload size of {settings.MAX_UPLOAD_MB} MB",
                )
            await loop.run_in_executor(None, _write_chunk, fh, chunk)
        await loop.run_in_executor(None, fh.close)
        fh = None
    except HTTPException:
        raise
    except Exception:
        if fh is not None:
            await loop.run_in_executor(None, fh.close)
        saved_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    capture_factory = getattr(request.app.state, "capture_factory", None) or default_capture_factory
    is_readable = await loop.run_in_executor(None, _probe_video, capture_factory, str(saved_path))
    if not is_readable:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=415, detail="not a readable video")

    try:
        camera = Camera(
            name=norm_cam_name,
            location=norm_location,
            zone=norm_zone,
            stream_url=str(saved_path),
            status=CameraStatus.INACTIVE,
            is_virtual=True,
        )
        session.add(camera)
        await session.flush()

        job = VideoJob(
            job_id=job_id,
            camera_id=camera.id,
            status=JobStatus.QUEUED,
            recorded_at=parsed_recorded_at,
            original_name=original_name,
            total_frames=0,
            processed_frames=0,
            detection_count=0,
            progress_percent=0.0,
        )
        session.add(job)
        await session.commit()
    except Exception:
        await session.rollback()
        saved_path.unlink(missing_ok=True)
        raise

    job_runner: JobRunner = request.app.state.job_runner
    job_runner.submit(job_id)
    return UploadResponse(job_id=job_id, camera_id=camera.id)


@router.get("/jobs/{job_id}", response_model=JobOut)
async def get_upload_job(
    job_id: str,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> JobOut:
    """Return a single persisted VideoJob by job_id (404 for unknown or malformed IDs)."""
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    job = (
        await session.execute(select(VideoJob).where(VideoJob.job_id == job_id))
    ).scalar_one_or_none()
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobOut.model_validate(job)


@router.get("/jobs", response_model=JobListOut)
async def list_upload_jobs(
    session: Annotated[AsyncSession, Depends(get_session)],
) -> JobListOut:
    """Return up to 50 persisted VideoJobs ordered newest first."""
    rows = (
        await session.execute(select(VideoJob).order_by(VideoJob.id.desc()).limit(JOBS_LIST_LIMIT))
    ).scalars().all()
    return JobListOut(jobs=[JobOut.model_validate(job) for job in rows])
