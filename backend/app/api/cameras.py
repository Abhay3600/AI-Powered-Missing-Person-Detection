"""Cameras API endpoints (CRUD, stream control, stats, detections, and heatmap)."""

import re
from datetime import date as date_type
from datetime import timedelta
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_app_settings, get_session, get_stream_manager
from app.config import Settings
from app.db import utcnow
from app.models import (
    Alert,
    Camera,
    CameraStatus,
    Detection,
    HeatmapCell,
    Person,
    TimelineEvent,
)
from app.schemas import (
    CameraCreate,
    CameraOut,
    CameraStatsOut,
    CameraUpdate,
    DetectionOut,
    HeatmapPointOut,
)
from app.services.stream_manager import StreamManager, StreamOpenError

router = APIRouter(prefix="/cameras", tags=["cameras"])

CLEANUP_BATCH_SIZE = 500
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _normalize_stream_url(value: str | None) -> str | None:
    if value is None:
        return None
    trimmed = value.strip()
    return trimmed if trimmed else None


def _resolve_within(settings: Settings, raw_path: str, allowed_root: Path) -> Path | None:
    """Resolve raw_path and return it only if it sits strictly inside allowed_root."""
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        # Match bare snapshot filenames stored by the pipeline (e.g. cam1_ab12cd34.jpg)
        # or canonical data/... paths.
        if "/" not in raw_path and "\\" not in raw_path:
            candidate = allowed_root / candidate
        else:
            candidate = settings.data_dir.parent / candidate
    resolved = candidate.resolve()
    root_resolved = allowed_root.resolve()
    if not resolved.is_relative_to(root_resolved):
        return None
    return resolved


async def _get_camera_or_404(session: AsyncSession, camera_id: int) -> Camera:
    camera = await session.get(Camera, camera_id)
    if camera is None:
        raise HTTPException(status_code=404, detail="Camera not found")
    return camera


async def _collect_snapshot_paths_batched(
    session: AsyncSession,
    camera_id: int,
    batch_size: int = CLEANUP_BATCH_SIZE,
) -> set[str]:
    """Collect distinct snapshot paths for a camera via keyset-batched scans."""
    paths: set[str] = set()
    for model in (Detection, TimelineEvent):
        last_id = 0
        while True:
            stmt = (
                select(model.id, model.snapshot_path)
                .where(
                    model.camera_id == camera_id,
                    model.id > last_id,
                    model.snapshot_path.is_not(None),
                )
                .order_by(model.id.asc())
                .limit(batch_size)
            )
            rows = (await session.execute(stmt)).all()
            if not rows:
                break
            for row_id, snap_path in rows:
                last_id = int(row_id)
                if snap_path:
                    paths.add(str(snap_path))
            if len(rows) < batch_size:
                break
    return paths


async def _filter_unreferenced_by_alerts(
    session: AsyncSession,
    candidate_paths: set[str],
    batch_size: int = CLEANUP_BATCH_SIZE,
) -> list[str]:
    """Drop snapshot paths that are still referenced by any Alert row."""
    if not candidate_paths:
        return []
    ordered = list(candidate_paths)
    referenced: set[str] = set()
    for start in range(0, len(ordered), batch_size):
        chunk = ordered[start : start + batch_size]
        rows = (
            await session.execute(
                select(Alert.snapshot_path).where(Alert.snapshot_path.in_(chunk))
            )
        ).scalars().all()
        referenced.update(str(path) for path in rows if path)
    return [path for path in ordered if path not in referenced]


def _cleanup_deleted_camera_files(
    settings: Settings,
    snapshot_paths: list[str],
    virtual_video_path: str | None,
) -> None:
    """Best-effort deletion of camera snapshots and virtual upload video inside data dirs."""
    for raw_path in snapshot_paths:
        resolved = _resolve_within(settings, raw_path, settings.snapshots_dir)
        if resolved is None:
            continue
        try:
            resolved.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to delete snapshot {}: {}", resolved, exc)

    if virtual_video_path:
        resolved_video = _resolve_within(settings, virtual_video_path, settings.uploads_dir)
        if resolved_video is not None:
            try:
                resolved_video.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Failed to delete virtual upload {}: {}", resolved_video, exc)


@router.get("/", response_model=list[CameraOut])
async def list_cameras(
    session: Annotated[AsyncSession, Depends(get_session)],
    include_virtual: bool = False,
) -> list[CameraOut]:
    """List cameras ordered by ascending ID (virtual upload cameras hidden by default)."""
    stmt = select(Camera)
    if not include_virtual:
        stmt = stmt.where(Camera.is_virtual.is_(False))
    stmt = stmt.order_by(Camera.id.asc())
    rows = (await session.execute(stmt)).scalars().all()
    return [CameraOut.model_validate(row) for row in rows]


@router.post("/", response_model=CameraOut, status_code=201)
async def create_camera(
    payload: CameraCreate,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> CameraOut:
    """Register a new inactive, non-virtual camera."""
    camera = Camera(
        name=payload.name,
        location=payload.location,
        stream_url=_normalize_stream_url(payload.stream_url),
        latitude=payload.latitude,
        longitude=payload.longitude,
        zone=payload.zone,
        status=CameraStatus.INACTIVE,
        fps=payload.fps,
        resolution=payload.resolution,
        is_virtual=False,
    )
    session.add(camera)
    await session.commit()
    await session.refresh(camera)
    return CameraOut.model_validate(camera)


@router.get("/{camera_id}", response_model=CameraOut)
async def get_camera(
    camera_id: int,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> CameraOut:
    """Return a single camera by ID, or 404 if missing."""
    camera = await _get_camera_or_404(session, camera_id)
    return CameraOut.model_validate(camera)


@router.put("/{camera_id}", response_model=CameraOut)
async def update_camera(
    camera_id: int,
    payload: CameraUpdate,
    session: Annotated[AsyncSession, Depends(get_session)],
    stream_manager: Annotated[StreamManager, Depends(get_stream_manager)],
) -> CameraOut:
    """Partially update a camera; block stream_url changes while running (409)."""
    camera = await _get_camera_or_404(session, camera_id)
    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        return CameraOut.model_validate(camera)

    if "name" in updates and updates["name"] is None:
        raise HTTPException(status_code=422, detail="name cannot be null")

    if "stream_url" in updates:
        normalized_url = _normalize_stream_url(updates["stream_url"])
        if stream_manager.is_running(camera_id) and normalized_url != camera.stream_url:
            raise HTTPException(status_code=409, detail="stop the camera first")
        updates["stream_url"] = normalized_url

    for field, value in updates.items():
        setattr(camera, field, value)

    await session.commit()
    await session.refresh(camera)
    return CameraOut.model_validate(camera)


@router.delete("/{camera_id}", status_code=204)
async def delete_camera(
    camera_id: int,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    stream_manager: Annotated[StreamManager, Depends(get_stream_manager)],
) -> Response:
    """Stop the stream if running, delete camera + cascaded rows, and clean up unreferenced files."""
    camera = await _get_camera_or_404(session, camera_id)
    if stream_manager.is_running(camera_id):
        await stream_manager.stop(camera_id)
        camera = await _get_camera_or_404(session, camera_id)

    is_virtual = bool(camera.is_virtual)
    virtual_video_path = camera.stream_url if is_virtual else None

    candidate_snapshots = await _collect_snapshot_paths_batched(session, camera_id)
    snapshots_to_delete = await _filter_unreferenced_by_alerts(session, candidate_snapshots)

    await session.delete(camera)
    await session.commit()

    _cleanup_deleted_camera_files(settings, snapshots_to_delete, virtual_video_path)

    client_ip = request.client.host if request.client else "unknown"
    logger.info("Camera {} deleted (client_ip={})", camera_id, client_ip)
    return Response(status_code=204)


@router.post("/{camera_id}/start", response_model=CameraOut)
async def start_camera(
    camera_id: int,
    stream_manager: Annotated[StreamManager, Depends(get_stream_manager)],
) -> CameraOut:
    """Start processing frames for a camera stream."""
    try:
        camera = await stream_manager.start(camera_id)
    except StreamOpenError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return CameraOut.model_validate(camera)


@router.post("/{camera_id}/stop", response_model=CameraOut)
async def stop_camera(
    camera_id: int,
    stream_manager: Annotated[StreamManager, Depends(get_stream_manager)],
) -> CameraOut:
    """Stop a camera stream idempotently."""
    camera = await stream_manager.stop(camera_id)
    return CameraOut.model_validate(camera)


@router.get("/{camera_id}/stats", response_model=CameraStatsOut)
async def get_camera_stats(
    camera_id: int,
    session: Annotated[AsyncSession, Depends(get_session)],
    stream_manager: Annotated[StreamManager, Depends(get_stream_manager)],
) -> CameraStatsOut:
    """Return runtime processing stats for a camera (zeros when stopped)."""
    await _get_camera_or_404(session, camera_id)
    raw_stats = stream_manager.stats(camera_id)
    if raw_stats is None:
        return CameraStatsOut(camera_id=camera_id, running=False, fps=0.0, frame_count=0)
    return CameraStatsOut(
        camera_id=camera_id,
        running=True,
        fps=float(raw_stats.get("fps", 0.0)),
        frame_count=int(raw_stats.get("frame_count", 0)),
    )


@router.get("/{camera_id}/detections", response_model=list[DetectionOut])
async def get_camera_detections(
    camera_id: int,
    session: Annotated[AsyncSession, Depends(get_session)],
    hours: int = Query(default=24, ge=1, le=168),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[DetectionOut]:
    """Return recent detections for a camera ordered newest first with optional person_name."""
    await _get_camera_or_404(session, camera_id)
    cutoff = utcnow() - timedelta(hours=hours)

    stmt = (
        select(Detection, Person.name)
        .outerjoin(Person, Person.id == Detection.person_id)
        .where(Detection.camera_id == camera_id, Detection.timestamp >= cutoff)
        .order_by(Detection.timestamp.desc(), Detection.id.desc())
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()
    return [
        DetectionOut(
            id=det.id,
            person_id=det.person_id,
            camera_id=det.camera_id,
            track_id=det.track_id,
            timestamp=det.timestamp,
            bbox_x1=det.bbox_x1,
            bbox_y1=det.bbox_y1,
            bbox_x2=det.bbox_x2,
            bbox_y2=det.bbox_y2,
            detector_confidence=det.detector_confidence,
            match_similarity=det.match_similarity,
            snapshot_path=det.snapshot_path,
            is_watchlist_hit=det.is_watchlist_hit,
            person_name=person_name,
        )
        for det, person_name in rows
    ]


@router.get("/{camera_id}/heatmap", response_model=list[HeatmapPointOut])
async def get_camera_heatmap(
    camera_id: int,
    session: Annotated[AsyncSession, Depends(get_session)],
    date: str | None = Query(default=None),
) -> list[HeatmapPointOut]:
    """Return 20x10 heatmap cell counts for a camera on the requested UTC date."""
    await _get_camera_or_404(session, camera_id)
    if date is None:
        date_bucket = utcnow().date().isoformat()
    else:
        if not DATE_PATTERN.fullmatch(date):
            raise HTTPException(status_code=422, detail="date must use YYYY-MM-DD format")
        try:
            date_type.fromisoformat(date)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="date must be a valid calendar date") from exc
        date_bucket = date

    stmt = (
        select(HeatmapCell.grid_x, HeatmapCell.grid_y, HeatmapCell.count)
        .where(HeatmapCell.camera_id == camera_id, HeatmapCell.date_bucket == date_bucket)
        .order_by(HeatmapCell.grid_y.asc(), HeatmapCell.grid_x.asc())
    )
    rows = (await session.execute(stmt)).all()
    return [HeatmapPointOut(grid_x=int(gx), grid_y=int(gy), count=int(cnt)) for gx, gy, cnt in rows]
