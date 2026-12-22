"""Persons API endpoints (CRUD, face enrollment, and stored face image retrieval)."""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse
from loguru import logger
from pydantic import ValidationError
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_app_settings, get_face_engine, get_gallery, get_session
from app.config import Settings
from app.db import utcnow
from app.models import Camera, Detection, Person, TimelineEvent, WatchlistStatus
from app.schemas import (
    PersonCreateOut,
    PersonFields,
    PersonOut,
    PersonTimelineOut,
    PersonUpdate,
    SearchResultOut,
    TimelineEventOut,
)
from app.services.embedding_store import delete_embedding, save_embedding
from app.services.gallery import Gallery
from app.services.image_io import (
    decode_image,
    media_type_for_ext,
    read_upload_limited,
    write_bytes_atomic,
)
from app.services.interfaces import FaceEngine

router = APIRouter(prefix="/persons", tags=["persons"])

TIMELINE_EVENT_LIMIT = 500


def _coerce_utc(value: Any) -> datetime | None:
    """Ensure SQLite aggregate datetime values become timezone-aware UTC datetimes."""
    if value is None:
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))  # noqa: FURB162
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            return value.replace(tzinfo=timezone.utc)  # noqa: UP017
        return value.astimezone(timezone.utc)  # noqa: UP017
    return None


def _escape_like(value: str) -> str:
    """Escape SQL LIKE wildcard characters so user input matches literally."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _relative_data_path(settings: Settings, path: Path) -> str:
    """Convert a path inside settings.data_dir to a canonical data/... POSIX string."""
    rel = path.resolve().relative_to(settings.data_dir.resolve())
    return f"data/{rel.as_posix()}"


def _resolve_managed_path(settings: Settings, raw_path: str, allowed_root: Path) -> Path | None:
    """Resolve a stored path and ensure it resides strictly inside allowed_root."""
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = settings.data_dir.parent / candidate
    resolved = candidate.resolve()
    root_resolved = allowed_root.resolve()
    if not resolved.is_relative_to(root_resolved):
        return None
    return resolved


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Failed to remove file {}: {}", path, exc)


async def _get_active_person_or_404(session: AsyncSession, person_id: int) -> Person:
    stmt = select(Person).where(Person.id == person_id, Person.is_active.is_(True))
    person = (await session.execute(stmt)).scalar_one_or_none()
    if person is None:
        raise HTTPException(status_code=404, detail="Person not found")
    return person


@router.get("/", response_model=list[PersonOut])
async def list_persons(
    session: Annotated[AsyncSession, Depends(get_session)],
    watchlist: WatchlistStatus | None = None,
    search: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[PersonOut]:
    """List active persons with optional watchlist filter, literal search, and pagination."""
    stmt = select(Person).where(Person.is_active.is_(True))
    if watchlist is not None:
        stmt = stmt.where(Person.watchlist_status == watchlist)
    if search is not None and search.strip():
        pattern = f"%{_escape_like(search.strip())}%"
        stmt = stmt.where(
            or_(
                Person.name.ilike(pattern, escape="\\"),
                Person.alias.ilike(pattern, escape="\\"),
            )
        )
    stmt = stmt.order_by(Person.created_at.desc(), Person.id.desc()).limit(limit).offset(offset)
    rows = (await session.execute(stmt)).scalars().all()
    return [PersonOut.model_validate(row) for row in rows]


@router.post("/", response_model=PersonCreateOut, status_code=201)
async def create_person(
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    face_engine: Annotated[FaceEngine, Depends(get_face_engine)],
    gallery: Annotated[Gallery, Depends(get_gallery)],
    name: str = Form(...),
    alias: str | None = Form(default=None),
    age: int | None = Form(default=None),
    description: str | None = Form(default=None),
    watchlist_status: str = Form(default=WatchlistStatus.NONE.value),
    face_photo: Annotated[UploadFile | None, File()] = None,
) -> PersonCreateOut:
    """Create a person profile, optionally enrolling a face photo."""
    try:
        fields = PersonFields(
            name=name,
            alias=alias,
            age=age,
            description=description,
            watchlist_status=watchlist_status,
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.errors(include_url=False, include_context=False),
        ) from exc

    if face_photo is None:
        person = Person(
            name=fields.name,
            alias=fields.alias,
            age=fields.age,
            description=fields.description,
            watchlist_status=fields.watchlist_status,
        )
        session.add(person)
        await session.commit()
        await session.refresh(person)
        return PersonCreateOut.model_validate(person)

    max_bytes = settings.MAX_IMAGE_MB * 1024 * 1024
    raw_bytes = await read_upload_limited(face_photo, max_bytes)
    decoded = decode_image(raw_bytes)

    if not face_engine.available:
        raise HTTPException(status_code=503, detail="Face engine is unavailable")

    loop = asyncio.get_running_loop()
    vec = await loop.run_in_executor(None, face_engine.embed, decoded.array_bgr)

    if vec is None:
        person = Person(
            name=fields.name,
            alias=fields.alias,
            age=fields.age,
            description=fields.description,
            watchlist_status=fields.watchlist_status,
        )
        session.add(person)
        await session.commit()
        await session.refresh(person)
        base = PersonOut.model_validate(person)
        return PersonCreateOut(**base.model_dump(), warning="no_face_detected")

    person = Person(
        name=fields.name,
        alias=fields.alias,
        age=fields.age,
        description=fields.description,
        watchlist_status=fields.watchlist_status,
    )
    session.add(person)
    await session.flush()

    written_files: list[Path] = []
    try:
        img_target = settings.uploads_dir / f"person_{person.id}_face{decoded.ext}"
        await loop.run_in_executor(None, write_bytes_atomic, img_target, raw_bytes)
        written_files.append(img_target)

        emb_target = await loop.run_in_executor(None, save_embedding, settings, person.id, vec)
        written_files.append(emb_target)

        person.face_image_path = _relative_data_path(settings, img_target)
        person.embedding_path = _relative_data_path(settings, emb_target)
        await session.commit()
        await session.refresh(person)
    except Exception as exc:
        await session.rollback()
        for path in written_files:
            _safe_unlink(path)
        logger.exception("Failed to create person with face photo: {}", exc)
        raise HTTPException(status_code=500, detail="Failed to store face data") from exc

    gallery.invalidate()
    return PersonCreateOut.model_validate(person)


@router.post("/search/by-image", response_model=list[SearchResultOut])
async def search_persons_by_image(
    request: Request,
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    face_engine: Annotated[FaceEngine, Depends(get_face_engine)],
    gallery: Annotated[Gallery, Depends(get_gallery)],
    file: Annotated[UploadFile, File()],
    top_k: int = Query(default=5, ge=1, le=20),
) -> list[SearchResultOut]:
    """Rank active enrolled identities against an uploaded probe face photo."""
    max_bytes = settings.MAX_IMAGE_MB * 1024 * 1024
    raw_bytes = await read_upload_limited(file, max_bytes)
    decoded = decode_image(raw_bytes)

    if not face_engine.available:
        raise HTTPException(status_code=503, detail="Face engine is unavailable")

    loop = asyncio.get_running_loop()
    vec = await loop.run_in_executor(None, face_engine.embed, decoded.array_bgr)
    if vec is None:
        raise HTTPException(status_code=422, detail="No face detected in probe image")

    await gallery.ensure_fresh(
        request.app.state.session_factory,
        settings.GALLERY_REFRESH_SECONDS,
    )
    ranked = sorted(
        gallery.rank(vec, top_k=top_k),
        key=lambda item: (-item.similarity, item.person_id),
    )
    if not ranked:
        return []

    candidate_ids = [item.person_id for item in ranked]

    person_rows = (
        await session.execute(
            select(Person.id, Person.face_image_path).where(
                Person.id.in_(candidate_ids),
                Person.is_active.is_(True),
            )
        )
    ).all()
    active_face_images: dict[int, str | None] = {int(pid): path for pid, path in person_rows}
    active_ids = [pid for pid in candidate_ids if pid in active_face_images]
    if not active_ids:
        return []

    latest_det_subq = (
        select(
            Detection.person_id.label("person_id"),
            Detection.timestamp.label("last_seen"),
            Camera.name.label("last_camera_name"),
            func.row_number()
            .over(
                partition_by=Detection.person_id,
                order_by=(Detection.timestamp.desc(), Detection.id.desc()),
            )
            .label("rn"),
        )
        .join(Camera, Camera.id == Detection.camera_id)
        .where(Detection.person_id.in_(active_ids))
        .subquery()
    )
    latest_det_rows = (
        await session.execute(
            select(
                latest_det_subq.c.person_id,
                latest_det_subq.c.last_seen,
                latest_det_subq.c.last_camera_name,
            ).where(latest_det_subq.c.rn == 1)
        )
    ).all()
    latest_det_map: dict[int, tuple[datetime | None, str | None]] = {
        int(pid): (_coerce_utc(ts), cam_name) for pid, ts, cam_name in latest_det_rows
    }

    latest_snap_subq = (
        select(
            Detection.person_id.label("person_id"),
            Detection.snapshot_path.label("last_snapshot_path"),
            func.row_number()
            .over(
                partition_by=Detection.person_id,
                order_by=(Detection.timestamp.desc(), Detection.id.desc()),
            )
            .label("rn"),
        )
        .where(
            Detection.person_id.in_(active_ids),
            Detection.snapshot_path.is_not(None),
        )
        .subquery()
    )
    latest_snap_rows = (
        await session.execute(
            select(
                latest_snap_subq.c.person_id,
                latest_snap_subq.c.last_snapshot_path,
            ).where(latest_snap_subq.c.rn == 1)
        )
    ).all()
    latest_snap_map: dict[int, str | None] = {
        int(pid): snap_path for pid, snap_path in latest_snap_rows
    }

    results: list[SearchResultOut] = []
    for item in ranked:
        if item.person_id not in active_face_images:
            continue
        last_seen, last_camera_name = latest_det_map.get(item.person_id, (None, None))
        results.append(
            SearchResultOut(
                person_id=item.person_id,
                name=item.name,
                watchlist_status=item.watchlist_status,
                similarity=round(item.similarity, 4),
                is_match=item.similarity >= settings.FACE_SIMILARITY_THRESHOLD,
                last_camera_name=last_camera_name,
                last_seen=last_seen,
                face_image_path=active_face_images[item.person_id],
                last_snapshot_path=latest_snap_map.get(item.person_id),
            )
        )
    return results


@router.get("/{person_id}", response_model=PersonOut)
async def get_person(
    person_id: int,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> PersonOut:
    """Return an active person by ID, or 404 if missing or inactive."""
    person = await _get_active_person_or_404(session, person_id)
    return PersonOut.model_validate(person)


@router.put("/{person_id}", response_model=PersonOut)
async def update_person(
    person_id: int,
    payload: PersonUpdate,
    session: Annotated[AsyncSession, Depends(get_session)],
    gallery: Annotated[Gallery, Depends(get_gallery)],
) -> PersonOut:
    """Partially update an active person profile and invalidate gallery when needed."""
    person = await _get_active_person_or_404(session, person_id)
    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        return PersonOut.model_validate(person)

    for required_field in ("name", "watchlist_status"):
        if required_field in updates and updates[required_field] is None:
            raise HTTPException(status_code=422, detail=f"{required_field} cannot be null")

    for field, value in updates.items():
        setattr(person, field, value)

    person.updated_at = utcnow()
    await session.commit()
    await session.refresh(person)

    if "name" in updates or "watchlist_status" in updates:
        gallery.invalidate()

    return PersonOut.model_validate(person)


@router.delete("/{person_id}", status_code=204)
async def delete_person(
    person_id: int,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    gallery: Annotated[Gallery, Depends(get_gallery)],
) -> Response:
    """Soft-delete an active person, remove their embedding file, and invalidate the gallery."""
    person = await _get_active_person_or_404(session, person_id)
    old_emb_path = person.embedding_path

    person.is_active = False
    person.embedding_path = None
    person.updated_at = utcnow()
    await session.commit()

    if old_emb_path:
        resolved = _resolve_managed_path(settings, old_emb_path, settings.embeddings_dir)
        if resolved is not None:
            delete_embedding(resolved)

    gallery.invalidate()
    client_ip = request.client.host if request.client else "unknown"
    logger.info("Person {} soft-deleted (client_ip={})", person_id, client_ip)
    return Response(status_code=204)


@router.post("/{person_id}/enroll-face", response_model=PersonOut)
async def enroll_face(
    person_id: int,
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    face_engine: Annotated[FaceEngine, Depends(get_face_engine)],
    gallery: Annotated[Gallery, Depends(get_gallery)],
    face_photo: Annotated[UploadFile, File()],
) -> PersonOut:
    """Validate, embed, and atomically replace a person's face image and embedding."""
    person = await _get_active_person_or_404(session, person_id)

    max_bytes = settings.MAX_IMAGE_MB * 1024 * 1024
    raw_bytes = await read_upload_limited(face_photo, max_bytes)
    decoded = decode_image(raw_bytes)

    if not face_engine.available:
        raise HTTPException(status_code=503, detail="Face engine is unavailable")

    loop = asyncio.get_running_loop()
    vec = await loop.run_in_executor(None, face_engine.embed, decoded.array_bgr)
    if vec is None:
        raise HTTPException(status_code=422, detail="No face detected in image")

    old_image_rel = person.face_image_path
    new_img_target = settings.uploads_dir / f"person_{person.id}_face{decoded.ext}"
    new_image_rel = _relative_data_path(settings, new_img_target)

    await loop.run_in_executor(None, write_bytes_atomic, new_img_target, raw_bytes)
    emb_target = await loop.run_in_executor(None, save_embedding, settings, person.id, vec)

    person.face_image_path = new_image_rel
    person.embedding_path = _relative_data_path(settings, emb_target)
    person.updated_at = utcnow()
    await session.commit()
    await session.refresh(person)

    if old_image_rel and old_image_rel != new_image_rel:
        old_resolved = _resolve_managed_path(settings, old_image_rel, settings.uploads_dir)
        if old_resolved is not None:
            _safe_unlink(old_resolved)

    gallery.invalidate()
    return PersonOut.model_validate(person)


@router.get("/{person_id}/face-image")
async def get_person_face_image(
    person_id: int,
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> FileResponse:
    """Serve an active person's stored reference face image from data/uploads."""
    person = await _get_active_person_or_404(session, person_id)
    if not person.face_image_path:
        raise HTTPException(status_code=404, detail="Face image not found")

    resolved = _resolve_managed_path(settings, person.face_image_path, settings.uploads_dir)
    if resolved is None or not resolved.is_file():
        raise HTTPException(status_code=404, detail="Face image not found")

    return FileResponse(resolved, media_type=media_type_for_ext(resolved.suffix))


@router.get("/{person_id}/timeline", response_model=PersonTimelineOut)
async def get_person_timeline(
    person_id: int,
    session: Annotated[AsyncSession, Depends(get_session)],
    days: int | None = Query(default=None, ge=1, le=365),
) -> PersonTimelineOut:
    """Return aggregated movement timeline events for an active person."""
    person = await _get_active_person_or_404(session, person_id)

    filters = [TimelineEvent.person_id == person_id]
    if days is not None:
        cutoff = utcnow() - timedelta(days=days)
        filters.append(or_(TimelineEvent.exited_at.is_(None), TimelineEvent.exited_at >= cutoff))

    agg_row = (
        await session.execute(
            select(
                func.count(func.distinct(TimelineEvent.camera_id)),
                func.coalesce(
                    func.sum(func.coalesce(TimelineEvent.duration_seconds, 0.0)),
                    0.0,
                ),
                func.min(TimelineEvent.entered_at),
                func.max(func.coalesce(TimelineEvent.exited_at, TimelineEvent.entered_at)),
            ).where(*filters)
        )
    ).one()

    total_cameras = int(agg_row[0] or 0)
    total_duration_seconds = float(agg_row[1] or 0.0)
    first_seen = _coerce_utc(agg_row[2])
    last_seen = _coerce_utc(agg_row[3])

    event_rows = (
        await session.execute(
            select(
                TimelineEvent.id,
                TimelineEvent.camera_id,
                Camera.name,
                Camera.location,
                Camera.zone,
                TimelineEvent.entered_at,
                TimelineEvent.exited_at,
                TimelineEvent.duration_seconds,
                TimelineEvent.mean_similarity,
                TimelineEvent.snapshot_path,
            )
            .join(Camera, Camera.id == TimelineEvent.camera_id)
            .where(*filters)
            .order_by(TimelineEvent.entered_at.desc(), TimelineEvent.id.desc())
            .limit(TIMELINE_EVENT_LIMIT)
        )
    ).all()

    events = [
        TimelineEventOut(
            id=int(row[0]),
            camera_id=int(row[1]),
            camera_name=row[2],
            location=row[3],
            zone=row[4],
            entered_at=_coerce_utc(row[5]),
            exited_at=_coerce_utc(row[6]),
            duration_seconds=row[7],
            mean_similarity=float(row[8]),
            snapshot_path=row[9],
        )
        for row in reversed(event_rows)
    ]

    return PersonTimelineOut(
        person=PersonOut.model_validate(person),
        events=events,
        total_cameras=total_cameras,
        total_duration_seconds=total_duration_seconds,
        first_seen=first_seen,
        last_seen=last_seen,
    )
