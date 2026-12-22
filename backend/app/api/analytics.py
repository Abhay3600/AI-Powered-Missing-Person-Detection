"""Analytics API endpoints: dashboard, detection timeline, watchlist activity, alerts, cameras."""

from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from loguru import logger
from sqlalchemy import case, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_now, get_session
from app.models import (
    Alert,
    AlertSeverity,
    Camera,
    CameraStatus,
    Detection,
    Person,
    WatchlistStatus,
)
from app.schemas import (
    AlertOut,
    CameraActivityOut,
    DashboardStatsOut,
    TimelineBucketOut,
    WatchlistActivityOut,
)

router = APIRouter(prefix="/analytics", tags=["analytics"])


def _local_day_start_utc(now_utc: datetime, tz_offset_minutes: int) -> datetime:
    """Compute UTC timestamp corresponding to midnight in the requested UTC offset."""
    offset = timedelta(minutes=tz_offset_minutes)
    local_now = now_utc.astimezone(timezone.utc) + offset  # noqa: UP017
    local_midnight = datetime(
        local_now.year,
        local_now.month,
        local_now.day,
        tzinfo=timezone.utc,  # noqa: UP017
    )
    return local_midnight - offset


def _alert_out(alert: Alert, person_name: str | None, camera_name: str | None) -> AlertOut:
    return AlertOut(
        id=alert.id,
        person_id=alert.person_id,
        person_name=person_name,
        camera_id=alert.camera_id,
        camera_name=camera_name,
        severity=alert.severity,
        title=alert.title,
        message=alert.message,
        snapshot_path=alert.snapshot_path,
        is_acknowledged=alert.is_acknowledged,
        acknowledged_at=alert.acknowledged_at,
        triggered_at=alert.triggered_at,
    )


@router.get("/dashboard", response_model=DashboardStatsOut)
async def get_dashboard_stats(
    session: Annotated[AsyncSession, Depends(get_session)],
    now: Annotated[datetime, Depends(get_now)],
    tz_offset_minutes: int = Query(default=0, ge=-840, le=840),
) -> DashboardStatsOut:
    """Return the 11 FR-AN-01 dashboard counters using 4 aggregated queries."""
    now_utc = now.astimezone(timezone.utc)  # noqa: UP017
    day_start_utc = _local_day_start_utc(now_utc, tz_offset_minutes)
    one_hour_ago = now_utc - timedelta(hours=1)

    person_row = (
        await session.execute(
            select(
                func.count(Person.id),
                func.coalesce(
                    func.sum(case((Person.watchlist_status != WatchlistStatus.NONE, 1), else_=0)),
                    0,
                ),
                func.coalesce(
                    func.sum(case((Person.watchlist_status == WatchlistStatus.MISSING, 1), else_=0)),
                    0,
                ),
                func.coalesce(
                    func.sum(case((Person.watchlist_status == WatchlistStatus.SUSPECT, 1), else_=0)),
                    0,
                ),
                func.coalesce(
                    func.sum(
                        case(
                            (Person.watchlist_status == WatchlistStatus.PERSON_OF_INTEREST, 1),
                            else_=0,
                        )
                    ),
                    0,
                ),
            ).where(Person.is_active.is_(True))
        )
    ).one()

    camera_row = (
        await session.execute(
            select(
                func.count(Camera.id),
                func.coalesce(
                    func.sum(case((Camera.status == CameraStatus.ACTIVE, 1), else_=0)),
                    0,
                ),
            ).where(Camera.is_virtual.is_(False))
        )
    ).one()

    alert_row = (
        await session.execute(
            select(
                func.coalesce(
                    func.sum(case((Alert.triggered_at >= day_start_utc, 1), else_=0)),
                    0,
                ),
                func.coalesce(
                    func.sum(case((Alert.is_acknowledged.is_(False), 1), else_=0)),
                    0,
                ),
            )
        )
    ).one()

    det_row = (
        await session.execute(
            select(
                func.coalesce(
                    func.sum(case((Detection.timestamp >= day_start_utc, 1), else_=0)),
                    0,
                ),
                func.coalesce(
                    func.sum(case((Detection.timestamp >= one_hour_ago, 1), else_=0)),
                    0,
                ),
            )
        )
    ).one()

    return DashboardStatsOut(
        total_persons=int(person_row[0] or 0),
        watchlisted_persons=int(person_row[1] or 0),
        missing_persons=int(person_row[2] or 0),
        suspects=int(person_row[3] or 0),
        persons_of_interest=int(person_row[4] or 0),
        total_cameras=int(camera_row[0] or 0),
        active_cameras=int(camera_row[1] or 0),
        alerts_today=int(alert_row[0] or 0),
        unacknowledged_alerts=int(alert_row[1] or 0),
        detections_today=int(det_row[0] or 0),
        detections_last_hour=int(det_row[1] or 0),
    )


@router.get("/detections/timeline", response_model=list[TimelineBucketOut])
async def get_detections_timeline(
    session: Annotated[AsyncSession, Depends(get_session)],
    now: Annotated[datetime, Depends(get_now)],
    hours: int = Query(default=24, ge=1, le=168),
    granularity: Literal["hour", "day"] = Query(default="hour"),
    tz_offset_minutes: int = Query(default=0, ge=-840, le=840),
) -> list[TimelineBucketOut]:
    """Return zero-filled ascending detection count buckets grouped in SQL."""
    now_utc = now.astimezone(timezone.utc)  # noqa: UP017

    if granularity == "hour":
        end_bucket = now_utc.replace(minute=0, second=0, microsecond=0)
        start_bucket = end_bucket - timedelta(hours=hours - 1)
        bucket_expr = func.strftime("%Y-%m-%d %H:00:00", Detection.timestamp)
        rows = (
            await session.execute(
                select(bucket_expr, func.count(Detection.id))
                .where(Detection.timestamp >= start_bucket, Detection.timestamp <= now_utc)
                .group_by(bucket_expr)
            )
        ).all()
        counts = {str(key): int(cnt) for key, cnt in rows if key is not None}

        result: list[TimelineBucketOut] = []
        for i in range(hours):
            bucket_dt = start_bucket + timedelta(hours=i)
            key = bucket_dt.strftime("%Y-%m-%d %H:00:00")
            result.append(TimelineBucketOut(bucket=bucket_dt, count=counts.get(key, 0)))
        return result

    window_start = now_utc - timedelta(hours=hours)
    first_day_start = _local_day_start_utc(window_start, tz_offset_minutes)
    last_day_start = _local_day_start_utc(now_utc, tz_offset_minutes)
    modifier = f"{tz_offset_minutes:+d} minutes"
    day_expr = func.strftime("%Y-%m-%d", Detection.timestamp, modifier)

    rows = (
        await session.execute(
            select(day_expr, func.count(Detection.id))
            .where(Detection.timestamp >= window_start, Detection.timestamp <= now_utc)
            .group_by(day_expr)
        )
    ).all()
    counts = {str(key): int(cnt) for key, cnt in rows if key is not None}

    offset = timedelta(minutes=tz_offset_minutes)
    result = []
    cursor = first_day_start
    while cursor <= last_day_start:
        local_date_key = (cursor + offset).date().isoformat()
        result.append(TimelineBucketOut(bucket=cursor, count=counts.get(local_date_key, 0)))
        cursor += timedelta(days=1)
    return result


@router.get("/watchlist/activity", response_model=list[WatchlistActivityOut])
async def get_watchlist_activity(
    session: Annotated[AsyncSession, Depends(get_session)],
    now: Annotated[datetime, Depends(get_now)],
    days: int = Query(default=7, ge=1, le=30),
) -> list[WatchlistActivityOut]:
    """Return one row per active watchlisted person with window count and all-time last sighting."""
    now_utc = now.astimezone(timezone.utc)  # noqa: UP017
    cutoff = now_utc - timedelta(days=days)

    counts_sq = (
        select(
            Detection.person_id.label("person_id"),
            func.count(Detection.id).label("cnt"),
        )
        .where(Detection.person_id.is_not(None), Detection.timestamp >= cutoff)
        .group_by(Detection.person_id)
        .subquery()
    )

    latest_sq = (
        select(
            Detection.person_id.label("person_id"),
            Detection.timestamp.label("last_seen"),
            Camera.name.label("last_camera"),
            func.row_number()
            .over(
                partition_by=Detection.person_id,
                order_by=(Detection.timestamp.desc(), Detection.id.desc()),
            )
            .label("rn"),
        )
        .join(Camera, Camera.id == Detection.camera_id)
        .where(Detection.person_id.is_not(None))
        .subquery()
    )

    det_count_expr = func.coalesce(counts_sq.c.cnt, 0).label("detection_count")
    stmt = (
        select(
            Person.id,
            Person.name,
            Person.watchlist_status,
            det_count_expr,
            latest_sq.c.last_seen,
            latest_sq.c.last_camera,
        )
        .outerjoin(counts_sq, counts_sq.c.person_id == Person.id)
        .outerjoin(latest_sq, (latest_sq.c.person_id == Person.id) & (latest_sq.c.rn == 1))
        .where(Person.is_active.is_(True), Person.watchlist_status != WatchlistStatus.NONE)
        .order_by(
            det_count_expr.desc(),
            latest_sq.c.last_seen.is_(None).asc(),
            latest_sq.c.last_seen.desc(),
            Person.name.asc(),
        )
    )
    rows = (await session.execute(stmt)).all()
    return [
        WatchlistActivityOut(
            person_id=int(pid),
            name=str(name),
            status=status,
            detection_count=int(cnt),
            last_seen=last_seen,
            last_camera=last_camera,
        )
        for pid, name, status, cnt, last_seen, last_camera in rows
    ]


@router.get("/alerts/recent", response_model=list[AlertOut])
async def get_recent_alerts(
    session: Annotated[AsyncSession, Depends(get_session)],
    limit: int = Query(default=20, ge=1, le=100),
    severity: Annotated[AlertSeverity | None, Query()] = None,
    unacknowledged_only: bool = Query(default=False),
) -> list[AlertOut]:
    """Return recent alerts newest-first with LEFT JOINed person and camera names."""
    stmt = (
        select(Alert, Person.name, Camera.name)
        .outerjoin(Person, Person.id == Alert.person_id)
        .outerjoin(Camera, Camera.id == Alert.camera_id)
    )
    if severity is not None:
        stmt = stmt.where(Alert.severity == severity)
    if unacknowledged_only:
        stmt = stmt.where(Alert.is_acknowledged.is_(False))
    stmt = stmt.order_by(Alert.triggered_at.desc(), Alert.id.desc()).limit(limit)

    rows = (await session.execute(stmt)).all()
    return [_alert_out(alert, person_name, camera_name) for alert, person_name, camera_name in rows]


@router.post("/alerts/{alert_id}/acknowledge", response_model=AlertOut)
async def acknowledge_alert(
    alert_id: int,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_session)],
    now: Annotated[datetime, Depends(get_now)],
) -> AlertOut:
    """Idempotently acknowledge an alert using a conditional UPDATE (FR-ALR-05, FR-SEC-06)."""
    now_utc = now.astimezone(timezone.utc)  # noqa: UP017
    result = await session.execute(
        update(Alert)
        .where(Alert.id == alert_id, Alert.is_acknowledged.is_(False))
        .values(is_acknowledged=True, acknowledged_at=now_utc)
    )
    await session.commit()

    row = (
        await session.execute(
            select(Alert, Person.name, Camera.name)
            .outerjoin(Person, Person.id == Alert.person_id)
            .outerjoin(Camera, Camera.id == Alert.camera_id)
            .where(Alert.id == alert_id)
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Alert not found")

    client_ip = request.client.host if request.client else "unknown"
    logger.info(
        "Alert {} acknowledged (updated={}, client_ip={})",
        alert_id,
        bool(result.rowcount),
        client_ip,
    )
    alert, person_name, camera_name = row
    return _alert_out(alert, person_name, camera_name)


@router.get("/cameras/activity-summary", response_model=list[CameraActivityOut])
async def get_camera_activity_summary(
    session: Annotated[AsyncSession, Depends(get_session)],
    now: Annotated[datetime, Depends(get_now)],
    hours: int = Query(default=24, ge=1, le=168),
    include_virtual: bool = Query(default=False),
) -> list[CameraActivityOut]:
    """Return per-camera detection and watchlist-hit counts within the requested window."""
    cutoff = now.astimezone(timezone.utc) - timedelta(hours=hours)  # noqa: UP017

    det_sq = (
        select(
            Detection.camera_id.label("camera_id"),
            func.count(Detection.id).label("detections"),
            func.coalesce(
                func.sum(case((Detection.is_watchlist_hit.is_(True), 1), else_=0)),
                0,
            ).label("watchlist_hits"),
        )
        .where(Detection.timestamp >= cutoff)
        .group_by(Detection.camera_id)
        .subquery()
    )

    det_expr = func.coalesce(det_sq.c.detections, 0).label("detections")
    hit_expr = func.coalesce(det_sq.c.watchlist_hits, 0).label("watchlist_hits")
    stmt = select(Camera, det_expr, hit_expr).outerjoin(det_sq, det_sq.c.camera_id == Camera.id)
    if not include_virtual:
        stmt = stmt.where(Camera.is_virtual.is_(False))
    stmt = stmt.order_by(det_expr.desc(), Camera.name.asc())

    rows = (await session.execute(stmt)).all()
    return [
        CameraActivityOut(
            camera_id=cam.id,
            name=cam.name,
            detections=int(detections),
            watchlist_hits=int(hits),
            status=cam.status,
            zone=cam.zone,
            location=cam.location,
        )
        for cam, detections, hits in rows
    ]
