"""Tests for Step 2 database layer and SQLAlchemy ORM models."""

from datetime import datetime, timedelta, timezone

import pytest
from app.db import Base, make_session_factory
from app.models import (
    Alert,
    AlertSeverity,
    Camera,
    CameraStatus,
    Detection,
    HeatmapCell,
    JobStatus,
    Person,
    TimelineEvent,
    VideoJob,
    WatchlistStatus,
)
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, StatementError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession


@pytest.mark.asyncio
async def test_T03_foreign_keys_on(db_session: AsyncSession) -> None:
    """Inserting a Detection with a non-existent camera_id raises IntegrityError."""
    detection = Detection(
        camera_id=99999,
        track_id=1,
        bbox_x1=10.0,
        bbox_y1=20.0,
        bbox_x2=110.0,
        bbox_y2=220.0,
        detector_confidence=0.92,
    )
    db_session.add(detection)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()


@pytest.mark.asyncio
async def test_wal_mode_enabled(db_session: AsyncSession) -> None:
    """SQLite engine configures WAL journal mode, foreign keys ON, and NORMAL sync."""
    journal_mode = (await db_session.execute(text("PRAGMA journal_mode"))).scalar_one()
    foreign_keys = (await db_session.execute(text("PRAGMA foreign_keys"))).scalar_one()
    synchronous = (await db_session.execute(text("PRAGMA synchronous"))).scalar_one()

    assert str(journal_mode).lower() == "wal"
    assert foreign_keys == 1
    assert synchronous == 1


@pytest.mark.asyncio
async def test_datetimes_roundtrip_timezone_aware(
    db_engine: AsyncEngine,
    db_session: AsyncSession,
) -> None:
    """UTCDateTime returns tzinfo=UTC on read and rejects naive datetimes."""
    camera = Camera(name="Gate Cam")
    db_session.add(camera)
    await db_session.flush()

    offset_tz = timezone(timedelta(hours=5, minutes=30))
    aware_local = datetime(2026, 12, 22, 14, 30, 0, tzinfo=offset_tz)
    expected_utc = datetime(2026, 12, 22, 9, 0, 0, tzinfo=timezone.utc)  # noqa: UP017

    det = Detection(
        camera_id=camera.id,
        track_id=1,
        timestamp=aware_local,
        bbox_x1=0.0,
        bbox_y1=0.0,
        bbox_x2=50.0,
        bbox_y2=100.0,
        detector_confidence=0.88,
    )
    db_session.add(det)
    await db_session.commit()

    fresh_factory = make_session_factory(db_engine)
    async with fresh_factory() as read_session:
        loaded_cam = (
            await read_session.execute(select(Camera).where(Camera.id == camera.id))
        ).scalar_one()
        loaded_det = (
            await read_session.execute(select(Detection).where(Detection.id == det.id))
        ).scalar_one()

        assert loaded_cam.created_at.tzinfo == timezone.utc  # noqa: UP017
        assert loaded_det.timestamp.tzinfo == timezone.utc  # noqa: UP017
        assert loaded_det.timestamp == expected_utc

    naive_det = Detection(
        camera_id=camera.id,
        track_id=2,
        timestamp=datetime(2026, 12, 22, 12, 0, 0),
        bbox_x1=0.0,
        bbox_y1=0.0,
        bbox_x2=10.0,
        bbox_y2=20.0,
        detector_confidence=0.75,
    )
    db_session.add(naive_det)
    with pytest.raises((ValueError, StatementError)):
        await db_session.commit()
    await db_session.rollback()


@pytest.mark.asyncio
async def test_camera_delete_cascades_children(
    db_engine: AsyncEngine,
    db_session: AsyncSession,
) -> None:
    """Deleting a Camera removes its detections, timeline events, heatmap cells, and video jobs."""
    person = Person(name="John Doe", watchlist_status=WatchlistStatus.MISSING)
    camera = Camera(name="Lobby Cam")
    db_session.add_all([person, camera])
    await db_session.flush()

    db_session.add_all(
        [
            Detection(
                person_id=person.id,
                camera_id=camera.id,
                track_id=1,
                bbox_x1=1.0,
                bbox_y1=2.0,
                bbox_x2=3.0,
                bbox_y2=4.0,
                detector_confidence=0.9,
                match_similarity=0.82,
            ),
            TimelineEvent(
                person_id=person.id,
                camera_id=camera.id,
                mean_similarity=0.82,
            ),
            HeatmapCell(
                camera_id=camera.id,
                grid_x=2,
                grid_y=3,
                date_bucket="2026-12-22",
                count=5,
            ),
            VideoJob(
                job_id="0123456789",
                camera_id=camera.id,
                status=JobStatus.COMPLETED,
            ),
        ]
    )
    await db_session.commit()

    fresh_factory = make_session_factory(db_engine)
    async with fresh_factory() as delete_session:
        cam_to_delete = await delete_session.get(Camera, camera.id)
        assert cam_to_delete is not None
        await delete_session.delete(cam_to_delete)
        await delete_session.commit()

    async with fresh_factory() as verify_session:
        assert (await verify_session.execute(select(Detection))).scalars().all() == []
        assert (await verify_session.execute(select(TimelineEvent))).scalars().all() == []
        assert (await verify_session.execute(select(HeatmapCell))).scalars().all() == []
        assert (await verify_session.execute(select(VideoJob))).scalars().all() == []
        assert await verify_session.get(Person, person.id) is not None


@pytest.mark.asyncio
async def test_person_delete_sets_null(
    db_engine: AsyncEngine,
    db_session: AsyncSession,
) -> None:
    """Deleting a Person nulls Detection.person_id and Alert.person_id and cascades TimelineEvents."""
    person = Person(name="Jane Suspect", watchlist_status=WatchlistStatus.SUSPECT)
    camera = Camera(name="North Cam")
    db_session.add_all([person, camera])
    await db_session.flush()

    det = Detection(
        person_id=person.id,
        camera_id=camera.id,
        track_id=7,
        bbox_x1=10.0,
        bbox_y1=10.0,
        bbox_x2=50.0,
        bbox_y2=90.0,
        detector_confidence=0.95,
        match_similarity=0.81,
        is_watchlist_hit=True,
    )
    alert = Alert(
        person_id=person.id,
        camera_id=camera.id,
        severity=AlertSeverity.CRITICAL,
        title="Watchlist Match: Jane Suspect",
        message="SUSPECT - Jane Suspect detected at North Cam",
    )
    timeline = TimelineEvent(
        person_id=person.id,
        camera_id=camera.id,
        mean_similarity=0.81,
    )
    db_session.add_all([det, alert, timeline])
    await db_session.commit()

    fresh_factory = make_session_factory(db_engine)
    async with fresh_factory() as delete_session:
        target_person = await delete_session.get(Person, person.id)
        assert target_person is not None
        await delete_session.delete(target_person)
        await delete_session.commit()

    async with fresh_factory() as verify_session:
        loaded_det = await verify_session.get(Detection, det.id)
        loaded_alert = await verify_session.get(Alert, alert.id)
        loaded_timeline = (await verify_session.execute(select(TimelineEvent))).scalars().all()

        assert loaded_det is not None
        assert loaded_det.person_id is None
        assert loaded_alert is not None
        assert loaded_alert.person_id is None
        assert loaded_timeline == []


@pytest.mark.asyncio
async def test_camera_delete_sets_null_on_alerts(
    db_engine: AsyncEngine,
    db_session: AsyncSession,
) -> None:
    """Deleting a Camera sets Alert.camera_id to NULL while keeping the Alert."""
    person = Person(name="Watch Person", watchlist_status=WatchlistStatus.MISSING)
    camera = Camera(name="East Entry")
    db_session.add_all([person, camera])
    await db_session.flush()

    alert = Alert(
        person_id=person.id,
        camera_id=camera.id,
        severity=AlertSeverity.HIGH,
        title="Watchlist Match: Watch Person",
        message="MISSING - Watch Person detected at East Entry",
    )
    db_session.add(alert)
    await db_session.commit()

    fresh_factory = make_session_factory(db_engine)
    async with fresh_factory() as delete_session:
        target_camera = await delete_session.get(Camera, camera.id)
        assert target_camera is not None
        await delete_session.delete(target_camera)
        await delete_session.commit()

    async with fresh_factory() as verify_session:
        loaded_alert = await verify_session.get(Alert, alert.id)
        assert loaded_alert is not None
        assert loaded_alert.camera_id is None
        assert loaded_alert.person_id == person.id


@pytest.mark.asyncio
async def test_heatmap_unique_constraint(db_session: AsyncSession) -> None:
    """Duplicate (camera_id, grid_x, grid_y, date_bucket) raises IntegrityError."""
    camera = Camera(name="Plaza Cam")
    db_session.add(camera)
    await db_session.flush()

    cell_one = HeatmapCell(
        camera_id=camera.id,
        grid_x=0,
        grid_y=0,
        date_bucket="2026-12-22",
        count=1,
    )
    db_session.add(cell_one)
    await db_session.commit()

    cell_dup = HeatmapCell(
        camera_id=camera.id,
        grid_x=0,
        grid_y=0,
        date_bucket="2026-12-22",
        count=2,
    )
    db_session.add(cell_dup)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()


@pytest.mark.asyncio
async def test_defaults(db_session: AsyncSession) -> None:
    """Default values on Person, Camera, and Alert match SRS section 5."""
    person = Person(name="Alice")
    camera = Camera(name="Camera 1")
    alert = Alert(title="Test Alert", message="Test message")

    db_session.add_all([person, camera, alert])
    await db_session.commit()

    assert person.watchlist_status == WatchlistStatus.NONE
    assert person.watchlist_status == "none"
    assert person.is_active is True

    assert camera.status == CameraStatus.INACTIVE
    assert camera.status == "inactive"
    assert camera.fps == 25.0
    assert camera.resolution == "1920x1080"
    assert camera.is_virtual is False

    assert alert.severity == AlertSeverity.MEDIUM
    assert alert.severity == "medium"
    assert alert.is_acknowledged is False


@pytest.mark.asyncio
async def test_validation_ranges(db_session: AsyncSession) -> None:
    """Out-of-range age and latitude/longitude are rejected by validators and DB checks."""
    with pytest.raises(ValueError):
        Person(name="Too Old", age=121)

    with pytest.raises(ValueError):
        Person(name="Negative Age", age=-1)

    with pytest.raises(ValueError):
        Person(name="   ")

    with pytest.raises(ValueError):
        Camera(name="Bad Lat", latitude=91.0)

    with pytest.raises(ValueError):
        Camera(name="Bad Lon", longitude=-181.0)

    with pytest.raises(IntegrityError):
        await db_session.execute(
            text("INSERT INTO persons (name, watchlist_status, is_active, age, created_at, updated_at) "
                 "VALUES ('Raw Bad Age', 'none', 1, 121, '2026-12-22 00:00:00', '2026-12-22 00:00:00')")
        )
    await db_session.rollback()

    with pytest.raises(IntegrityError):
        await db_session.execute(
            text("INSERT INTO cameras (name, status, fps, resolution, is_virtual, latitude, created_at) "
                 "VALUES ('Raw Bad Lat', 'inactive', 25.0, '1920x1080', 0, 91.0, '2026-12-22 00:00:00')")
        )
    await db_session.rollback()


def test_no_banned_columns() -> None:
    """Detection omits banned/prototype columns and Base excludes system_logs."""
    detection_cols = set(Detection.__table__.columns.keys())
    assert "detector_confidence" in detection_cols
    assert "match_similarity" in detection_cols
    for banned in ("face_embedding", "embedding", "face_confidence", "reid_confidence", "metadata_json"):
        assert banned not in detection_cols

    for table in Base.metadata.tables.values():
        assert "metadata_json" not in table.columns

    expected_tables = {
        "persons",
        "cameras",
        "detections",
        "timeline_events",
        "alerts",
        "heatmap_cells",
        "video_jobs",
    }
    assert set(Base.metadata.tables.keys()) == expected_tables
    assert "system_logs" not in Base.metadata.tables
