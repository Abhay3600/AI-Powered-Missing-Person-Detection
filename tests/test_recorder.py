"""Tests for DetectionRecorder, snapshot persistence, throttling, and field mapping."""

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from app.config import Settings
from app.db import init_db, make_engine, make_session_factory
from app.models import Camera, Detection, Person, WatchlistStatus
from app.services.embedding_store import save_embedding
from app.services.gallery import Gallery, GalleryMatch
from app.services.interfaces import Box
from app.services.pipeline import FrameAnalysis, TrackObservation
from app.services.recorder import CameraContext, DetectionRecorder, write_snapshot
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from tests.stubs import StubFaceEngine, expected_similarity, make_face_image

FILENAME_RE = re.compile(r"^cam\d+_[0-9a-f]{8}\.jpg$")


def _make_obs(
    *,
    track_id: int = 1,
    box: Box | None = None,
    match: GalleryMatch | None = None,
    identity_changed: bool = False,
    is_first_emission: bool = False,
    crop: np.ndarray | None = None,
) -> TrackObservation:
    b = box or Box(x1=10.0, y1=20.0, x2=70.0, y2=120.0, conf=0.88)
    c = crop if crop is not None else np.zeros((100, 60, 3), dtype=np.uint8)
    return TrackObservation(
        track_id=track_id,
        box=b,
        detector_confidence=b.conf,
        match=match,
        match_similarity=match.similarity if match is not None else 0.0,
        embedded_this_frame=True,
        identity_changed=identity_changed,
        is_first_emission=is_first_emission,
        person_crop=c,
    )


def _make_analysis(obs: list[TrackObservation]) -> FrameAnalysis:
    return FrameAnalysis(
        frame_width=640,
        frame_height=480,
        observations=obs,
        raw_detection_count=len(obs),
        skipped_degenerate=0,
        detect_ms=1.0,
        embed_ms=1.0,
    )


@pytest.mark.asyncio
async def test_T14_snapshot_colours_are_not_swapped(settings: Settings) -> None:
    """A pure-red BGR crop (0, 0, 255) written as a snapshot reads back red."""
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            cam = Camera(name="RedCam")
            session.add(cam)
            await session.flush()
            cam_ctx = CameraContext.from_camera(cam)

            red_crop = np.zeros((80, 80, 3), dtype=np.uint8)
            red_crop[:, :, 2] = 255  # BGR pure red

            recorder = DetectionRecorder(settings)
            recorded = await recorder.record(
                session,
                cam_ctx,
                _make_analysis([_make_obs(crop=red_crop)]),
                datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc),  # noqa: UP017
            )
            await session.commit()

        snap_name = recorded[0].snapshot_path
        assert snap_name is not None
        assert FILENAME_RE.fullmatch(snap_name)
        raw = (settings.snapshots_dir / snap_name).read_bytes()
        decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        b, g, r = decoded[40, 40]
        assert int(r) > 200
        assert int(g) < 60
        assert int(b) < 60
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_snapshot_filename_pattern_and_db_stores_filename_only(settings: Settings) -> None:
    """DB stores only the filename (not an absolute path) and the file exists in data/snapshots."""
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            cam = Camera(name="NameCam")
            session.add(cam)
            await session.flush()
            cam_ctx = CameraContext.from_camera(cam)

            recorder = DetectionRecorder(settings)
            await recorder.record(
                session,
                cam_ctx,
                _make_analysis([_make_obs()]),
                datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc),  # noqa: UP017
            )
            await session.commit()

        async with sf() as session:
            row = (await session.execute(select(Detection))).scalar_one()
            assert row.snapshot_path is not None
            assert FILENAME_RE.fullmatch(row.snapshot_path)
            assert "/" not in row.snapshot_path and "\\" not in row.snapshot_path
            assert (settings.snapshots_dir / row.snapshot_path).is_file()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_snapshot_write_failure_keeps_detection_with_null_path(settings: Settings) -> None:
    """Snapshot write failure logs and stores the detection row with snapshot_path=None."""
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            cam = Camera(name="NoSnapCam")
            session.add(cam)
            await session.flush()
            cam_ctx = CameraContext.from_camera(cam)

            recorder = DetectionRecorder(
                settings,
                snapshot_writer=lambda _s, _cid, _crop: None,
            )
            recorded = await recorder.record(
                session,
                cam_ctx,
                _make_analysis([_make_obs()]),
                datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc),  # noqa: UP017
            )
            await session.commit()

        assert recorded[0].snapshot_path is None
        async with sf() as session:
            row = (await session.execute(select(Detection))).scalar_one()
            assert row.snapshot_path is None
    finally:
        await engine.dispose()


def test_snapshot_dir_with_non_ascii_name_works(tmp_path: Path) -> None:
    """write_snapshot succeeds even when snapshots_dir contains non-ASCII characters."""
    non_ascii_settings = Settings(_env_file=None, DATA_DIR=tmp_path / "données_日本語")
    crop = np.full((32, 32, 3), 120, dtype=np.uint8)
    filename = write_snapshot(non_ascii_settings, camera_id=5, crop_bgr=crop)
    assert filename is not None
    assert (non_ascii_settings.snapshots_dir / filename).is_file()


@pytest.mark.asyncio
async def test_throttle_uses_event_time_not_wall_clock(tmp_path: Path) -> None:
    """100 instant frames spaced 0.5 s apart with MIN_INTERVAL=1.0 write ~50 rows."""
    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        DETECTION_MIN_INTERVAL_SECONDS=1.0,
    )
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            cam = Camera(name="ThrottleCam")
            session.add(cam)
            await session.flush()
            cam_ctx = CameraContext.from_camera(cam)

            recorder = DetectionRecorder(
                settings,
                snapshot_writer=lambda _s, _cid, _crop: None,
            )
            start = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
            written_count = 0
            for idx in range(100):
                ts = start + timedelta(seconds=idx * 0.5)
                recs = await recorder.record(
                    session,
                    cam_ctx,
                    _make_analysis([_make_obs(track_id=1)]),
                    ts,
                )
                written_count += len(recs)
            await session.commit()

        assert written_count == 50
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_throttle_exceptions(tmp_path: Path) -> None:
    """First sighting, first emission, and identity change bypass the throttle interval."""
    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        DETECTION_MIN_INTERVAL_SECONDS=10.0,
    )
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            person = Person(name="Alice", watchlist_status=WatchlistStatus.MISSING)
            cam = Camera(name="ExcCam")
            session.add_all([person, cam])
            await session.flush()
            cam_ctx = CameraContext.from_camera(cam)
            recorder = DetectionRecorder(
                settings,
                snapshot_writer=lambda _s, _cid, _crop: None,
            )
            t0 = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
            match = GalleryMatch(person.id, "Alice", WatchlistStatus.MISSING, 0.9)

            assert len(await recorder.record(session, cam_ctx, _make_analysis([_make_obs(track_id=1)]), t0)) == 1
            assert len(await recorder.record(session, cam_ctx, _make_analysis([_make_obs(track_id=1)]), t0 + timedelta(seconds=0.1))) == 0
            assert len(await recorder.record(session, cam_ctx, _make_analysis([_make_obs(track_id=1, is_first_emission=True)]), t0 + timedelta(seconds=0.2))) == 1
            assert len(await recorder.record(session, cam_ctx, _make_analysis([_make_obs(track_id=1, match=match, identity_changed=True)]), t0 + timedelta(seconds=0.3))) == 1
            await session.commit()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_bookkeeping_is_pruned_after_300s_event_time(settings: Settings) -> None:
    """Throttle entries older than 300 s of event time are pruned."""
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            cam = Camera(name="PruneCam")
            session.add(cam)
            await session.flush()
            cam_ctx = CameraContext.from_camera(cam)
            recorder = DetectionRecorder(
                settings,
                snapshot_writer=lambda _s, _cid, _crop: None,
            )
            t0 = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
            await recorder.record(session, cam_ctx, _make_analysis([_make_obs(track_id=1)]), t0)
            assert recorder.tracked_throttle_count == 1

            await recorder.record(
                session,
                cam_ctx,
                _make_analysis([_make_obs(track_id=2)]),
                t0 + timedelta(seconds=301),
            )
            assert recorder.tracked_throttle_count == 1
            await session.commit()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_row_fields_for_matched_and_unmatched(settings: Settings) -> None:
    """Detection fields match T-17 across watchlist statuses, status none, and unknown faces."""
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    fe = StubFaceEngine()
    try:
        async with sf() as session:
            p_missing = Person(name="MissingP", watchlist_status=WatchlistStatus.MISSING)
            p_none = Person(name="NoneP", watchlist_status=WatchlistStatus.NONE)
            cam = Camera(name="FieldsCam")
            session.add_all([p_missing, p_none, cam])
            await session.flush()

            vec1 = fe.embed(make_face_image(identity=1, variant=0))
            vec2 = fe.embed(make_face_image(identity=2, variant=0))
            assert vec1 is not None and vec2 is not None
            save_embedding(settings, p_missing.id, vec1)
            save_embedding(settings, p_none.id, vec2)
            p_missing.embedding_path = f"data/embeddings/person_{p_missing.id}.npy"
            p_none.embedding_path = f"data/embeddings/person_{p_none.id}.npy"
            await session.commit()
            cam_ctx = CameraContext.from_camera(cam)
            missing_id = p_missing.id
            none_id = p_none.id

        gallery = Gallery(settings)
        await gallery.refresh(sf)
        probe_miss = fe.embed(make_face_image(identity=1, variant=50))
        probe_none = fe.embed(make_face_image(identity=2, variant=0))
        assert probe_miss is not None and probe_none is not None
        m_missing = gallery.match(probe_miss, 0.60)
        m_none = gallery.match(probe_none, 0.60)
        assert m_missing is not None and m_none is not None

        ts = datetime(2026, 12, 22, 11, 22, 33, tzinfo=timezone.utc)  # noqa: UP017
        box_a = Box(x1=5.0, y1=10.0, x2=55.0, y2=110.0, conf=0.91)
        async with sf() as session:
            recorder = DetectionRecorder(
                settings,
                snapshot_writer=lambda _s, _cid, _crop: None,
            )
            await recorder.record(
                session,
                cam_ctx,
                _make_analysis(
                    [
                        _make_obs(track_id=1, box=box_a, match=m_missing),
                        _make_obs(track_id=2, match=m_none),
                        _make_obs(track_id=3, match=None),
                    ]
                ),
                ts,
            )
            await session.commit()

        async with sf() as session:
            rows = (
                await session.execute(select(Detection).order_by(Detection.track_id.asc()))
            ).scalars().all()
            assert len(rows) == 3

            r1, r2, r3 = rows
            assert r1.person_id == missing_id
            assert abs(r1.match_similarity - expected_similarity(50)) < 1e-4
            assert r1.is_watchlist_hit is True
            assert (r1.bbox_x1, r1.bbox_y1, r1.bbox_x2, r1.bbox_y2) == (5.0, 10.0, 55.0, 110.0)
            assert abs(r1.detector_confidence - 0.91) < 1e-6
            assert r1.timestamp == ts

            assert r2.person_id == none_id
            assert r2.is_watchlist_hit is False

            assert r3.person_id is None
            assert r3.match_similarity == 0.0
            assert r3.is_watchlist_hit is False
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_flush_failure_cleans_up_snapshot_files(settings: Settings) -> None:
    """FK failure on flush deletes any snapshot files created for the failed frame."""
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            recorder = DetectionRecorder(settings)
            bad_cam = CameraContext(id=99999, name="Ghost")
            with pytest.raises(IntegrityError):
                await recorder.record(
                    session,
                    bad_cam,
                    _make_analysis([_make_obs()]),
                    datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc),  # noqa: UP017
                )
            await session.rollback()

        assert list(settings.snapshots_dir.glob("*.jpg")) == []
    finally:
        await engine.dispose()
