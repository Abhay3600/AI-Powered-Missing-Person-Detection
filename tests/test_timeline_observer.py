"""Tests for TimelineObserver (FR-TL-01..05, T-21, T-22)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from app.config import Settings
from app.db import init_db, make_engine, make_session_factory
from app.models import Camera, Person, TimelineEvent, WatchlistStatus
from app.services.gallery import Gallery, GalleryMatch
from app.services.interfaces import Box
from app.services.pipeline import FrameAnalysis, FramePipeline, TrackObservation
from app.services.recorder import CameraContext, DetectionRecorder, RecordedDetection
from app.services.timeline import TimelineObserver
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy import select

from tests.stubs import StubDetector, StubFaceEngine

BASE_TS = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)  # noqa: UP017


def _rec(
    det_id: int,
    track_id: int,
    ts: datetime,
    person: tuple[int, str, WatchlistStatus, float] | None,
    snap: str | None = None,
) -> RecordedDetection:
    match = (
        GalleryMatch(person[0], person[1], person[2], person[3]) if person is not None else None
    )
    obs = TrackObservation(
        track_id=track_id,
        box=Box(10, 10, 60, 120, 0.9),
        detector_confidence=0.9,
        match=match,
        match_similarity=person[3] if person is not None else 0.0,
        embedded_this_frame=False,
        identity_changed=False,
        is_first_emission=False,
        person_crop=np.zeros((20, 20, 3), dtype=np.uint8),
    )
    return RecordedDetection(
        detection_id=det_id,
        track_id=track_id,
        timestamp=ts,
        observation=obs,
        snapshot_path=snap,
    )


def _analysis(width: int = 640, height: int = 360) -> FrameAnalysis:
    return FrameAnalysis(
        frame_width=width,
        frame_height=height,
        observations=[],
        raw_detection_count=0,
        skipped_degenerate=0,
        detect_ms=0.0,
        embed_ms=0.0,
    )


async def _seed_db(tmp_path: Path):
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", TIMELINE_GAP_SECONDS=30)
    settings.db_dir.mkdir(parents=True, exist_ok=True)
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    async with sf() as session:
        c1 = Camera(name="Cam 1", location="Lobby", zone="Entry")
        c2 = Camera(name="Cam 2", location="Hall", zone="North")
        p1 = Person(name="Alice", watchlist_status=WatchlistStatus.MISSING)
        p2 = Person(name="Bob", watchlist_status=WatchlistStatus.NONE)
        session.add_all([c1, c2, p1, p2])
        await session.commit()
        ids = (c1.id, c2.id, p1.id, p2.id)
    return settings, engine, sf, ids


@pytest.mark.asyncio
async def test_T21_opens_extends_closes(tmp_path: Path) -> None:
    """Matches at t=0,1,2 open/extend one row; silence >= 30s closes it; later match opens 2nd."""
    settings, engine, sf, (c1, _c2, p1, _p2) = await _seed_db(tmp_path)
    try:
        cam = CameraContext(id=c1, name="Cam 1")
        obs = TimelineObserver(settings, sf)

        for i, sim, snap in ((0, 0.70, "s0.jpg"), (1, 0.80, "s1.jpg"), (2, 0.90, "s2.jpg")):
            ts = BASE_TS + timedelta(seconds=i)
            async with sf() as session:
                await obs.on_recorded(
                    session,
                    cam,
                    [_rec(i + 1, 1, ts, (p1, "Alice", WatchlistStatus.MISSING, sim), snap)],
                    _analysis(),
                    ts,
                )
                await session.commit()

        async with sf() as session:
            rows = (await session.execute(select(TimelineEvent))).scalars().all()
        assert len(rows) == 1
        assert rows[0].exited_at is None
        assert rows[0].snapshot_path == "s2.jpg"
        assert rows[0].mean_similarity == pytest.approx(0.80, abs=1e-6)

        await obs.on_tick(cam, sf, BASE_TS + timedelta(seconds=32))
        async with sf() as session:
            rows = (await session.execute(select(TimelineEvent).order_by(TimelineEvent.id))).scalars().all()
        assert rows[0].exited_at == BASE_TS + timedelta(seconds=2)
        assert rows[0].duration_seconds == pytest.approx(2.0)
        assert rows[0].mean_similarity == pytest.approx(0.80, abs=1e-6)

        later = BASE_TS + timedelta(seconds=40)
        async with sf() as session:
            await obs.on_recorded(
                session,
                cam,
                [_rec(4, 2, later, (p1, "Alice", WatchlistStatus.MISSING, 0.75), "s3.jpg")],
                _analysis(),
                later,
            )
            await session.commit()

        async with sf() as session:
            rows = (await session.execute(select(TimelineEvent).order_by(TimelineEvent.id))).scalars().all()
        assert len(rows) == 2
        assert rows[1].entered_at == later
        assert rows[1].exited_at is None
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_gap_boundary(tmp_path: Path) -> None:
    """29.9s keeps interval open; exactly 30.0s closes it."""
    settings, engine, sf, (c1, _c2, p1, _p2) = await _seed_db(tmp_path)
    try:
        cam = CameraContext(id=c1, name="Cam 1")
        obs = TimelineObserver(settings, sf)
        async with sf() as session:
            await obs.on_recorded(
                session,
                cam,
                [_rec(1, 1, BASE_TS, (p1, "Alice", WatchlistStatus.MISSING, 0.8))],
                _analysis(),
                BASE_TS,
            )
            await session.commit()

        await obs.on_tick(cam, sf, BASE_TS + timedelta(seconds=29.9))
        async with sf() as session:
            assert (await session.execute(select(TimelineEvent))).scalar_one().exited_at is None

        await obs.on_tick(cam, sf, BASE_TS + timedelta(seconds=30.0))
        async with sf() as session:
            row = (await session.execute(select(TimelineEvent))).scalar_one()
        assert row.exited_at == BASE_TS
        assert row.duration_seconds == 0.0
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_unmatched_none_status_two_tracks_and_two_people(tmp_path: Path) -> None:
    """Unmatched skipped; status=none included; 2 tracks share 1 interval; 2 people get 2."""
    settings, engine, sf, (c1, _c2, p1, p2) = await _seed_db(tmp_path)
    try:
        cam = CameraContext(id=c1, name="Cam 1")
        obs = TimelineObserver(settings, sf)
        async with sf() as session:
            await obs.on_recorded(
                session,
                cam,
                [
                    _rec(1, 1, BASE_TS, None),
                    _rec(2, 2, BASE_TS, (p1, "Alice", WatchlistStatus.MISSING, 0.7), "a.jpg"),
                    _rec(3, 3, BASE_TS, (p1, "Alice", WatchlistStatus.MISSING, 0.9), "b.jpg"),
                    _rec(4, 4, BASE_TS, (p2, "Bob", WatchlistStatus.NONE, 0.8), "bob.jpg"),
                ],
                _analysis(),
                BASE_TS,
            )
            await session.commit()

        async with sf() as session:
            rows = (
                await session.execute(select(TimelineEvent).order_by(TimelineEvent.person_id))
            ).scalars().all()
        assert [r.person_id for r in rows] == [p1, p2]
        assert rows[0].mean_similarity == pytest.approx(0.8)
        assert rows[0].snapshot_path == "b.jpg"
        assert rows[1].snapshot_path == "bob.jpg"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_tick_sweep_on_empty_frames_and_no_session_when_not_due(tmp_path: Path) -> None:
    """process_frame ticks even with zero observations; non-due tick opens no DB session."""
    settings, engine, sf, (c1, _c2, p1, _p2) = await _seed_db(tmp_path)
    try:
        cam = CameraContext(id=c1, name="Cam 1")
        tl = TimelineObserver(settings, sf)
        recorder = DetectionRecorder(settings, observers=[tl])
        gallery = Gallery(settings)
        pipeline = FramePipeline(
            settings=settings,
            detector=StubDetector(script=[[]]),
            face_engine=StubFaceEngine(),
            gallery=gallery,
            session_factory=sf,
            recorder=recorder,
            camera=cam,
        )

        async with sf() as session:
            await tl.on_recorded(
                session,
                cam,
                [_rec(1, 1, BASE_TS, (p1, "Alice", WatchlistStatus.MISSING, 0.8))],
                _analysis(),
                BASE_TS,
            )
            await session.commit()

        session_opens = 0

        def _spy_sf():
            nonlocal session_opens
            session_opens += 1
            return sf()

        await tl.on_tick(cam, _spy_sf, BASE_TS + timedelta(seconds=10))  # type: ignore[arg-type]
        assert session_opens == 0

        # Empty-observation frame via process_frame at t=35s closes the open interval
        await pipeline.process_frame(
            np.zeros((100, 100, 3), dtype=np.uint8),
            BASE_TS + timedelta(seconds=35),
        )
        async with sf() as session:
            row = (await session.execute(select(TimelineEvent))).scalar_one()
        assert row.exited_at == BASE_TS
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_T22_stop_closes_all_and_is_idempotent(tmp_path: Path) -> None:
    """on_stream_stop closes all open intervals using last_seen and is a no-op on repeat call."""
    settings, engine, sf, (c1, _c2, p1, p2) = await _seed_db(tmp_path)
    try:
        cam = CameraContext(id=c1, name="Cam 1")
        obs = TimelineObserver(settings, sf)
        async with sf() as session:
            await obs.on_recorded(
                session,
                cam,
                [
                    _rec(1, 1, BASE_TS, (p1, "Alice", WatchlistStatus.MISSING, 0.8)),
                    _rec(2, 2, BASE_TS + timedelta(seconds=5), (p2, "Bob", WatchlistStatus.NONE, 0.7)),
                ],
                _analysis(),
                BASE_TS,
            )
            await session.commit()

        await obs.on_stream_stop(cam, sf, BASE_TS + timedelta(seconds=100))
        session_opens = 0

        def _spy_sf() -> Any:
            nonlocal session_opens
            session_opens += 1
            return sf()

        await obs.on_stream_stop(cam, _spy_sf, BASE_TS + timedelta(seconds=200))  # type: ignore[arg-type]
        assert session_opens == 0

        async with sf() as session:
            rows = (
                await session.execute(select(TimelineEvent).order_by(TimelineEvent.person_id))
            ).scalars().all()
        assert rows[0].exited_at == BASE_TS
        assert rows[1].exited_at == BASE_TS + timedelta(seconds=5)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_same_person_on_two_cameras_gets_separate_events(tmp_path: Path) -> None:
    """Separate observer instances per camera keep independent events for the same person."""
    settings, engine, sf, (c1, c2, p1, _p2) = await _seed_db(tmp_path)
    try:
        obs1 = TimelineObserver(settings, sf)
        obs2 = TimelineObserver(settings, sf)
        async with sf() as session:
            await obs1.on_recorded(
                session,
                CameraContext(id=c1, name="Cam 1"),
                [_rec(1, 1, BASE_TS, (p1, "Alice", WatchlistStatus.MISSING, 0.8))],
                _analysis(),
                BASE_TS,
            )
            await obs2.on_recorded(
                session,
                CameraContext(id=c2, name="Cam 2"),
                [_rec(2, 1, BASE_TS, (p1, "Alice", WatchlistStatus.MISSING, 0.85))],
                _analysis(),
                BASE_TS,
            )
            await session.commit()

        async with sf() as session:
            rows = (
                await session.execute(select(TimelineEvent).order_by(TimelineEvent.camera_id))
            ).scalars().all()
        assert [r.camera_id for r in rows] == [c1, c2]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_timeline_api_reflects_events(
    app: FastAPI,
    client: AsyncClient,
    settings: Settings,
) -> None:
    """GET /persons/{id}/timeline reflects events written by TimelineObserver."""
    sf = app.state.session_factory
    async with sf() as session:
        cam = Camera(name="LobbyCam", location="Main", zone="Entry")
        person = Person(name="Eve", watchlist_status=WatchlistStatus.NONE)
        session.add_all([cam, person])
        await session.commit()
        cid, pid = cam.id, person.id

    ctx = CameraContext(id=cid, name="LobbyCam", location="Main", zone="Entry")
    obs = TimelineObserver(settings, sf)
    async with sf() as session:
        await obs.on_recorded(
            session,
            ctx,
            [_rec(1, 1, BASE_TS, (pid, "Eve", WatchlistStatus.NONE, 0.82), "e1.jpg")],
            _analysis(),
            BASE_TS,
        )
        await obs.on_recorded(
            session,
            ctx,
            [_rec(2, 1, BASE_TS + timedelta(seconds=10), (pid, "Eve", WatchlistStatus.NONE, 0.88), "e2.jpg")],
            _analysis(),
            BASE_TS + timedelta(seconds=10),
        )
        await session.commit()
    await obs.on_stream_stop(ctx, sf, BASE_TS + timedelta(seconds=12))

    resp = await client.get(f"/api/v1/persons/{pid}/timeline")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_cameras"] == 1
    assert body["total_duration_seconds"] == pytest.approx(10.0)
    assert len(body["events"]) == 1
    assert body["first_seen"] == "2026-12-22T10:00:00Z"
    assert body["last_seen"] == "2026-12-22T10:00:10Z"
