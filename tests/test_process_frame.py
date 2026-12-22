"""Integration tests for FramePipeline.process_frame, observers, rollback, and cleanup."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from app.config import Settings
from app.db import init_db, make_engine, make_session_factory
from app.models import Camera, Detection
from app.services.gallery import Gallery
from app.services.interfaces import Box
from app.services.pipeline import FrameAnalysis, FramePipeline
from app.services.recorder import (
    CameraContext,
    DetectionRecorder,
    PostCommitAction,
    RecordedDetection,
)
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from tests.stubs import StubDetector, StubFaceEngine, frame_with_people


def _box(x1: float, y1: float, x2: float, y2: float, conf: float = 0.9) -> Box:
    return Box(x1=x1, y1=y1, x2=x2, y2=y2, conf=conf)


class _RecordingObserver:
    def __init__(
        self,
        name: str,
        events: list[str],
        *,
        fail: bool = False,
        post_action_fail: bool = False,
    ) -> None:
        self.name = name
        self.events = events
        self.fail = fail
        self.post_action_fail = post_action_fail
        self.seen_detection_ids: list[int] = []

    async def on_recorded(
        self,
        session: AsyncSession,
        camera: CameraContext,
        recorded: list[RecordedDetection],
        analysis: FrameAnalysis,
        timestamp: datetime,
    ) -> list[PostCommitAction]:
        _ = (camera, analysis, timestamp)
        self.events.append(f"on_recorded:{self.name}")
        ids = [r.detection_id for r in recorded]
        rows = (
            await session.execute(select(Detection.id).where(Detection.id.in_(ids)))
        ).scalars().all()
        self.seen_detection_ids = list(rows)
        if self.fail:
            raise RuntimeError(f"observer {self.name} boom")

        async def _post() -> None:
            self.events.append(f"post:{self.name}")
            if self.post_action_fail:
                raise RuntimeError(f"post {self.name} boom")

        return [_post]


@pytest.mark.asyncio
async def test_T16_confirmed_tracks_only(tmp_path: Path) -> None:
    """2 boxes for 6 frames with min_hits=3 and MIN_INTERVAL=0 produce 8 rows (frames 3..6)."""
    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        DETECTION_MIN_INTERVAL_SECONDS=0.0,
        TRACK_MIN_HITS=3,
    )
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            cam = Camera(name="T16Cam")
            session.add(cam)
            await session.commit()
            cam_ctx = CameraContext.from_camera(cam)

        b1 = _box(10, 10, 60, 110)
        b2 = _box(120, 10, 170, 110)
        pipe = FramePipeline(
            settings=settings,
            detector=StubDetector(script=[[b1, b2]] * 6),
            face_engine=StubFaceEngine(),
            gallery=Gallery(settings),
            session_factory=sf,
            recorder=DetectionRecorder(settings),
            camera=cam_ctx,
        )
        t0 = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
        frame = frame_with_people(220, 200, [(b1, 0, 0), (b2, 0, 0)])

        counts = []
        for idx in range(6):
            res = await pipe.process_frame(frame, t0 + timedelta(seconds=idx))
            counts.append(len(res.recorded))

        assert counts == [0, 0, 2, 2, 2, 2]
        async with sf() as session:
            rows = (await session.execute(select(Detection))).scalars().all()
            assert len(rows) == 8
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_no_observations_do_not_open_a_session(settings: Settings) -> None:
    """When analyze yields zero observations, no DB session is opened."""
    opened = 0

    def _spy_sf() -> object:
        nonlocal opened
        opened += 1
        raise AssertionError("session_factory must not be called when there are no observations")

    pipe = FramePipeline(
        settings=settings,
        detector=StubDetector(script=[[]]),
        face_engine=StubFaceEngine(),
        gallery=Gallery(settings),
        session_factory=_spy_sf,
        recorder=DetectionRecorder(settings),
        camera=CameraContext(id=1, name="Empty"),
    )
    res = await pipe.process_frame(
        frame_with_people(100, 100, []),
        datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc),  # noqa: UP017
    )
    assert res.recorded == []
    assert opened == 0


@pytest.mark.asyncio
async def test_observers_order_and_post_commit_actions(tmp_path: Path) -> None:
    """Observers run in order before commit; post-commit runs after and swallows failures."""
    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        TRACK_MIN_HITS=1,
        DETECTION_MIN_INTERVAL_SECONDS=0.0,
    )
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            cam = Camera(name="ObsCam")
            session.add(cam)
            await session.commit()
            cam_ctx = CameraContext.from_camera(cam)

        events: list[str] = []
        obs1 = _RecordingObserver("first", events, post_action_fail=True)
        obs2 = _RecordingObserver("second", events)
        box = _box(10, 10, 60, 110)

        pipe = FramePipeline(
            settings=settings,
            detector=StubDetector(script=[[box]]),
            face_engine=StubFaceEngine(),
            gallery=Gallery(settings),
            session_factory=sf,
            recorder=DetectionRecorder(settings, observers=[obs1, obs2]),
            camera=cam_ctx,
        )
        res = await pipe.process_frame(
            frame_with_people(200, 200, [(box, 0, 0)]),
            datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc),  # noqa: UP017
        )
        assert len(res.recorded) == 1
        assert events == [
            "on_recorded:first",
            "on_recorded:second",
            "post:first",
            "post:second",
        ]
        assert obs1.seen_detection_ids == [res.recorded[0].detection_id]
        assert obs2.seen_detection_ids == [res.recorded[0].detection_id]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_observer_exception_rolls_back_everything(tmp_path: Path) -> None:
    """An exception in an observer rolls back DB rows, deletes snapshots, skips post-commit."""
    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        TRACK_MIN_HITS=1,
        DETECTION_MIN_INTERVAL_SECONDS=0.0,
    )
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            cam = Camera(name="RollbackCam")
            session.add(cam)
            await session.commit()
            cam_ctx = CameraContext.from_camera(cam)

        events: list[str] = []
        obs_ok = _RecordingObserver("ok", events)
        obs_bad = _RecordingObserver("bad", events, fail=True)
        box = _box(10, 10, 60, 110)

        pipe = FramePipeline(
            settings=settings,
            detector=StubDetector(script=[[box]]),
            face_engine=StubFaceEngine(),
            gallery=Gallery(settings),
            session_factory=sf,
            recorder=DetectionRecorder(settings, observers=[obs_ok, obs_bad]),
            camera=cam_ctx,
        )
        with pytest.raises(RuntimeError, match="observer bad boom"):
            await pipe.process_frame(
                frame_with_people(200, 200, [(box, 0, 0)]),
                datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc),  # noqa: UP017
            )

        assert events == ["on_recorded:ok", "on_recorded:bad"]
        assert list(settings.snapshots_dir.glob("*.jpg")) == []
        async with sf() as session:
            assert (await session.execute(select(Detection))).scalars().all() == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_timestamp_passthrough_and_video_mode_no_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """process_frame passes exact event timestamp through and video mode skips ensure_fresh."""
    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        TRACK_MIN_HITS=1,
        DETECTION_MIN_INTERVAL_SECONDS=0.0,
    )
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            cam = Camera(name="VidCam")
            session.add(cam)
            await session.commit()
            cam_ctx = CameraContext.from_camera(cam)

        gallery = Gallery(settings)
        refresh_calls = 0

        async def _spy(_sf: object, _max_age: float | None = None) -> bool:
            nonlocal refresh_calls
            refresh_calls += 1
            return False

        monkeypatch.setattr(gallery, "ensure_fresh", _spy)

        box = _box(10, 10, 60, 110)
        pipe = FramePipeline(
            settings=settings,
            detector=StubDetector(script=[[box]]),
            face_engine=StubFaceEngine(),
            gallery=gallery,
            refresh_interval=None,
            session_factory=sf,
            recorder=DetectionRecorder(settings),
            camera=cam_ctx,
        )
        ts = datetime(2025, 6, 1, 12, 34, 56, tzinfo=timezone.utc)  # noqa: UP017
        res = await pipe.process_frame(frame_with_people(200, 200, [(box, 0, 0)]), ts)
        assert refresh_calls == 0
        assert res.recorded[0].timestamp == ts
        async with sf() as session:
            row = (await session.execute(select(Detection))).scalar_one()
            assert row.timestamp == ts
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_camera_delete_removes_snapshots_written_by_the_recorder(
    app: FastAPI,
    client: AsyncClient,
    settings: Settings,
) -> None:
    """DELETE /api/v1/cameras/{id} removes snapshot files created by DetectionRecorder."""
    cam = (await client.post("/api/v1/cameras/", json={"name": "CleanupCam"})).json()
    cid = cam["id"]
    cam_ctx = CameraContext(id=cid, name=cam["name"])

    box = _box(10, 10, 60, 110)
    pipe = FramePipeline(
        settings=settings,
        detector=StubDetector(script=[[box]] * 3),
        face_engine=StubFaceEngine(),
        gallery=app.state.gallery,
        session_factory=app.state.session_factory,
        recorder=DetectionRecorder(settings),
        camera=cam_ctx,
    )
    ts = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
    snap_name: str | None = None
    for idx in range(3):
        res = await pipe.process_frame(
            frame_with_people(200, 200, [(box, 0, 0)]),
            ts + timedelta(seconds=idx),
        )
        if res.recorded:
            snap_name = res.recorded[0].snapshot_path

    assert snap_name is not None
    snap_file = settings.snapshots_dir / snap_name
    assert snap_file.is_file()

    assert (await client.delete(f"/api/v1/cameras/{cid}")).status_code == 204
    assert not snap_file.exists()
